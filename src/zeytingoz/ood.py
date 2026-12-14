"""Dağılım dışı (OOD) koruması: görüntüde zeytin yaprağı var mı?

Sınıflandırıcı kapalı kümedir: yaprak olmayan bir fotoğrafı da üç sınıftan birine,
bazen çok yüksek güvenle atar. Bu modül sınıflandırıcıdan bağımsız ikinci bir soru sorar:
"Bu görüntünün embedding'i eğitimde gördüğümüz yapraklara benziyor mu?"

- Referans : yalnızca TRAIN bölmesinin dondurulmuş EfficientNet-B0 embedding'leri, L2 normalize.
             forbid_splits("test") altında yüklenir; test hiçbir adımda kullanılmaz.
- Skor     : en yakın k=10 train embedding'ine ortalama kosinüs uzaklığı (0 = birebir aynı, 2 = zıt).
- Eşik     : VAL skorlarının 99. persentili (gerçek yaprakların ~%1'i reddedilir).
             scripts/calibrate_ood.py hesaplar ve app/ood_threshold.json'a yazar.
- Karar    : skor > eşik ise is_ood = True.

Skor her zaman DONDURULMUŞ omurganın embedding'iyle hesaplanır; son model fine-tune
edilmiş olsa bile (referans embedding'ler o uzayda).
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors

from . import config
from .data import forbid_splits, load_split

K = 10
PERCENTILE = 99.0
THRESHOLD_KEYS = ("threshold", "k", "percentile", "n_reference", "created", "embeddings_sha256")
# Kosinüs uzaklığı [0, 2] aralığındadır.
MAX_COSINE_DISTANCE = 2.0


def l2_normalize(X: np.ndarray) -> np.ndarray:
    """Her satırı birim uzunluğa getirir (sıfır vektör sıfır kalır)."""
    X = np.atleast_2d(np.asarray(X, dtype=np.float32))
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.maximum(norms, 1e-12)


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def md5_list_sha256(md5s) -> str:
    """Referans kümesinin kimliği: sıralı md5 listesinin özeti (satır sonu farklarından etkilenmez)."""
    return hashlib.sha256("\n".join(sorted(map(str, md5s))).encode()).hexdigest()


def check_disjoint(train_index: pd.DataFrame, val_index: pd.DataFrame) -> None:
    """Val'de kendi train komşusu sızıntısı olmasın: ne aynı görüntü ne aynı yaprak grubu."""
    shared_md5 = set(train_index["md5"]) & set(val_index["md5"])
    if shared_md5:
        raise ValueError(f"{len(shared_md5)} görüntü hem train hem val'de (md5).")
    shared_groups = set(train_index["group_id"]) & set(val_index["group_id"])
    if shared_groups:
        raise ValueError(
            f"{len(shared_groups)} group_id hem train hem val'de; val skorları yapay olarak düşük çıkar "
            f"(ör. {sorted(shared_groups)[:5]})."
        )


def load_reference(backbone: str = config.BACKBONE) -> tuple[np.ndarray, pd.DataFrame]:
    """TRAIN embedding'leri (L2 normalize) ve index'i. Test bölmesinin yüklenmesi yasaktır."""
    with forbid_splits("test"):
        X, _, index = load_split("train", backbone)
    return l2_normalize(X), index


class OODDetector:
    """Train embedding'lerine k-NN kosinüs uzaklığıyla dağılım dışı tespiti."""

    def __init__(self, reference: np.ndarray, k: int = K, threshold: float | None = None):
        reference = l2_normalize(reference)
        if not 1 <= k <= len(reference):
            raise ValueError(f"k={k}, referans sayısı {len(reference)} ile uyumsuz.")
        if threshold is not None and not 0.0 <= threshold <= MAX_COSINE_DISTANCE:
            raise ValueError(f"Eşik [0, 2] aralığında olmalı, gelen {threshold}.")
        self.k = int(k)
        self.threshold = None if threshold is None else float(threshold)
        self.n_reference = len(reference)
        self._nn = NearestNeighbors(n_neighbors=self.k, metric="cosine").fit(reference)

    def score(self, embeddings: np.ndarray) -> np.ndarray:
        """(N, D) embedding -> (N,) en yakın k referansa ortalama kosinüs uzaklığı."""
        distances, _ = self._nn.kneighbors(l2_normalize(embeddings))
        return distances.mean(axis=1)

    def is_ood(self, scores: np.ndarray | float) -> np.ndarray:
        if self.threshold is None:
            raise ValueError("Eşik yok: önce scripts/calibrate_ood.py çalıştırılmalı.")
        return np.asarray(scores) > self.threshold

    def check(self, embedding: np.ndarray) -> dict:
        """Tek embedding -> {"ood_score": float, "is_ood": bool} (JSON'a doğrudan yazılabilir)."""
        score = float(self.score(embedding)[0])
        return {"ood_score": score, "is_ood": bool(self.is_ood(score))}

    @classmethod
    def from_threshold_file(cls, path: str | Path | None = None) -> "OODDetector":
        """Eşik dosyasını okur, referans indeksi train embedding'lerinden kurar ve tutarlılığı doğrular."""
        info = load_threshold(path or config.OOD_THRESHOLD_JSON)
        backbone = info.get("backbone", config.BACKBONE)
        emb_path = config.embeddings_path(backbone)
        if file_sha256(emb_path) != info["embeddings_sha256"]:
            raise ValueError(
                f"{emb_path.name} eşik hesaplandığından beri değişmiş (sha256 uyuşmuyor). "
                "Eşiği yeniden hesaplayın: python scripts/calibrate_ood.py"
            )
        reference, index = load_reference(backbone)
        if len(reference) != info["n_reference"]:
            raise ValueError(f"Referans sayısı {len(reference)}, eşik dosyasında {info['n_reference']}.")
        if "reference_md5_sha256" in info and md5_list_sha256(index["md5"]) != info["reference_md5_sha256"]:
            raise ValueError("Train bölmesi eşik hesaplandığından beri değişmiş. Eşiği yeniden hesaplayın.")
        return cls(reference, k=info["k"], threshold=info["threshold"])


def load_threshold(path: str | Path) -> dict:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} yok. Eşiği hesaplayın: python scripts/calibrate_ood.py")
    info = json.loads(path.read_text(encoding="utf-8"))
    missing = [key for key in THRESHOLD_KEYS if key not in info]
    if missing:
        raise ValueError(f"{path}: eksik alanlar {missing}.")
    if info.get("dev_split"):
        raise ValueError(f"{path} geçici bölmeyle üretilmiş; uygulamada kullanılamaz.")
    if not 0.0 < float(info["threshold"]) <= MAX_COSINE_DISTANCE:
        raise ValueError(f"{path}: eşik (0, 2] aralığında olmalı, gelen {info['threshold']}.")
    if int(info["k"]) < 1 or int(info["n_reference"]) < int(info["k"]):
        raise ValueError(f"{path}: k={info['k']} ve n_reference={info['n_reference']} tutarsız.")
    return info


def calibrate(
    reference: np.ndarray, val_embeddings: np.ndarray, k: int = K, percentile: float = PERCENTILE
) -> tuple[OODDetector, np.ndarray]:
    """Referansla dedektörü kurar, eşiği val skorlarının `percentile`. persentili yapar."""
    detector = OODDetector(reference, k=k)
    val_scores = detector.score(val_embeddings)
    detector.threshold = float(np.percentile(val_scores, percentile))
    return detector, val_scores


def threshold_report(
    detector: OODDetector, val_scores: np.ndarray, percentile: float, *, embeddings_sha256: str,
    reference_md5_sha256: str, backbone: str = config.BACKBONE, dev_split: bool = False,
) -> dict:
    return {
        "threshold": detector.threshold,
        "k": detector.k,
        "percentile": float(percentile),
        "n_reference": detector.n_reference,
        "created": datetime.now().isoformat(timespec="seconds"),
        "embeddings_sha256": embeddings_sha256,
        "embeddings_file": config.embeddings_path(backbone).name,
        "reference_md5_sha256": reference_md5_sha256,
        "backbone": backbone,
        "score": f"en yakın {detector.k} train embedding'ine ortalama kosinüs uzaklığı (L2 normalize)",
        "rule": f"val skorlarının {percentile:g}. persentili; skor > eşik ise OOD",
        "n_val": int(len(val_scores)),
        "val_false_reject_rate": float(np.mean(val_scores > detector.threshold)),
        "dev_split": dev_split,
    }


# Değerlendirme alt kümeleri dosya adı önekinden (data/ood/SOURCES.md). Sıra = rapordaki sıra.
OOD_SUBSETS = {
    "telefon_": "Telefon (oda içi)",
    "bitki_": "Başka bitki yaprağı",
    "nesne_": "Nesne / sahne",
}
OTHER_SUBSET = "Diğer"
TOTAL_ROW = "Toplam"
INFO_PERCENTILE = 95.0  # yalnızca bilgi: eşik val'in 95. persentilinde olsaydı


def ood_subset(name: str) -> str:
    """Dosya adı (alt klasörlü olabilir) -> alt küme etiketi."""
    base = Path(name).name.lower()
    return next((label for prefix, label in OOD_SUBSETS.items() if base.startswith(prefix)), OTHER_SUBSET)


def _rates(val_scores: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    return {"capture": float(np.mean(scores > threshold)) if len(scores) else np.nan,
            "false_reject": float(np.mean(val_scores > threshold))}


def evaluate(val_scores: np.ndarray, ood_scores: np.ndarray, subsets: list[str], threshold: float,
             info_percentile: float = INFO_PERCENTILE) -> pd.DataFrame:
    """Her alt küme ve toplam için AUROC (val ID'ye karşı, pozitif = OOD) ve eşikte oranlar.

    *_p{info_percentile} sütunları yalnızca bilgi içindir: eşik val'in o persentilinde olsaydı.
    Yanlış red oranı aynı val skorlarıyla ölçülür (tüm satırlarda aynı); eşik de val'den
    seçildiği için seçili eşikteki oran tanım gereği ~%1'dir (iyimser). OOD seti eşik
    seçiminde KULLANILMAZ.
    """
    val_scores = np.asarray(val_scores, dtype=float)
    ood_scores = np.asarray(ood_scores, dtype=float)
    subsets = np.asarray(subsets)
    info_threshold = float(np.percentile(val_scores, info_percentile))
    tag = f"p{info_percentile:g}"
    order = [s for s in [*OOD_SUBSETS.values(), OTHER_SUBSET] if (subsets == s).any()]
    rows = []
    for name, mask in [*((s, subsets == s) for s in order), (TOTAL_ROW, np.ones(len(ood_scores), bool))]:
        scores = ood_scores[mask]
        chosen, info = _rates(val_scores, scores, threshold), _rates(val_scores, scores, info_threshold)
        y = np.r_[np.zeros(len(val_scores)), np.ones(len(scores))]
        rows.append({
            "subset": name,
            "n_ood": int(len(scores)),
            "auroc": float(roc_auc_score(y, np.r_[val_scores, scores])) if len(scores) else np.nan,
            "capture_rate": chosen["capture"],
            "id_false_reject_rate": chosen["false_reject"],
            f"capture_rate_{tag}": info["capture"],
            f"id_false_reject_rate_{tag}": info["false_reject"],
            "ood_score_median": float(np.median(scores)) if len(scores) else np.nan,
        })
    return pd.DataFrame(rows).assign(n_id=len(val_scores), threshold=threshold,
                                     **{f"threshold_{tag}": info_threshold})
