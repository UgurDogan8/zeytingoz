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


def _normalize_name(name: str) -> str:
    # Türkçe büyük harfler: "BİTKİ".lower() noktalı i üretir, önce elle çevir.
    return name.replace("İ", "i").replace("I", "ı").lower()


def is_plant_file(name: str) -> bool:
    """Değerlendirmede "başka bitki yaprağı" alt kümesi: dosya adında "bitki" geçenler."""
    return "bitki" in _normalize_name(name)


def evaluate(val_scores: np.ndarray, ood_scores: np.ndarray, ood_names: list[str], threshold: float) -> pd.DataFrame:
    """Her OOD alt kümesi için AUROC, eşikte yakalama oranı ve ID yanlış red oranı.

    Pozitif sınıf = OOD. Yanlış red oranı aynı val skorlarıyla hesaplanır (tüm satırlarda aynı);
    eşik de val'den seçildiği için bu oran iyimserdir (~%1, tanım gereği).
    """
    val_scores = np.asarray(val_scores, dtype=float)
    ood_scores = np.asarray(ood_scores, dtype=float)
    plant = np.array([is_plant_file(n) for n in ood_names], dtype=bool)
    subsets = {"Tüm OOD": np.ones(len(ood_scores), dtype=bool),
               "Başka bitki yaprağı": plant,
               "Bitki dışı": ~plant}
    rows = []
    false_reject = float(np.mean(val_scores > threshold))
    for name, mask in subsets.items():
        scores = ood_scores[mask]
        if len(scores) == 0:
            rows.append({"subset": name, "n_ood": 0, "auroc": np.nan, "ood_capture_rate": np.nan,
                         "id_false_reject_rate": false_reject, "ood_score_median": np.nan})
            continue
        y = np.r_[np.zeros(len(val_scores)), np.ones(len(scores))]
        rows.append({
            "subset": name,
            "n_ood": int(len(scores)),
            "auroc": float(roc_auc_score(y, np.r_[val_scores, scores])),
            "ood_capture_rate": float(np.mean(scores > threshold)),
            "id_false_reject_rate": false_reject,
            "ood_score_median": float(np.median(scores)),
        })
    return pd.DataFrame(rows).assign(n_id=len(val_scores), threshold=threshold)
