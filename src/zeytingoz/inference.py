"""Tek görüntüden teşhis: dondurulmuş omurga + sınıflandırıcı tek pakette.

Model paketi tek bir `.joblib` dosyasıdır ve çalışmak için ağ gerektirmez:

    format        : paket biçimi sürümü (BUNDLE_FORMAT)
    model_name    : "logreg", "svm", "rf", "knn", "hgb", "mlp" (models.MODEL_NAMES)
    params        : sınıflandırıcının hiperparametreleri
    classes       : config.CLASSES (sıra = label_id)
    pipeline      : eğitilmiş scikit-learn Pipeline (StandardScaler + ... + sınıflandırıcı)
    backbone      : {"name", "weights_url", "state_dict"}  (EfficientNet-B0 ağırlıkları, ~20 MB)
    meta          : {"purpose", "trained_on", "n_samples", "created", "versions"}

En iyi model belli olunca yalnızca paket dosyası değişir; kod aynı kalır.

Kullanım:
    from zeytingoz.inference import Predictor
    predictor = Predictor.load()                       # ZEYTINGOZ_MODEL veya models/dev_logreg.joblib
    predictor = Predictor.load("https://.../model.joblib", sha256="...")   # indirir, önbelleğe alır
    predictor.predict("yaprak.jpg")
    # {"label": "healthy", "label_tr": "Sağlıklı",
    #  "probabilities": {"healthy": 0.93, "aculus_olearius": 0.05, "peacock_spot": 0.02},
    #  "confidence": 0.93}

GÜVENLİK: joblib dosyası açılırken içindeki Python nesneleri çalıştırılır. Yalnızca
kendi ürettiğimiz paketleri (kendi GitHub Release'imiz) yükleyin; URL'den yüklerken
`sha256` vermek indirilen dosyanın değişmediğini garanti eder.
"""
from __future__ import annotations

import hashlib
import os
import platform
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse

import joblib
import numpy as np
import sklearn
import timm
import torch

from . import config
from .features import ImageSource, create_backbone, download_backbone_weights, embed_batch, preprocess

BUNDLE_FORMAT = 1
RESULT_KEYS = ("label", "label_tr", "probabilities", "confidence")


def default_model_source() -> str:
    """Ortam değişkeni (ZEYTINGOZ_MODEL) verilmişse o, yoksa geçici geliştirme modeli."""
    return os.environ.get(config.MODEL_ENV_VAR) or str(config.DEV_MODEL_PATH)


def is_url(source) -> bool:
    return isinstance(source, str) and urlparse(source).scheme in ("http", "https")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_bundle(url: str, cache_dir: Path | None = None, sha256: str | None = None) -> Path:
    """URL'deki paketi önbelleğe indirir (zaten varsa tekrar indirmez) ve yerel yolunu döndürür.

    Önbellek dosya adı URL'nin özetini içerir; aynı adlı iki farklı URL çakışmaz.
    sha256 verilirse hem yeni indirilen hem önbellekteki dosya doğrulanır.
    """
    cache_dir = Path(cache_dir or config.MODEL_CACHE_DIR)
    name = Path(urlparse(url).path).name or "model.joblib"
    dest = cache_dir / f"{hashlib.sha256(url.encode()).hexdigest()[:10]}_{name}"
    if not dest.exists():
        cache_dir.mkdir(parents=True, exist_ok=True)
        # Geçici dosyaya indirip sonra taşır: yarım kalan indirme önbelleği bozmaz.
        torch.hub.download_url_to_file(url, str(dest), hash_prefix=sha256, progress=True)
    elif sha256 and _sha256(dest) != sha256:
        dest.unlink()
        raise ValueError(f"Önbellekteki paketin sha256 özeti beklenenle uyuşmuyor, silindi: {dest}")
    return dest


def save_bundle(
    path: str | Path,
    pipeline,
    model_name: str,
    params: dict,
    *,
    purpose: str,
    trained_on: str,
    n_samples: int,
    backbone_state: dict[str, torch.Tensor] | None = None,
) -> Path:
    """Eğitilmiş Pipeline'ı omurga ağırlıklarıyla birlikte tek dosyaya yazar."""
    classes = [int(c) for c in pipeline.classes_]
    if classes != list(range(len(config.CLASSES))):
        raise ValueError(f"Pipeline tüm sınıflarla eğitilmemiş: classes_={classes}")
    bundle = {
        "format": BUNDLE_FORMAT,
        "model_name": model_name,
        "params": params,
        "classes": list(config.CLASSES),
        "pipeline": pipeline,
        "backbone": {
            "name": config.BACKBONE,
            "weights_url": config.BACKBONE_WEIGHTS_URL,
            "state_dict": backbone_state if backbone_state is not None else download_backbone_weights(),
        },
        "meta": {
            "purpose": purpose,
            "trained_on": trained_on,
            "n_samples": int(n_samples),
            "created": datetime.now().isoformat(timespec="seconds"),
            "versions": {
                "python": platform.python_version(),
                "sklearn": sklearn.__version__,
                "torch": torch.__version__,
                "timm": timm.__version__,
            },
        },
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)
    return path


class Predictor:
    """Omurga + sınıflandırıcı. Bir kez yüklenir, her görüntü için `predict` çağrılır."""

    def __init__(self, pipeline, backbone: torch.nn.Module, model_name: str, params: dict, meta: dict, source: str = ""):
        self.pipeline = pipeline
        self.backbone = backbone
        self.model_name = model_name
        self.params = params
        self.meta = meta
        self.source = source

    @classmethod
    def load(
        cls,
        source: str | Path | None = None,
        *,
        sha256: str | None = None,
        cache_dir: Path | None = None,
        device: str | torch.device = "cpu",
    ) -> "Predictor":
        """Paketi yerel yoldan veya URL'den yükler. source verilmezse default_model_source()."""
        source = str(source or default_model_source())
        if is_url(source):
            path = fetch_bundle(source, cache_dir=cache_dir, sha256=sha256)
        else:
            path = Path(source)
            if not path.exists():
                raise FileNotFoundError(
                    f"Model paketi bulunamadı: {path}. Geçici model için: python scripts/train_dev_model.py"
                )
            if sha256 and _sha256(path) != sha256:
                raise ValueError(f"Paketin sha256 özeti beklenenle uyuşmuyor: {path}")

        bundle = joblib.load(path)
        if not isinstance(bundle, dict) or bundle.get("format") != BUNDLE_FORMAT:
            raise ValueError(f"Tanınmayan model paketi biçimi: {path}")
        if bundle["classes"] != list(config.CLASSES):
            raise ValueError(f"Paketteki sınıflar {bundle['classes']} projeninkiyle ({config.CLASSES}) aynı değil.")
        if bundle["backbone"]["name"] != config.BACKBONE:
            raise ValueError(f"Paketteki omurga {bundle['backbone']['name']}, beklenen {config.BACKBONE}.")

        backbone = create_backbone(bundle["backbone"]["state_dict"], device=device)
        return cls(bundle["pipeline"], backbone, bundle["model_name"], bundle["params"], bundle["meta"], source)

    @property
    def is_dev(self) -> bool:
        return self.meta.get("purpose") == "dev"

    def embed(self, image: ImageSource) -> np.ndarray:
        """Görüntü -> 1280 boyutlu embedding (eğitimdekiyle aynı ön işleme)."""
        return embed_batch(self.backbone, preprocess(image).unsqueeze(0))[0]

    def predict_embedding(self, embedding: np.ndarray) -> dict:
        proba = self.pipeline.predict_proba(np.asarray(embedding, dtype=np.float32).reshape(1, -1))[0]
        by_id = {int(c): float(p) for c, p in zip(self.pipeline.classes_, proba)}
        probabilities = {cls: by_id[i] for i, cls in enumerate(config.CLASSES)}
        label = config.CLASSES[int(np.argmax([probabilities[c] for c in config.CLASSES]))]
        return {
            "label": label,
            "label_tr": config.CLASS_LABELS_TR[label],
            "probabilities": probabilities,
            "confidence": probabilities[label],
        }

    def predict(self, image: ImageSource) -> dict:
        """Görüntü (yol, bayt, dosya nesnesi veya PIL) -> {label, label_tr, probabilities, confidence}.

        Görüntü açılamazsa PIL'in hatası (UnidentifiedImageError / OSError) yükselir.
        """
        return self.predict_embedding(self.embed(image))


def is_uncertain(result: dict, threshold: float = config.ABSTAIN_THRESHOLD) -> bool:
    """Güven eşiğin altındaysa model çekimser kalır ("Emin değilim")."""
    return result["confidence"] < threshold


def top_k(result: dict, k: int = 2) -> list[tuple[str, float]]:
    """En olası k sınıf, olasılığa göre azalan: [(sınıf, olasılık), ...]."""
    return sorted(result["probabilities"].items(), key=lambda kv: kv[1], reverse=True)[:k]
