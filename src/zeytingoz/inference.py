"""Tek görüntüden teşhis: dondurulmuş omurga + sınıflandırıcı tek pakette.

Model paketi tek bir `.joblib` dosyasıdır ve çalışmak için ağ gerektirmez:

    format        : paket biçimi sürümü (BUNDLE_FORMAT)
    model_name    : "logreg", "svm", "rf", "knn", "hgb", "mlp" (models.MODEL_NAMES)
    params        : sınıflandırıcının hiperparametreleri
    classes       : config.CLASSES (sıra = label_id)
    pipeline      : eğitilmiş scikit-learn Pipeline (StandardScaler + ... + sınıflandırıcı)
    backbone      : {"name", "weights_url", "state_dict", "frozen"}  (EfficientNet-B0 ağırlıkları, ~20 MB)
                    frozen=False ise (fine-tune edilmiş omurga) OOD kontrolü için orijinal ImageNet
                    ağırlıkları ayrıca yüklenir; eski paketlerde alan yoksa True sayılır.
    meta          : {"purpose", "trained_on", "n_samples", "created", "versions"}

En iyi model belli olunca yalnızca paket dosyası değişir; kod aynı kalır.

Kullanım:
    from zeytingoz.inference import Predictor
    predictor = Predictor.load()                       # ZEYTINGOZ_MODEL veya models/dev_logreg.joblib
    predictor = Predictor.load("https://.../model.joblib", sha256="...")   # indirir, önbelleğe alır
    predictor.predict("yaprak.jpg")
    # {"label": "healthy", "label_tr": "Sağlıklı",
    #  "probabilities": {"healthy": 0.93, "aculus_olearius": 0.05, "peacock_spot": 0.02},
    #  "confidence": 0.93, "ood_score": 0.21, "is_ood": False}
    # OOD alanları için dedektör verilmeli: Predictor.load(..., ood=OODDetector.from_threshold_file()).
    # Verilmezse ood_score ve is_ood None olur (kontrol yapılmadı).

GÜVENLİK: joblib dosyası açılırken içindeki Python nesneleri çalıştırılır. Yalnızca
kendi ürettiğimiz paketleri (kendi GitHub Release'imiz) yükleyin; URL'den yüklerken
`sha256` vermek indirilen dosyanın değişmediğini garanti eder.
"""
from __future__ import annotations

import hashlib
import os
import platform
import re
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse

import joblib
import numpy as np
import requests
import sklearn
import timm
import torch

from . import config
from .features import ImageSource, create_backbone, download_backbone_weights, embed_batch, preprocess
from .ood import OODDetector

BUNDLE_FORMAT = 1
RESULT_KEYS = ("label", "label_tr", "probabilities", "confidence", "ood_score", "is_ood")
GITHUB_API = "https://api.github.com"
_RELEASE_URL = re.compile(
    r"^https://github\.com/(?P<repo>[^/]+/[^/]+)/releases/download/(?P<tag>[^/]+)/(?P<asset>[^/]+)$"
)


def default_model_source() -> str:
    """Yüklenecek paket: ZEYTINGOZ_MODEL > yerel final paket > GitHub Release'teki final paket (deploy).

    Yerel final paket ve Release, config.MODEL_RELEASE'teki aynı sha256 ile doğrulanır (Predictor.load).
    Geçici geliştirme modeli (models/dev_logreg.joblib) varsayılan DEĞİLDİR; yalnızca ZEYTINGOZ_MODEL ile.
    """
    if os.environ.get(config.MODEL_ENV_VAR):
        return os.environ[config.MODEL_ENV_VAR]
    if config.FINAL_MODEL_PATH.exists():
        return str(config.FINAL_MODEL_PATH)
    return config.model_release_url()


def is_final_release_source(source) -> bool:
    """Kaynak, config.MODEL_RELEASE'teki final paket mi (Release adresi ya da yerel kopyası)?"""
    if str(source) == config.model_release_url():
        return True
    return not is_url(source) and Path(source).resolve() == Path(config.FINAL_MODEL_PATH).resolve()


def is_url(source) -> bool:
    return isinstance(source, str) and urlparse(source).scheme in ("http", "https")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _parse_release_url(url: str) -> tuple[str, str, str] | None:
    """https://github.com/<sahip>/<repo>/releases/download/<tag>/<dosya> -> (sahip/repo, tag, dosya)."""
    m = _RELEASE_URL.match(url)
    return (m["repo"], m["tag"], m["asset"]) if m else None


def _download(url: str, dest: Path, headers: dict, sha256: str | None) -> None:
    """Akış hâlinde geçici dosyaya indirir, özeti doğrular, sonra yerine taşır.

    requests başka bir sunucuya yönlendirildiğinde Authorization başlığını düşürür;
    GitHub asset'leri imzalı bir depolama adresine yönlendirdiği için bu önemli.
    """
    tmp = dest.with_name(dest.name + ".part")
    h = hashlib.sha256()
    try:
        with requests.get(url, headers=headers, stream=True, timeout=60) as r:
            if r.status_code == 404 and "Authorization" not in headers:
                raise RuntimeError(
                    f"İndirilemedi (404): {url}. Repo gizliyse {config.GITHUB_TOKEN_KEY} gerekir "
                    "(Streamlit secrets veya ortam değişkeni)."
                )
            r.raise_for_status()
            with open(tmp, "wb") as f:
                for chunk in r.iter_content(chunk_size=1 << 20):
                    f.write(chunk)
                    h.update(chunk)
        if sha256 and h.hexdigest() != sha256:
            raise ValueError(f"İndirilen paketin sha256 özeti beklenenle uyuşmuyor: {url}")
        tmp.replace(dest)
    finally:
        tmp.unlink(missing_ok=True)


def _github_asset_api_url(repo: str, tag: str, asset: str, headers: dict) -> str:
    """Gizli repoda Release dosyası yalnızca API'den iner: önce tag'den asset kimliği bulunur."""
    r = requests.get(f"{GITHUB_API}/repos/{repo}/releases/tags/{tag}", headers=headers, timeout=30)
    if r.status_code in (401, 403, 404):
        raise RuntimeError(
            f"GitHub Release okunamadı ({r.status_code}): {repo}@{tag}. Token'ın bu repoda "
            "'Contents: Read-only' izni olduğunu ve süresinin dolmadığını kontrol edin."
        )
    r.raise_for_status()
    for item in r.json().get("assets", []):
        if item["name"] == asset:
            return item["url"]
    raise RuntimeError(f"Release {repo}@{tag} içinde {asset} yok.")


def fetch_bundle(url: str, cache_dir: Path | None = None, sha256: str | None = None, token: str | None = None) -> Path:
    """URL'deki paketi önbelleğe indirir (zaten varsa tekrar indirmez) ve yerel yolunu döndürür.

    Önbellek dosya adı URL'nin özetini içerir; aynı adlı iki farklı URL çakışmaz.
    sha256 verilirse hem yeni indirilen hem önbellekteki dosya doğrulanır.
    token verilir ve URL bir GitHub Release adresiyse dosya GitHub API'sinden indirilir
    (gizli repo). Token hiçbir yere yazılmaz.
    """
    cache_dir = Path(cache_dir or config.MODEL_CACHE_DIR)
    name = Path(urlparse(url).path).name or "model.joblib"
    dest = cache_dir / f"{hashlib.sha256(url.encode()).hexdigest()[:10]}_{name}"
    if dest.exists():
        if sha256 and _sha256(dest) != sha256:
            dest.unlink()
            raise ValueError(f"Önbellekteki paketin sha256 özeti beklenenle uyuşmuyor, silindi: {dest}")
        return dest

    cache_dir.mkdir(parents=True, exist_ok=True)
    release = _parse_release_url(url)
    if token and release:
        auth = {"Authorization": f"Bearer {token}", "X-GitHub-Api-Version": "2022-11-28"}
        api_url = _github_asset_api_url(*release, headers={**auth, "Accept": "application/vnd.github+json"})
        _download(api_url, dest, {**auth, "Accept": "application/octet-stream"}, sha256)
    else:
        _download(url, dest, {}, sha256)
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
    backbone_frozen: bool = True,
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
            "frozen": bool(backbone_frozen),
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

    def __init__(
        self, pipeline, backbone: torch.nn.Module, model_name: str, params: dict, meta: dict, source: str = "",
        *, ood: OODDetector | None = None, ood_backbone: torch.nn.Module | None = None,
    ):
        self.pipeline = pipeline
        self.backbone = backbone
        self.model_name = model_name
        self.params = params
        self.meta = meta
        self.source = source
        self.ood = ood
        # OOD skoru her zaman dondurulmuş omurganın uzayında: paketin omurgası dondurulmuşsa aynısı.
        self.ood_backbone = ood_backbone if ood_backbone is not None else backbone

    @classmethod
    def load(
        cls,
        source: str | Path | None = None,
        *,
        sha256: str | None = None,
        token: str | None = None,
        cache_dir: Path | None = None,
        device: str | torch.device = "cpu",
        ood: OODDetector | None = None,
    ) -> "Predictor":
        """Paketi yerel yoldan veya URL'den yükler. source verilmezse default_model_source().

        config.MODEL_RELEASE'teki adres ya da yerel kopyası (config.FINAL_MODEL_PATH) yüklenirken sha256
        oradan alınır (doğrulama her zaman açık).
        token verilmezse GITHUB_TOKEN ortam değişkenine bakılır.
        ood verilirse her tahmine ood_score ve is_ood eklenir (dedektör paketin parçası değildir).
        """
        source = str(source or default_model_source())
        if sha256 is None and is_final_release_source(source):
            sha256 = config.MODEL_RELEASE["sha256"]
        if is_url(source):
            token = token or os.environ.get(config.GITHUB_TOKEN_KEY) or None
            path = fetch_bundle(source, cache_dir=cache_dir, sha256=sha256, token=token)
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
        frozen = bundle["backbone"].get("frozen", True)
        ood_backbone = backbone if frozen else create_backbone(download_backbone_weights(), device=device)
        return cls(bundle["pipeline"], backbone, bundle["model_name"], bundle["params"], bundle["meta"], source,
                   ood=ood, ood_backbone=ood_backbone)

    @property
    def is_dev(self) -> bool:
        return self.meta.get("purpose") == "dev"

    @property
    def backbone_frozen(self) -> bool:
        return self.ood_backbone is self.backbone

    def embed(self, image: ImageSource) -> np.ndarray:
        """Görüntü -> 1280 boyutlu embedding (eğitimdekiyle aynı ön işleme)."""
        return embed_batch(self.backbone, preprocess(image).unsqueeze(0))[0]

    def check_ood(self, frozen_embedding: np.ndarray | None) -> dict:
        """Dondurulmuş omurganın embedding'i -> {"ood_score", "is_ood"}; dedektör yoksa ikisi de None."""
        if self.ood is None or frozen_embedding is None:
            return {"ood_score": None, "is_ood": None}
        return self.ood.check(frozen_embedding)

    def predict_embedding(self, embedding: np.ndarray, ood_embedding: np.ndarray | None = None) -> dict:
        """Embedding -> sonuç sözlüğü. ood_embedding dondurulmuş omurganın embedding'idir;
        verilmezse ve paketin omurgası dondurulmuşsa `embedding`in kendisi kullanılır."""
        proba = self.pipeline.predict_proba(np.asarray(embedding, dtype=np.float32).reshape(1, -1))[0]
        by_id = {int(c): float(p) for c, p in zip(self.pipeline.classes_, proba)}
        probabilities = {cls: by_id[i] for i, cls in enumerate(config.CLASSES)}
        label = config.CLASSES[int(np.argmax([probabilities[c] for c in config.CLASSES]))]
        return {
            "label": label,
            "label_tr": config.CLASS_LABELS_TR[label],
            "probabilities": probabilities,
            "confidence": probabilities[label],
            **self.check_ood(embedding if ood_embedding is None and self.backbone_frozen else ood_embedding),
        }

    def predict(self, image: ImageSource) -> dict:
        """Görüntü (yol, bayt, dosya nesnesi veya PIL) -> RESULT_KEYS sözlüğü.

        Görüntü açılamazsa PIL'in hatası (UnidentifiedImageError / OSError) yükselir.
        """
        x = preprocess(image).unsqueeze(0)
        embedding = embed_batch(self.backbone, x)[0]
        ood_embedding = None
        if self.ood is not None and not self.backbone_frozen:
            ood_embedding = embed_batch(self.ood_backbone, x)[0]
        return self.predict_embedding(embedding, ood_embedding)


def is_uncertain(result: dict, threshold: float = config.ABSTAIN_THRESHOLD) -> bool:
    """Güven eşiğin altındaysa model çekimser kalır ("Emin değilim")."""
    return result["confidence"] < threshold


def top_k(result: dict, k: int = 2) -> list[tuple[str, float]]:
    """En olası k sınıf, olasılığa göre azalan: [(sınıf, olasılık), ...]."""
    return sorted(result["probabilities"].items(), key=lambda kv: kv[1], reverse=True)[:k]
