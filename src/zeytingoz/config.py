"""Proje genelinde ortak ayarlar. Tüm scriptler yolları ve sabitleri buradan alır."""
import json
import os
from pathlib import Path

# --- Yollar ---------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"              # .rar'lardan çıkarılan görüntüler
PROCESSED_DIR = DATA_DIR / "processed"  # manifest, embedding'ler, split dosyası
RESULTS_DIR = ROOT / "results"          # deney logları (CSV), grafikler
MODELS_DIR = ROOT / "models"            # kaydedilen modeller

MANIFEST_PATH = PROCESSED_DIR / "manifest.csv"
DEFAULT_SPLITS_PATH = PROCESSED_DIR / "splits.csv"  # Ömer'in bölme görevi bu dosyayı üretir
# Gerçek bölme gelmeden script'leri denemek için geçici bölme: ZEYTINGOZ_SPLITS_PATH ile verilir.
# Geçici bölmeyle üretilen hiçbir sayı rapora girmez; çıktılar results/dev/ altına (git dışı) yazılır.
SPLITS_ENV_VAR = "ZEYTINGOZ_SPLITS_PATH"
SPLITS_PATH = Path(os.environ[SPLITS_ENV_VAR]) if os.environ.get(SPLITS_ENV_VAR) else DEFAULT_SPLITS_PATH
DEV_SPLITS_PATH = ROOT / ".cache" / "dev_splits.csv"  # scripts/make_dev_split.py üretir

# --- Tekrarlanabilirlik ---------------------------------------------------
SEED = 42
SEEDS = [42, 43, 44, 45, 46]  # Random ve Bayes aramaları için 5 tekrar

# --- Sınıflar -------------------------------------------------------------
CLASSES = ["healthy", "aculus_olearius", "peacock_spot"]
CLASS_TO_ID = {c: i for i, c in enumerate(CLASSES)}
CLASS_LABELS_TR = {"healthy": "Sağlıklı", "aculus_olearius": "Aculus olearius", "peacock_spot": "Halkalı leke"}
# Tüm grafiklerde her sınıf hep aynı renkte (renk körlüğü testinden geçmiş 3'lü palet).
CLASS_COLORS = {"healthy": "#257de0", "aculus_olearius": "#f47230", "peacock_spot": "#00b894"}

# --- Omurga (backbone) ----------------------------------------------------
BACKBONE = "efficientnet_b0"
# timm'in orijinal ImageNet ağırlıkları (GitHub release). HuggingFace'e erişim
# gerektirmez; iki ekip üyesi de birebir aynı ağırlıkları kullanır.
BACKBONE_WEIGHTS_URL = (
    "https://github.com/rwightman/pytorch-image-models/releases/download/"
    "v0.1-weights/efficientnet_b0_ra-3dd342df.pth"
)
IMG_SIZE = 224

# Aynı yaprağın art arda çekilmiş fotoğraflarını gruplamak için kosinüs benzerliği eşiği.
# 0.95'te en büyük grup 4 görüntü; eşik düştükçe gruplar zincirlenip anlamsız büyüyor.
NEAR_DUP_COS = 0.95
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# --- Tahmin (uygulama / API) ----------------------------------------------
# Hangi model paketinin yükleneceği: yerel yol veya URL (ör. GitHub Release).
# Varsayılan FINAL pakettir (inference.default_model_source): ZEYTINGOZ_MODEL > yerel final paket
# (sha256 doğrulanır) > MODEL_RELEASE. Geçici geliştirme modeli yalnızca ZEYTINGOZ_MODEL ile seçilir.
MODEL_ENV_VAR = "ZEYTINGOZ_MODEL"
DEV_MODEL_PATH = MODELS_DIR / "dev_logreg.joblib"
MODEL_CACHE_DIR = MODELS_DIR / "cache"  # URL'den indirilen paketler
# Deploy'da kullanılan paket: GitHub Release'teki dosya ve sha256 özeti TEK BURADA.
# Model değişince yeni dosyayı Release'e yükleyip yalnızca bu sözlüğü güncelleyin.
# model-v1: holdout çalıştırmasının (962b0c8) train+val ile eğittiği final lojistik regresyon;
# ön kayıt 02921bd. model-dev (geçici paket) Release'te durur, varsayılan değildir.
MODEL_RELEASE = {
    "repo": "UgurDogan8/zeytingoz",
    "tag": "model-v1",
    "asset": "final_logreg.joblib",
    "sha256": "73488cf5be938d24568296115b06c27e37494b92f493cd1cc6d7ab6a00696680",
}
FINAL_MODEL_PATH = MODELS_DIR / MODEL_RELEASE["asset"]  # holdout'un yazdığı yerel kopya (git dışı)
# Repo gizli olduğu için Release dosyası token'la indirilir (Streamlit secrets veya ortam değişkeni).
GITHUB_TOKEN_KEY = "GITHUB_TOKEN"
# Güven bu eşiğin altındaysa uygulama "Emin değilim" der. Final eşik (0,57) ön kayıtlı kuralla
# yalnızca val'de seçildi (scripts/select_abstention_threshold.py) ve ön kayıtta sabitlendi.
# Dosya yoksa geçici değer 0.60. Geçici bölmenin JSON'u (results/dev/ altında) kabul edilmez.
DEFAULT_ABSTAIN_THRESHOLD = 0.60
ABSTAIN_THRESHOLD_JSON = RESULTS_DIR / "final" / "abstention_threshold.json"
# Resmî holdout sonucu (tek kullanım); arayüz eşiğin testteki karşılığını buradan gösterir.
HOLDOUT_METRICS_JSON = RESULTS_DIR / "holdout" / "metrics.json"


def load_abstain_threshold(path: Path = ABSTAIN_THRESHOLD_JSON) -> float:
    if not Path(path).exists():
        return DEFAULT_ABSTAIN_THRESHOLD
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("dev_split"):
        raise ValueError(f"{path} geçici bölmeyle üretilmiş; uygulamada kullanılamaz.")
    if data.get("test_loaded"):
        raise ValueError(f"{path} test bölmesi yüklenerek seçilmiş; uygulamada kullanılamaz.")
    threshold = float(data["threshold"])
    if not 0.0 < threshold < 1.0:
        raise ValueError(f"{path}: eşik (0, 1) aralığında olmalı, gelen {threshold}.")
    return threshold


ABSTAIN_THRESHOLD = load_abstain_threshold()
# Dağılım dışı (yaprak olmayan görüntü) eşiği: scripts/calibrate_ood.py val'den hesaplar.
# Uygulama klasöründe durur, çünkü deploy'da (model paketinden bağımsız) okunur.
OOD_THRESHOLD_JSON = ROOT / "app" / "ood_threshold.json"
OOD_DIR = DATA_DIR / "ood"  # değerlendirme için yaprak olmayan fotoğraflar (git dışı)
MAX_UPLOAD_MB = 10  # API ve Streamlit için en büyük görüntü dosyası; telefon fotoğrafları genelde 2-6 MB


def using_dev_split() -> bool:
    """SPLITS_PATH, Ömer'in gerçek splits.csv'si değilse True (geçici bölme)."""
    return Path(SPLITS_PATH).resolve() != DEFAULT_SPLITS_PATH.resolve()


def output_dir(*parts: str) -> Path:
    """Script çıktılarının klasörü: gerçek bölmede results/..., geçici bölmede results/dev/... (git dışı)."""
    base = RESULTS_DIR / "dev" if using_dev_split() else RESULTS_DIR
    return base.joinpath(*parts)


def model_release_url(release: dict | None = None) -> str:
    # Varsayılanı çağrı anında oku (tanım anında bağlanan varsayılan, sonradan değişen sözlüğü görmez).
    r = release or MODEL_RELEASE
    return f"https://github.com/{r['repo']}/releases/download/{r['tag']}/{r['asset']}"


def embeddings_path(backbone: str = BACKBONE) -> Path:
    return PROCESSED_DIR / f"embeddings_{backbone}.npy"


def embeddings_index_path(backbone: str = BACKBONE) -> Path:
    return PROCESSED_DIR / f"embeddings_{backbone}_index.csv"
