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
# Ortam değişkeni ile değiştirilir; verilmezse geçici geliştirme modeli kullanılır.
MODEL_ENV_VAR = "ZEYTINGOZ_MODEL"
DEV_MODEL_PATH = MODELS_DIR / "dev_logreg.joblib"
MODEL_CACHE_DIR = MODELS_DIR / "cache"  # URL'den indirilen paketler
# Deploy'da kullanılan paket: GitHub Release'teki dosya ve sha256 özeti TEK BURADA.
# Model değişince yeni dosyayı Release'e yükleyip yalnızca bu sözlüğü güncelleyin.
MODEL_RELEASE = {
    "repo": "UgurDogan8/zeytingoz",
    "tag": "model-dev",
    "asset": "dev_logreg.joblib",
    "sha256": "db316bf9cdd0d15c9385f9241e2280aeb3402e957eff7f79a003c6e3fa7a8d56",
}
# Repo gizli olduğu için Release dosyası token'la indirilir (Streamlit secrets veya ortam değişkeni).
GITHUB_TOKEN_KEY = "GITHUB_TOKEN"
# Güven bu eşiğin altındaysa uygulama "Emin değilim" der. Eşik scripts/calibrate_threshold.py
# ile val bölmesinden seçilir ve CALIBRATION_JSON'a yazılır; dosya yoksa geçici değer 0.60.
# Yalnızca GERÇEK bölmenin JSON'u okunur (geçici bölmeninki results/dev/ altındadır).
DEFAULT_ABSTAIN_THRESHOLD = 0.60
CALIBRATION_JSON = RESULTS_DIR / "calibration" / "abstain_threshold.json"


def load_abstain_threshold(path: Path = CALIBRATION_JSON) -> float:
    if not Path(path).exists():
        return DEFAULT_ABSTAIN_THRESHOLD
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("dev_split"):
        raise ValueError(f"{path} geçici bölmeyle üretilmiş; uygulamada kullanılamaz.")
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
