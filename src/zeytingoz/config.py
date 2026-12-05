"""Proje genelinde ortak ayarlar. Tüm scriptler yolları ve sabitleri buradan alır."""
from pathlib import Path

# --- Yollar ---------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"              # .rar'lardan çıkarılan görüntüler
PROCESSED_DIR = DATA_DIR / "processed"  # manifest, embedding'ler, split dosyası
RESULTS_DIR = ROOT / "results"          # deney logları (CSV), grafikler
MODELS_DIR = ROOT / "models"            # kaydedilen modeller

MANIFEST_PATH = PROCESSED_DIR / "manifest.csv"
SPLITS_PATH = PROCESSED_DIR / "splits.csv"  # Ömer'in bölme görevi bu dosyayı üretir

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
# Güven bu eşiğin altındaysa uygulama "Emin değilim" der. GEÇİCİ değer: kalibrasyon
# görevinde val bölmesinden seçilecek.
ABSTAIN_THRESHOLD = 0.60
MAX_UPLOAD_MB = 10  # API ve Streamlit için en büyük görüntü dosyası; telefon fotoğrafları genelde 2-6 MB


def embeddings_path(backbone: str = BACKBONE) -> Path:
    return PROCESSED_DIR / f"embeddings_{backbone}.npy"


def embeddings_index_path(backbone: str = BACKBONE) -> Path:
    return PROCESSED_DIR / f"embeddings_{backbone}_index.csv"
