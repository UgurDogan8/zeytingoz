# ZeytinGöz

Zeytin yaprağı hastalık teşhisi (sağlıklı / Aculus olearius / halkalı leke) ve
Grid, Random ve Bayesian (Optuna TPE) hiperparametre aramalarının **eşit bütçeyle**
karşılaştırılması. İzmir Bakırçay Üniversitesi, Makine Öğrenmesi dersi projesi.

Ekip: Ömer, Uğur

## Klasör yapısı

```
zeytingoz/
├── src/zeytingoz/        ortak kod (config, seed, veri yükleme)
├── scripts/              komut satırından çalışan adımlar
├── data/raw/             ham görüntüler (repoya girmez)
├── data/processed/       manifest, embedding'ler, splits.csv (repoda)
├── docs/                 ekip rehberleri
├── results/              deney logları ve grafikler
├── notebooks/            EDA ve analiz notebook'ları
├── app/                  Streamlit uygulaması
└── models/               kaydedilen modeller (repoya girmez)
```

## Kurulum

Python 3.10 veya üstü gerekir.

Windows (PowerShell):
```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .
```

Linux / macOS / Kaggle:
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

## Veriyi hazırlama

Embedding'ler `data/processed/` içinde repoyla birlikte gelir; sadece model eğitmek
isteyen biri bu adımı atlayabilir. Ham görüntüler EDA, Grad-CAM ve embedding'leri
yeniden üretmek için gerekir.

Veri seti: <https://github.com/sinanuguz/CNN_olive_dataset> (Uğuz & Uysal, 2021).
Repoda 5 ayrı RAR5 arşivi var; her biri **kendi klasörüne** çıkarılmalı.

```bash
git clone --depth 1 https://github.com/sinanuguz/CNN_olive_dataset.git
```

Windows'ta 7-Zip ile (7-Zip 15.06 ve sonrası RAR5 açar):
```powershell
foreach ($f in "Train1","Train2","train3","train4","test") {
  7z x "CNN_olive_dataset\$f.rar" -o"data\raw\$f" -y
}
```

Linux'ta `unrar` ile:
```bash
for f in Train1 Train2 train3 train4 test; do
  mkdir -p data/raw/$f && (cd data/raw/$f && unrar x -o+ -inul ../../../CNN_olive_dataset/$f.rar)
done
```

Sonra:
```bash
python scripts/prepare_data.py        # data/processed/manifest.csv
python scripts/extract_embeddings.py  # embedding'ler (CPU'da ~2 dk)
```

`train3` ve `train4` klasörlerinin adında sınıf geçmiyor. Sağlıklı ve Aculus
klasörleri ayrı olduğu için bunlar 3. sınıf (halkalı leke) olarak etiketlenir.

## Veri setiyle ilgili bulgular

| | Sayı |
|---|---|
| Toplam dosya | 3.400 |
| Birebir kopya (aynı md5) | 94 fazladan dosya |
| Orijinal train ve test'te aynı anda bulunan görüntü | 24 |
| Tekil görüntü | 3.306 (halkalı leke 1.458, sağlıklı 972, Aculus 876) |
| Aynı yaprağın art arda çekilmiş fotoğrafları (cos > 0.95) | 511 görüntü, 240 grup |

1. **Birebir kopyalar** `prepare_data.py` içinde tek satıra indirilir; embedding
   yalnızca tekil görüntülerden çıkarılır.
2. **Yakın kopyalar** (aynı yaprağın birkaç kez çekilmiş hâli) silinmez, aynı
   `group_id`'yi alır. **Train/val/test bölmesi ve çapraz doğrulama `group_id`'ye
   göre yapılmalıdır** (`StratifiedGroupKFold`), aksi hâlde aynı yaprak hem
   eğitimde hem testte olur ve skor şişer.

## Ekip içi dosya sözleşmesi

| Dosya | İçerik | Üreten |
|---|---|---|
| `data/processed/manifest.csv` | path, label, label_id, md5, orig_split, n_copies, is_primary | `prepare_data.py` |
| `data/processed/embeddings_efficientnet_b0.npy` | N x 1280 float32 | `extract_embeddings.py` |
| `data/processed/embeddings_efficientnet_b0_index.csv` | .npy ile aynı sıra: md5, path, label, label_id, group_id | `extract_embeddings.py` |
| `data/processed/splits.csv` | md5, split (train / val / test) | bölme görevi (Ömer) |

Kodda kullanım:
```python
from zeytingoz.data import load_embeddings, load_split

X, y, index = load_embeddings()              # tüm tekil görüntüler
X_tr, y_tr, idx_tr = load_split("train")     # splits.csv gerekir
groups = idx_tr["group_id"]                  # CV'de groups= olarak verin
```

## Omurga

`efficientnet_b0` (timm, ImageNet, `ra` ağırlıkları). Ağırlıklar timm'in GitHub
release'inden indirilir, HuggingFace erişimi gerekmez. Görüntüler kırpılmadan
224x224'e ölçeklenir; telefon fotoğraflarının EXIF yönü düzeltilir. Aynı girdiyle
iki çalıştırma birebir aynı embedding'i üretir.
