# ZeytinGöz — Ömer için Görev Rehberi

Selam Ömer, bu dosya projede ne yaptığımızı, senin görevlerini ve her birini nasıl
yapacağını anlatıyor. Görevlerin güncel durumu ortak tablodaki **Görevler**
sayfasında; ödevin hangi maddesinin karşılandığını ise **Ödev Kontrol Listesi**
sayfası gösteriyor. Bir görevi bitirince tablodaki "Durum" sütununu **Bitti** yap,
kontrol listesi kendiliğinden güncellenir.

---

## 1. Proje bir bakışta

| | |
|---|---|
| **Problem** | Zeytin yaprağı fotoğrafından hastalık teşhisi: 3 sınıf (sağlıklı, Aculus olearius, halkalı leke) |
| **Veri seti** | Uğuz & Uysal (2021), Denizli'de çekilmiş 3.400 görüntü — <https://github.com/sinanuguz/CNN_olive_dataset> |
| **Yöntem** | Dondurulmuş EfficientNet-B0'dan 1280 boyutlu embedding → üstüne 6 farklı sınıflandırıcı |
| **Projenin ana katkısı** | Grid, Random ve Bayesian (Optuna TPE) aramalarının **eşit bütçeyle** karşılaştırılması |
| **Ödevin istediği ek şeyler** | Model karşılaştırması, doğruluk / kesinlik / duyarlılık / özgüllük / F1, CV + holdout, Streamlit arayüz, API |
| **Sunum** | 15, 22 veya 29 Aralık 2026 (tarih netleşince tabloya yazacağız) |

Model listesi: Lojistik Regresyon, SVM (RBF), Random Forest, k-NN,
HistGradientBoosting, MLP. Baseline: DummyClassifier.

---

## 2. Kurulum (bir kerelik, ~10 dk)

Python 3.10 veya üstü gerekir. Repo gizli: <https://github.com/UgurDogan8/zeytingoz>.
Uğur'un gönderdiği daveti kabul et, sonra:

```powershell
git clone https://github.com/UgurDogan8/zeytingoz.git
cd zeytingoz
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .
```

Kurulumu doğrulamak için:

```powershell
python -c "from zeytingoz.data import load_embeddings; X, y, i = load_embeddings(); print(X.shape)"
```

Çıktı `(3306, 1280)` olmalı. Embedding'ler `data/processed/` içinde hazır geliyor,
yeniden çıkarmana gerek yok.

**Ham görüntüler** (EDA, örnek ızgara, aykırı analizleri, Grad-CAM için lazım)
repoda yok. README'deki "Veriyi hazırlama" bölümünü izle: veri setini klonla,
5 RAR dosyasını 7-Zip ile `data/raw/` altına kendi klasörlerine aç. Sonra
`python scripts/prepare_data.py` çalıştırıp çıktının şununla aynı olduğunu kontrol et:
`Toplam dosya: 3400 | tekil görüntü: 3306 | fazladan kopya: 94`.

---

## 3. Şimdiye kadar yapılanlar (Uğur)

- Repo iskeleti, `requirements.txt`, ortak `config.py` (seed, yollar, sınıflar).
- `scripts/prepare_data.py`: tüm görüntüleri tarar, etiketler, md5 ile birebir kopyaları bulur → `manifest.csv`.
- `scripts/extract_embeddings.py`: tekil görüntülerden embedding çıkarır, yakın kopyaları gruplar → `.npy` + `index.csv`.
- `src/zeytingoz/data.py`: herkesin veriyi aynı şekilde yüklemesi için `load_embeddings()` ve `load_split()`.

### Veri setinde bulduğumuz iki önemli şey

Bunlar senin **kopya raporu** görevinin ve raporun "veri sızıntısını önleme"
bölümünün temeli. Hoca için çok değerli bir bulgu.

| Bulgu | Sayı |
|---|---|
| Birebir aynı dosya (md5) | 94 fazladan kopya → 3.400'den 3.306 tekil görüntüye iniyor |
| Orijinal train ve test klasörlerinde **aynı anda** bulunan görüntü | 24 |
| Aynı yaprağın art arda çekilmiş, neredeyse aynı fotoğrafları (kosinüs benzerliği > 0.95) | 511 görüntü, 240 grup |

Tekil görüntülerin sınıf dağılımı: halkalı leke 1.458, sağlıklı 972, Aculus 876.

Yakın kopyalar silinmedi; her görüntünün bir `group_id`'si var. **Aynı gruptaki
görüntüler asla farklı bölmelere (train/val/test) ya da farklı CV katlarına düşmemeli.**
Basit bir lojistik regresyonla ölçtüm: grupları görmezden gelen CV macro-F1'i
0,964, gruplu CV 0,958 veriyor. Fark küçük ama gerçek; raporda gösterilmeli.

---

## 4. Ekip içi kurallar

### Veriyi her zaman böyle yükle

```python
from zeytingoz.data import load_embeddings, load_split

X, y, index = load_embeddings()            # tüm tekil görüntüler
X_tr, y_tr, idx_tr = load_split("train")    # splits.csv'den sonra
groups = idx_tr["group_id"]                 # CV'de mutlaka groups= ver
```

`index` sütunları: `md5, path, label, label_id, group_id`.
Sınıf kimlikleri: `0 = healthy`, `1 = aculus_olearius`, `2 = peacock_spot`.

### Altın kurallar

1. **Test setine yalnızca bir kez, en sonda bakılır** (Uğur'un "holdout test" görevi). Model seçimi, eşik seçimi, hiperparametre ayarı hep train (+ val) üzerinde yapılır.
2. **Seed her zaman `config.SEED` (42)**; tekrarlı deneylerde `config.SEEDS` (42–46).
3. **CV her zaman `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)`** ve `groups=group_id`.
4. **Ölçekleyici (StandardScaler) Pipeline içinde olur**, böylece her CV katında yalnızca eğitim kısmına fit edilir.
5. Grafikler `results/figures/`, tablolar `results/` altına; dosya adları İngilizce ve küçük harf (`class_distribution.png`).

### Git düzeni

- `main` dalı her zaman çalışır durumda kalır.
- Her görev için dal aç: `git checkout -b omer/eda`, bitince PR aç, Uğur bakıp birleştirsin.
- Notebook'lar `notebooks/` altında, başında numara ve isim: `01_eda.ipynb`, `02_outliers.ipynb`.
- `data/raw/`, `data/field/` ve `models/` repoya **girmez** (`.gitignore` hallediyor). `data/processed/` (embedding'ler dahil) ve `splits.csv` **girer**; ikimiz aynı veri ve aynı bölmeyle çalışmalıyız.

### Arama sonuçlarının ortak formatı

Üç arama yöntemi de sonuçları aynı sütunlarla yazacak, karşılaştırma grafikleri
buna dayanıyor. Her satır bir deneme:

| Sütun | Açıklama |
|---|---|
| `method` | `grid`, `random`, `bayes` |
| `model` | `logreg`, `svm`, `rf`, `knn`, `hgb`, `mlp` |
| `seed` | 42–46 (grid için 42) |
| `trial` | 0'dan başlayan deneme sırası |
| `params` | JSON metni, ör. `{"C": 1.0, "gamma": "scale"}` |
| `f1_macro_mean`, `f1_macro_std` | 5 kat üzerinden |
| `accuracy_mean`, `precision_macro_mean`, `recall_macro_mean`, `specificity_macro_mean`, `roc_auc_ovr_mean` | 5 kat ortalamaları |
| `fold_f1_macro` | 5 katın skorları, JSON listesi (istatistiksel test için gerekli) |
| `fit_seconds` | deneme süresi |

Bu satırı `objective()` fonksiyonu üretecek (Uğur yazıyor); senin aramaların sadece
onu çağırıp sonucu CSV'ye ekleyecek.

---

## 5. Görevlerin — hangi sırayla

Görevlerin bir kısmı hemen başlayabilir, bir kısmı Uğur'un ortak kodunu bekliyor.

| Aşama | Ne zaman | Görevler |
|---|---|---|
| **A — Hemen başlayabilirsin** | Kurulumdan sonra | Veri seti gerekçesi, EDA görevlerinin hepsi, kopya raporu, train/val/test bölmesi, Dummy baseline, bakım önerisi metinleri, saha fotoğraflarını çekmek |
| **B — `objective()` ve `search_spaces.py` gelince** | Uğur haber verince | Grid Search, Random Search, arama stratejisi karşılaştırması, model karşılaştırma tablosu, istatistiksel test |
| **C — En iyi model belli olunca** | Model seçimi kararından sonra | Hata analizi, Grad-CAM, saha testinin değerlendirilmesi, model kartı içeriği |
| **D — Son hafta** | Sunumdan önce | Rapor, soru-cevap hazırlığı, ortak görevler |

**İlk öncelik: train/val/test bölmesi.** Uğur'un aramaları ve holdout testi
`splits.csv`'ye bağlı; bunu ilk gün bitirirsen kimse beklemez.

---

## 6. Görev görev nasıl yapılır

### Aşama A

#### A1. Veri seti seçim gerekçesi — ödev maddesi 1.1, 1.2, 1.3

Raporun "Veri Seti" bölümünün taslağı, yarım–bir sayfa. Şunlara cevap ver:
- **Neden bu problem?** Zeytin Ege ve Türkiye için önemli; yaprak hastalıklarının erken teşhisi verim kaybını azaltır.
- **Neden bu veri seti?** Türkiye'de (Denizli) toplanmış, Türkiye'de yaygın iki hastalığı içeriyor, hakemli bir dergide yayımlanmış.
- **Kaynak ve atıf:** Uğuz, S., & Uysal, N. (2021). *Classification of olive leaf diseases using deep convolutional neural networks.* Neural Computing and Applications, 33(9), 4133–4149. DOI: 10.1007/s00521-020-05235-5
- **Büyüklük / çeşitlilik / karmaşıklık uygunluğu:** 3.306 tekil görüntü, 3 sınıf, farklı arka planlar (beyaz zemin, ahşap masa); sınıflar arasında ince görsel farklar var (Aculus ile sağlıklı yaprak karışabiliyor). Bir haftalık proje için yeterince büyük, ama transfer öğrenme gerektirecek kadar az.

#### A2. Veri tipleri ve yapı tablosu — 2.1

`notebooks/01_eda.ipynb` içinde bir tablo: her sütun/özellik için tip ve açıklama.
- Görüntü: JPEG, RGB, 3 kanal, 8 bit, çözünürlük (çoğu 800×600; tamamını kontrol et).
- Etiket: kategorik (3 sınıf) → `label_id` ile sayıya çevrilmiş.
- Embedding: 1280 adet float32 sürekli değişken.
- `group_id`: gruplama değişkeni (model girdisi değil).

#### A3. Eksik / bozuk veri kontrolü — 2.1, 2.2

Görüntü verisinde "eksik değer"in karşılıkları: açılamayan dosya, boş (0 bayt)
dosya, etiketi anlaşılamayan dosya, tek kanallı ya da yanlış formatlı görüntü.
`prepare_data.py` bozuk ve etiketsiz dosyaları zaten raporluyor (şu an ikisi de 0).
Raporda bir paragraf: "Eksik değer doldurma gerekmedi çünkü …" ve kontrolün nasıl
yapıldığı. Embedding'lerde NaN olmadığı da `extract_embeddings.py`'de kontrol ediliyor.

#### A4. Sınıf dağılımı ve dengesizlik — 2.1, 2.2, 2.3

- Çubuk grafik: tekil görüntülerde sınıf başına sayı (ve yüzde).
- Dengesizlik oranı: en büyük / en küçük sınıf = 1.458 / 876 ≈ 1,66.
- Karar ve gerekçe: hafif dengesizlik → (1) bölmeler stratified, (2) ana metrik **macro-F1** (her sınıfa eşit ağırlık), (3) `class_weight="balanced"` arama uzayında bir seçenek olarak denenir. SMOTE gibi sentetik örnekleme gerekmez.

#### A5. Örnek görüntü ızgarası — 2.3

Her sınıftan 8–10 rastgele görüntü (seed 42), sınıf adları satır başlığı olarak.
`matplotlib` ile `plt.subplots(3, 8)`. Görüntüleri açarken `ImageOps.exif_transpose`
kullan, yoksa telefon fotoğrafları yan döner.

#### A6. Aykırı değer analizi — görüntü düzeyi — 2.1, 2.3

Her görüntü için çözünürlük, parlaklık, kontrast ve keskinlik hesapla. Bu kod test edildi:

```python
import numpy as np, pandas as pd
from PIL import Image, ImageOps, ImageFilter
from zeytingoz import config

idx = pd.read_csv(config.embeddings_index_path())
rows = []
for p in idx["path"]:
    with Image.open(config.RAW_DIR / p) as im:
        im = ImageOps.exif_transpose(im)
        w, h = im.size
        gray = im.convert("L")
        g = np.asarray(gray, dtype=np.float32)
        edges = np.asarray(gray.filter(ImageFilter.FIND_EDGES), dtype=np.float32)
    rows.append({"path": p, "width": w, "height": h,
                 "brightness": g.mean(),      # ortalama parlaklık
                 "contrast": g.std(),         # kontrast
                 "sharpness": edges.var()})   # Laplacian benzeri kenar varyansı; düşükse bulanık
stats = idx.merge(pd.DataFrame(rows), on="path")
```

- Her ölçüt için sınıflara göre histogram veya kutu grafiği.
- Aykırı tanımı: IQR kuralı (Q1 − 1,5·IQR altı veya Q3 + 1,5·IQR üstü).
- En bulanık, en karanlık ve en parlak 5'er görüntüyü göster.

#### A7. Aykırı değer analizi — embedding uzayı — 2.1, 2.2

Test edildi; %1 kontaminasyonla her yöntem 34, ikisi birden 12 görüntü işaretliyor:

```python
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
from zeytingoz import config
from zeytingoz.data import load_embeddings

X, y, idx = load_embeddings()
Xs = StandardScaler().fit_transform(X)
iso = IsolationForest(contamination=0.01, random_state=config.SEED).fit_predict(Xs) == -1
lof = LocalOutlierFactor(n_neighbors=20, contamination=0.01).fit_predict(Xs) == -1
outliers = idx[iso & lof]
```

- İkisinin de işaretlediği görüntüleri sınıflarıyla birlikte göster ve **gözle incele**: gerçekten hatalı / alakasız mı (yanlış etiket, yaprak yok, aşırı bulanık), yoksa sadece zor bir örnek mi?
- Karar tablosu: her aykırı için "tut / çıkar" ve gerekçesi. Varsayılan: gerçek hata yoksa **tut**, çünkü uygulamada da zor fotoğraflar gelecek. Çıkardıklarını `data/processed/excluded.csv` (md5, neden) dosyasına yaz; Uğur'la konuşup bölmeden önce uygulayalım.

#### A8. Kopya ve yakın kopya raporu — 2.1, 2.3

Bölüm 3'teki tabloyu temel al. İçerik:
- Birebir kopyaların nasıl bulunduğu (md5) ve sayıları, 24 train-test çakışmasından 3–4 örnek.
- Yakın kopyaların nasıl bulunduğu (embedding kosinüs benzerliği > 0,95, bağlı bileşenler) ve yan yana 3–4 örnek çift.
- Eşik seçiminin gerekçesi: 0,95'te en büyük grup 4 görüntü; eşik 0,92'ye inince gruplar zincirlenip 87 görüntülük bir gruba kadar büyüyor.
- Sızıntının etkisi: aynı model, grupsuz `StratifiedKFold` ve gruplu `StratifiedGroupKFold` ile → skor farkı.

Kopyaları bulmak için `manifest.csv`'deki `n_copies` ve `orig_split` sütunları yeterli.

#### A9. Train / val / test bölmesi — 3.3  ⭐ ilk öncelik

Bu kod test edildi; sonuç tam %70 / %15 / %15, sınıf oranları üç bölmede aynı,
hiçbir grup iki bölmeye düşmüyor:

```python
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from zeytingoz import config
from zeytingoz.data import load_embeddings

X, y, idx = load_embeddings()
sgkf = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=config.SEED)
fold = np.empty(len(idx), dtype=int)
for k, (_, te) in enumerate(sgkf.split(X, y, groups=idx["group_id"])):
    fold[te] = k
split = np.where(fold < 3, "test", np.where(fold < 6, "val", "train"))  # 3/20 test, 3/20 val
pd.DataFrame({"md5": idx["md5"], "split": split}).to_csv(config.SPLITS_PATH, index=False)
```

Fikir: veriyi 20 gruplu-stratified parçaya böl; 3'ü test, 3'ü val, 14'ü train.
Bunu `scripts/make_splits.py` olarak kaydet. Doğrulama çıktısında şunlar olsun:
bölme oranları, bölme × sınıf çapraz tablosu, "birden fazla bölmeye düşen grup: 0".
A7'de çıkarılacak görüntü olursa, onları bölmeden **önce** çıkar.

#### A10. Dummy baseline — 5.1

`DummyClassifier(strategy="most_frequent")` ve `DummyClassifier(strategy="stratified", random_state=42)`,
train bölmesinde 5 katlı gruplu CV. Beklenen macro-F1: most_frequent ≈ 0,20,
stratified ≈ 0,33–0,35. Bu iki satır model karşılaştırma tablosunun en altına girer;
"modelimiz şansa göre ne kadar iyi" sorusunun cevabı.

#### A11. Bakım önerisi metinleri — 6.1

Streamlit, teşhisten sonra kısa bir öneri gösterecek. Her sınıf için 3–5 madde:
hastalık nedir, belirtileri, genel kültürel önlemler (budama, havalandırma, dökülen
yaprakları toplama vb.) ve **"ilaçlama için ziraat mühendisine danışın"** uyarısı.
- Kaynak: Tarım ve Orman Bakanlığı / il tarım müdürlükleri / üniversite ziraat fakülteleri yayınları. Her maddenin kaynağı olsun.
- **İlaç adı ve dozu yazma.** Yanlış bilgi zarar verebilir.
- Çıktı: `app/recommendations.json`:

```json
{
  "healthy": {"title": "Sağlıklı yaprak", "items": ["..."], "sources": ["..."]},
  "aculus_olearius": {"title": "...", "items": ["..."], "sources": ["..."]},
  "peacock_spot": {"title": "Halkalı leke", "items": ["..."], "sources": ["..."]}
}
```

#### A12. Saha fotoğrafları — 4.2 (çekim şimdi, değerlendirme Aşama C'de)

Kampüs ve çevresinden 30–50 zeytin yaprağı fotoğrafı. Veri setine benzer çek: tek
yaprak, düz zemin (beyaz kâğıt), gün ışığı. Bir kısmını bilerek farklı çek (elde,
dalda, karışık arka plan) ki modelin sınırlarını görelim. Etiketi bilemeyeceğimiz
için gözle "sağlıklı görünüyor / lekeli" diye not al. `data/field/` altına koy, repoya
**ekleme** (boyut).

### Aşama B — Uğur'un `objective()` fonksiyonu gelince

Uğur hazır olunca şunları verecek:
- `src/zeytingoz/metrics.py`: tüm metrikler, özgüllük dahil.
- `src/zeytingoz/objective.py`: `objective(model_name, params, seed) → dict` (bölüm 4'teki satır formatı).
- `src/zeytingoz/search_spaces.py`: her model için `GRID[model]` (sabit noktalar) ve Random/Bayes için aralıklar. Bunu birlikte belirleyeceğiz.

**Eşit bütçe kuralı:** Bir model için grid'de N nokta varsa, Random ve Bayes de o
model için tam N deneme yapar. Böylece karşılaştırma adil olur.

#### B1. Grid Search — 3.2

```python
from sklearn.model_selection import ParameterGrid
for model_name, grid in GRID.items():
    for trial, params in enumerate(ParameterGrid(grid)):
        row = objective(model_name, params, seed=42)
        row.update(method="grid", trial=trial)
        # results/grid_results.csv dosyasına ekle (her denemeden sonra; çökerse kaybolmasın)
```

Grid deterministik olduğu için tek seed yeterli.

#### B2. Random Search — 3.2

Aynı döngü ama `ParameterSampler(DIST[model_name], n_iter=len(ParameterGrid(GRID[model_name])), random_state=seed)`,
`config.SEEDS` içindeki 5 seed için. Sürekli parametreler (C, learning rate vb.) için
`scipy.stats.loguniform` kullan.

#### B3. Arama stratejisi karşılaştırması — 3.2, 5.1

Projenin **en önemli grafiği** bu. Her model için:
- **"O ana kadarki en iyi skor – deneme sayısı" eğrisi:** x = deneme sayısı, y = o ana kadarki en iyi `f1_macro_mean`. Random ve Bayes için 5 seed'in ortalaması ve ± std bandı; Grid tek çizgi. Not: Grid'in sırası parametre sırasına bağlı; adil olsun diye Grid denemelerini de rastgele sırayla çizebilirsin (bunu raporda belirt).
- **Özet tablo:** yöntem × model → en iyi skor (ortalama ± std), toplam süre, en iyi skora ulaşmak için gereken deneme sayısı.
- **İstatistiksel test (Wilcoxon işaretli sıralar testi, `scipy.stats.wilcoxon`):** Dikkat: 5 seed ile Wilcoxon'un ulaşabileceği en küçük p değeri 0,0625, yani tek modelde anlamlılık **asla** çıkmaz. Bu yüzden Random ve Bayes'i **6 model × 5 seed = 30 eşleşmiş çift** üzerinden karşılaştır. Grid'i ise model başına en iyi skorlarla (6 çift) karşılaştır ve küçük örneklem uyarısını raporda yaz.

#### B4. Model karşılaştırma tablosu — 4.1, 4.2, 5.1

Her model için üç yöntemin bulduğu en iyi konfigürasyonu al; tabloda:
doğruluk, kesinlik, duyarlılık, özgüllük, F1 (macro), ROC-AUC — hepsi 5 kat
ortalama ± std — ve eğitim / tahmin süresi. Altına Dummy satırları. Bir de çubuk
grafik (macro-F1, hata çubuklu). Çıktılar: `results/model_comparison.csv` ve grafik.

#### B5. İstatistiksel karşılaştırma (en iyi iki model) — 5.1

Aynı CV katlarındaki skorlar bağımsız değildir, düz t-testi fazla iyimser çıkar.
Doğru yöntem **Nadeau–Bengio düzeltilmiş t-testi**. Test edilmiş kod:

```python
import numpy as np
from scipy import stats

def corrected_ttest(scores_a, scores_b, n_train, n_test):
    """Aynı katlardaki skorlar (ör. 5 seed × 5 kat = 25 değer) için düzeltilmiş t-testi."""
    d = np.asarray(scores_a) - np.asarray(scores_b)
    k = len(d)
    t = d.mean() / np.sqrt((1 / k + n_test / n_train) * np.var(d, ddof=1))
    p = 2 * stats.t.sf(abs(t), df=k - 1)
    return t, p
```

5 katlı CV'de `n_test / n_train = 1/4`. Skorlar `fold_f1_macro` sütunundan gelir.
Yorum: p < 0,05 ise fark anlamlı. Anlamlı değilse "daha basit / hızlı modeli seçmek
makul" argümanı model seçim kararını destekler.

### Aşama C — En iyi model belli olunca

#### C1. Hata analizi — 4.1

Uğur holdout testini çalıştırınca test tahminlerini (`results/test_predictions.csv`:
md5, path, y_true, y_pred, olasılıklar) verecek. Sen:
- Yanlış sınıflanan tüm test görüntülerinin galerisi: gerçek → tahmin, güven skoru.
- Hangi sınıf çiftleri karışıyor (karmaşıklık matrisinden)?
- Ortak noktalar: bulanık mı, karanlık mı, leke çok mu küçük, arka plan farklı mı? A6'daki ölçütlerle karşılaştır.
- Bir paragraf yorum + "nasıl iyileştirilir" önerileri.

#### C2. Grad-CAM — Ek (özgünlük)

Modelin yaprağın hangi bölgesine bakarak karar verdiğini gösteren ısı haritası.
- Kütüphane: `pip install grad-cam` (paket adı `pytorch_grad_cam`).
- Model: EfficientNet-B0 omurgası + PyTorch'ta yazılmış sınıflandırıcı başlığı, tek bir `nn.Module` olarak. Hedef katman: `model.conv_head` (timm efficientnet_b0).
- En iyi model SVM gibi türevlenemeyen bir model çıkarsa, Grad-CAM için aynı embedding'ler üzerinde eğitilmiş lojistik regresyon veya MLP başlığı kullanılır; bu raporda açıkça belirtilir.
- Çıktı: `src/zeytingoz/gradcam.py` içinde `gradcam(image) → ısı haritası bindirilmiş görüntü` (Streamlit bunu çağıracak) + her sınıftan doğru ve yanlış tahmin örnekleri.

#### C3. Saha testi değerlendirmesi — 4.2

A12'deki fotoğrafları modele ver. Tablo: fotoğraf, senin notun, tahmin, güven.
Ayrıca "düz zeminde çekilenler" ile "farklı ortamda çekilenler"in güven skorlarını
karşılaştır. Bu, **alan kayması (domain shift)** bulgusu olarak raporda ve sunumda
çok güçlü durur.

#### C4. Model kartı sekmesi içeriği — 6.1, 7.2

Streamlit'teki "Model Kartı" sekmesinin metni (`app/model_card.md`):
- Model ne yapar, hangi veriyle eğitildi
- Test metrikleri
- Sınırlamalar: yalnızca 3 sınıf, Denizli verisi, düz zeminde tek yaprak; farklı hastalıklar tanınmaz
- Kullanım uyarısı: karar destek aracıdır, uzman görüşünün yerine geçmez

### Aşama D — Son hafta

#### D1. Rapor — 7.1, 7.2

Başlıklar ödevin adımlarıyla **birebir** aynı olsun ki hoca kontrol listesini kolayca işaretlesin:

1. Veri Seti Seçimi
2. Veri Analizi ve Ön İşleme (EDA, eksik/bozuk veri, aykırı değerler, kopya ve sızıntı, ön işleme, görselleştirme)
3. Model Seçimi ve Eğitim (aday modeller, hiperparametre aramaları, bölme stratejisi)
4. Model Değerlendirmesi (metrikler, CV + holdout, öğrenme eğrisi, hata analizi)
5. En İyi Modelin Seçimi ve Dağıtımı (karşılaştırma, istatistiksel test, API, Streamlit Cloud)
6. Arayüz Tasarımı (ekran görüntüleri)
7. Sonuç, Sınırlamalar ve Gelecek Çalışmalar
8. Kaynakça

Sen ana metni yaz; Uğur kendi kısımlarının (embedding, ön işleme pipeline'ı, Optuna,
holdout test, dağıtım) teknik paragraflarını ekleyecek.

#### D2. Soru-cevap hazırlığı — 7.1, 7.2

Hocanın sorabileceği sorular ve kısa cevapları:
- Neden bu veri seti? Neden görüntüyü doğrudan değil de embedding'i sınıflandırıyorsunuz?
- Grid, Random ve Bayes arasındaki fark ne? Bayes neden daha az denemede iyi sonuç bulur?
- Veri sızıntısını nasıl önlediniz? `group_id` ne işe yarıyor?
- Özgüllüğü 3 sınıf için nasıl hesapladınız? (Her sınıf için "bu sınıf mı, değil mi" ayrımıyla, sonra ortalama)
- Neden accuracy yerine macro-F1?
- Test setini kaç kez kullandınız?
- Model hangi durumlarda yanılıyor?

---

## 7. Metrikler — hepimiz aynı tanımı kullanıyoruz

Ödev "hassasiyet" diyor; Türkçede bu hem **kesinlik (precision)** hem **duyarlılık
(recall / sensitivity)** için kullanılıyor. İkisini de raporluyoruz.

| Metrik | Tanım (her sınıf için, "bu sınıf mı değil mi") | Ortalama |
|---|---|---|
| Doğruluk | doğru tahmin / tüm tahminler | — |
| Kesinlik | TP / (TP + FP) | macro |
| Duyarlılık | TP / (TP + FN) | macro |
| **Özgüllük** | TN / (TN + FP) | macro |
| F1 | kesinlik ve duyarlılığın harmonik ortalaması | macro (**ana metrik**) |
| ROC-AUC | olasılıklar üzerinden, bire karşı hepsi | macro |

Özgüllük scikit-learn'de hazır yok. Uğur'un `metrics.py`'si şu mantıkla hesaplayacak
(test edildi):

```python
import numpy as np
from sklearn.metrics import confusion_matrix

def specificity_per_class(y_true, y_pred, n_classes=3):
    cm = confusion_matrix(y_true, y_pred, labels=range(n_classes))
    tn = cm.sum() - cm.sum(axis=0) - cm.sum(axis=1) + np.diag(cm)
    fp = cm.sum(axis=0) - np.diag(cm)
    return tn / (tn + fp)
```

---

## 8. Takıldığında

- Kurulumda veya veri yüklemede bir hata alırsan hata mesajının tamamını gönder.
- Bir karar gerekiyorsa (aykırı görüntüyü çıkaralım mı, grid'de kaç nokta olsun vb.) kendi başına karar verme, tabloda durumu **Takıldı** yap ve yaz.
- Uğur'dan bir şey bekliyorsan (`objective()`, test tahminleri) tablodaki ilgili görevin durumuna bak.

Kolay gelsin! 🫒
