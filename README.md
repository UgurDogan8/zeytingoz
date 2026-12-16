# ZeytinGöz

Zeytin yaprağı hastalık teşhisi (sağlıklı / Aculus olearius / halkalı leke) ve
Grid, Random ve Bayesian (Optuna TPE) hiperparametre aramalarının **eşit bütçeyle**
karşılaştırılması. İzmir Bakırçay Üniversitesi, Makine Öğrenmesi dersi projesi.

Ekip: Ömer, Uğur

## Klasör yapısı

```
zeytingoz/
├── src/zeytingoz/        ortak kod: config, veri, metrikler, modeller, arama uzayları, amaç fonksiyonu
├── scripts/              komut satırından çalışan adımlar
├── tests/                birim testleri (python -m pytest)
├── data/raw/             ham görüntüler (repoya girmez)
├── data/processed/       manifest, embedding'ler, splits.csv (repoda)
├── docs/                 ekip rehberleri, ön işleme dokümanı ve şeması
├── results/              deney logları ve grafikler
├── notebooks/            EDA ve analiz notebook'ları
├── app/                  Streamlit uygulaması ve örnek görüntüler
├── api/                  FastAPI tahmin servisi
└── models/               model paketleri (.joblib, repoya girmez)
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

## Hiperparametre aramaları

Aramalar yalnızca **train** bölmesinde, 5 katlı gruplu CV ile yapılır (`splits.csv` gerekir).
Üç yöntem de aynı amaç fonksiyonunu, aynı CV katlarını ve aynı bütçeyi kullanır.

```bash
python scripts/run_search.py --method grid   --n-jobs 2   # 110 deneme, tek seed
python scripts/run_search.py --method random --n-jobs 2   # 5 seed x 110
python scripts/run_search.py --method bayes  --n-jobs 2   # Optuna TPE, 5 seed x 110
python scripts/run_search.py --method grid --models logreg --max-trials 2 --out-dir .cache/hpo_smoke
```

Sonuçlar `results/<yöntem>_results.csv` dosyasına deneme başına bir satır olarak yazılır.
Aynı protokolle devam edilebilir. Bayes kayıtları korunur ve yeni öneriler kesintisiz koşudan
farklı olabilir. Arama tasarımı, manifest, uyumluluk ve devam kuralları
[HPO protokolünde](docs/hpo_protocol.md) açıklanır.

| Model | Grid noktası = her yöntemin bütçesi | Aranan hiperparametreler |
|---|---|---|
| Lojistik Regresyon | 12 | C, class_weight |
| SVM (RBF, Platt kalibrasyonlu) | 20 | C, gamma |
| Random Forest | 12 | n_estimators, max_features, max_depth, min_samples_leaf |
| k-NN | 24 | n_neighbors, weights, metric |
| HistGradientBoosting (+PCA) | 24 | learning_rate, max_leaf_nodes, l2_regularization, min_samples_leaf, PCA bileşen sayısı |
| MLP | 18 | hidden_layer_sizes, alpha, learning_rate_init, batch_size |

Arama uzayları `src/zeytingoz/search_spaces.py` içinde tek yerde tanımlı. Ortak ortam kurulumu ve yöntem dizinleri [HPO protokolünde](docs/hpo_protocol.md) belgelenmiştir.

**Smoke araması (deneme):** geçici bölmeyle çalışan aramalar sonuçlarını `results/smoke/`
altına yazar (git dışı); geçici bölmeyle `results/`'a yazmak reddedilir.
```powershell
$env:ZEYTINGOZ_SPLITS_PATH = ".cache/dev_splits.csv"
foreach ($m in "grid","random","bayes") { python scripts/run_search.py --method $m --models logreg knn --max-trials 3 --n-jobs 5 }
```

### Sonuçların analizi

`src/zeytingoz/analysis.py` Streamlit'in ve karşılaştırma analizinin ortak modülüdür:
`best_so_far` ("o ana kadarki en iyi skor – deneme sayısı", koşuların ortalaması ± std),
`summary_table` (yöntem × model: en iyi skor, en iyiye ulaşılan deneme, süre, deneme sayısı),
`best_params`. Grid'in deneme sırası sabit olduğundan eğrisi sıraya bağlıdır; bu yüzden
`grid_permutations=5` ile grid sonuçları `config.SEEDS` ile 5 rastgele sıraya sokulup ortalaması
alınır (yeni deneme yapılmaz). **Grid eğrisi, grid noktalarının 5 rastgele sırasının ortalamasıdır.**

Optuna grafikleri (optimizasyon geçmişi, parametre önemi, parametre–skor ilişkisi):
```bash
python scripts/analyze_optuna.py        # results/hpo/bayes/optuna.db -> results/figures/optuna/
```
Önem ve slice grafiklerinde 5 seed'in denemeleri birleştirilir. Geçici bölmede
`results/smoke/bayes/optuna.db` okunur, grafik başlıklarında "[DENEME]" yazar.

G10 akademik karşılaştırması, Grid’i kayıtlı tek deneme sırasında gösterir.
Random ve Bayes için eşit koşu bütçesinde beş arama seed’i kullanılır. Model
tablosu, Wilcoxon ve eşleşmiş tekrarlı CV bulguları resmî A9 train’e dayanır.
[HPO yöntemleri](docs/report_sections/04_hpo_yontem_karsilastirmasi.md) · [Model karşılaştırması](docs/report_sections/05_model_karsilastirmasi.md) · [İstatistiksel karşılaştırmalar](docs/report_sections/06_istatistiksel_karsilastirmalar.md)

### Arama sonrası adımlar (tek komut)

Üç arama bitince `post_search.py`, `results/hpo/{grid,random,bayes}/` dizinlerindeki manifestleri, CSV'leri ve Bayes SQLite kayıtlarını
doğrular. Her yöntem, model ve seed için beklenen tamamlanmış denemeleri kontrol eder. Eksik varsa hangi
yöntem/model/seed'in eksik olduğunu yazıp durur. Kontrol geçerse sırayla
`analyze_optuna.py`, `learning_curves.py` ve `calibrate_threshold.py` çalışır. Bir adım hata
verirse durur ve sonunda her adımın süresini ve yazdığı dosyaları özetler. Model ve
parametreler **elle** verilir; en iyi model otomatik seçilmez. Test bölmesi hiçbir adımda
yüklenmez (`data.forbid_splits("test")`; yüklemeye kalkan adım hata verir).
Öğrenme eğrisi ve kalibrasyon model seçiminden sonra yalnızca seçilen model için çalışır; o zamana
kadar `--steps analyze_optuna` yeterlidir (`--model/--params` gerekmez, val de yasaklanır).
```powershell
python scripts/post_search.py --steps analyze_optuna                                         # kontrol + Optuna grafikleri
python scripts/post_search.py --model svm --params '{"C": 10, "gamma": 0.0005}' --dry-run   # sırayı göster
python scripts/post_search.py --model svm --params '{"C": 10, "gamma": 0.0005}' --n-jobs 5
```
Geçici bölmede `results/smoke/` kontrol edilir; smoke aramalar için `--models logreg knn --max-trials 3`
(`--max-trials` gerçek bölmede reddedilir).

## Geçici bölme (yalnızca script denemek için)

Gerçek `splits.csv` gelmeden script'leri denemek için rehberdeki A9 koduyla geçici
bir bölme üretilir. Bu bölmeyle elde edilen **hiçbir sayı rapora girmez**; çıktılar
`results/dev/` altına yazılır (git dışı) ve grafik başlıklarında "[GEÇİCİ bölme]" yazar.
```powershell
python scripts/make_dev_split.py                       # .cache/dev_splits.csv
$env:ZEYTINGOZ_SPLITS_PATH = ".cache/dev_splits.csv"   # bu oturumdaki script'ler geçici bölmeyi kullanır
Remove-Item Env:ZEYTINGOZ_SPLITS_PATH                  # gerçek bölmeye dön
```

## Holdout testi ve öğrenme eğrileri

**Protokol: test seti tek kullanımlık.**
1. Aramalar ve model seçimi yalnızca **train** (gruplu CV) ve **val** üzerinde yapılır.
2. "Dondurulmuş mu, fine-tune mu?" kararı **val** üzerinde verilir: `scripts/compare_on_val.py`
   iki yaklaşımı aynı val bölmesinde, aynı metriklerle ve seed ortalaması ± std ile yan yana koyar.
   `--best-of` her model için üç yöntemin tüm denemeleri içinden train-CV macro-F1'i en yüksek
   konfigürasyonu seçer (val seçimde kullanılmaz). Tabloda sınıf bazlı duyarlılık / özgüllük,
   eğitim süresi ve CPU'da görüntü başına uçtan uca çıkarım süresi de var:
   `results/model_selection/val_comparison.{csv,md}`.
   Aynı adaylar için `scripts/analyze_candidates.py` val olasılıklarıyla kalibrasyonu (ECE, Brier,
   log-loss, güvenilirlik diyagramı, kapsama–doğruluk; eşik seçilmez) ve yalnızca train'de gruplu
   5 katla öğrenme eğrilerini (`forbid_splits("val", "test")`) üretir.
3. Testte **yalnızca seçilen TEK model** değerlendirilir. Dondurulmuş model seçildiyse
   `--model/--params` (ve kalibrasyon yöntemi), fine-tune seçildiyse train+val ile yeniden
   eğitilmiş ağırlıklarla `--finetuned`. İki yol da aynı tek kullanım korumasına ve aynı log'a
   tabidir; fine-tune için ayrı bir istisna yoktur. Kaybeden yaklaşım testte hiç ölçülmez.

**Holdout testi** model seçim kararından sonra, açık model ve parametrelerle **bir kez**
çalıştırılır: train+val ile yeniden eğitir, testte değerlendirir.
```bash
python scripts/evaluate_holdout.py --model svm --params '{"C": 10, "gamma": 0.0005}' --dry-run   # önce kontrol
python scripts/evaluate_holdout.py --model svm --params '{"C": 10, "gamma": 0.0005}'
```
- `--dry-run`: model, parametreler, örnek sayıları ve ön kayıt denetimini gösterir. Test setine
  dokunmaz: embedding dosyası `mmap_mode="r"` ile açılır, yalnızca train/val satırları kopyalanır;
  etiketler yalnızca train/val için okunur. Log'a ve işarete yazmaz.
- **Tek kullanım, `--force` yok** ([ön kayıt değişikliği 1](docs/holdout_preregistration_amendment.md)):
  test yüklenmeden önce `git rev-parse --git-common-dir` altında `zeytingoz_holdout_used.json`
  işareti `O_CREAT | O_EXCL` ile atomik olarak oluşturulur (bütün worktree'lerde ortak), ardından
  `results/holdout_log.csv`'ye "başladı" satırı yazılır (repoya girer). İşaret, `results/holdout/`
  ya da log kaydı varsa script çalışmaz ve önceki kullanımları gösterir.
- **Deneme modu (resmî değil):** `ZEYTINGOZ_SPLITS_PATH` ile verilen sentetik bölmede çıktılar her
  seferinde `results/dev/holdout_trial/<zaman>/` altına yazılır. Bölmenin train/val/test satırlarında
  gerçek A9 test görüntüsü ya da grubu varsa çalışmaz (A9 testini `reserved` gibi bir etiketle dışarıda
  tutun).
- Çıktılar (`results/holdout/`): `metrics.json` (tüm metrikler + sınıf bazlı rapor),
  `confusion_matrix.png`, `roc_curves.png`, `test_predictions.csv` (md5, path, y_true, y_pred,
  olasılıklar; hata analizi için). Model paketi: `models/final_<model>.joblib`.
- `--from-results` (arama sonuçlarındaki en iyi konfigürasyon) yalnızca geçici bölmede çalışır.

### Fine-tune (Kaggle GPU) ve val karşılaştırması

`scripts/finetune.py` EfficientNet-B0'ın son blok(lar)ını ve başlığını ham görüntülerden eğitir:
yalnızca **train** görüntüleri; erken durdurma ve en iyi epoch, train içinden ayrılan **gruplu iç
doğrulama** kümesiyle (`StratifiedGroupKFold(group_id)` 7 katın ilki ≈ %14, seed 42) seçilir.
**Val** eğitimde hiç görülmez, eğitim bitince bir kez ölçülür; böylece `compare_on_val.py`'deki
karşılaştırma dondurulmuş modellerle aynı koşuldadır. Augmentation yalnızca eğitimde (yatay/dikey
çevirme, ±15° döndürme, renk değişimi). Script `forbid_splits("test")` altında çalışır; train ve
val'deki tüm ham görüntü yolları büyük/küçük harfe duyarlı kontrol edilir (Kaggle Linux).
```bash
python scripts/finetune.py --seeds 42 43 44                          # GPU; her seed ayrı klasör
python scripts/finetune.py --subset 12 --epochs 1 --device cpu       # CPU'da hızlı deneme
python scripts/compare_on_val.py --best-of mlp logreg svm --runs effb0_u2
# fine-tune seçilirse:
python scripts/finetune.py --refit-trainval --from-run effb0_u2      # epoch = seed'lerin en iyi epoch medyanı
python scripts/evaluate_holdout.py --finetuned models/finetune/effb0_u2_trainval.pt --dry-run
```
Çıktılar: `results/finetune/<çalıştırma>/seed<s>/` (`history.csv`, `val_metrics.json`, `config.json`),
ağırlıklar `models/finetune/`. Holdout, başka bir bölme dosyasıyla eğitilmiş ya da train+val ile
yeniden eğitilmemiş ağırlıkları reddeder. Kaggle'da çalıştırmak için
`notebooks/kaggle_finetune.ipynb` (başındaki hesap / internet / GPU talimatlarına bakın; repo
herkese açık, token ya da Kaggle secret'ı gerekmez).
Kaggle'da çalıştırmak için kendi hesabınızla `kaggle kernels init -p notebooks` ile metadata oluşturun
(GPU ve internet açık).

**Öğrenme ve doğrulama eğrileri** yalnızca train bölmesinde, aramalarla aynı 5 gruplu katla:
```bash
python scripts/learning_curves.py --model svm --params '{"C": 10, "gamma": 0.0005}' --n-jobs 5
```
`results/figures/learning_curve_<model>.png` ve `validation_curve_<model>_<parametre>.png`
(sayısal değerler aynı adla `.csv`). Doğrulama eğrisinin parametresi modele göre seçilir
(logreg/svm `C`, knn `n_neighbors`, rf `max_features`, hgb `learning_rate`, mlp `alpha`);
`--param` ile değiştirilebilir.

## Kalibrasyon ve çekimser kalma eşiği

Model **train** ile eğitilir, **val** bölmesinde değerlendirilir; test seti kullanılmaz.
```bash
python scripts/calibrate_threshold.py --model svm --params '{"C": 10, "gamma": 0.0005}'
python scripts/calibrate_threshold.py --model svm --params '{"C": 10, "gamma": 0.0005}' --rule coverage --target 0.9
```
- Kalibrasyon yöntemleri `build_model(calibration=...)` ile tek yerden kurulur:
  `none` (kalibrasyon yok; svm'de olasılıklar softmax(decision_function), kalibre edilmemiş),
  `sigmoid` ve `isotonic` (tek kalibrasyon katmanı, gruplu CV). SVM'de kalibratör
  `StandardScaler` ile `SVC`'yi birlikte sarar ve 3 gruplu kat kullanır. SVM'nin varsayılanı sigmoid'dir.
- Val'de ECE, log-loss, Brier ve güvenilirlik diyagramı; en düşük ECE'li yöntem seçilir
  (fark 0,005'ten küçükse daha basit olan).
- Kapsama–doğruluk eğrisinden eşik **önceden belirlenmiş kuralla** seçilir. Varsayılan:
  cevap verilen örneklerde doğruluk ≥ %97 olan en düşük eşik.
- Sonuç `results/calibration/abstain_threshold.json`. Son model **aynı kalibrasyonla** paketlenmelidir:
  `evaluate_holdout.py ... --calibration <seçilen yöntem>` (uyuşmazsa script uyarır).
- **Uygulamadaki final eşik 0,57'dir:** `config.ABSTAIN_THRESHOLD`, ön kayıtta sabitlenen
  `results/final/abstention_threshold.json`'u okur (yoksa 0,60; geçici bölmeyle ya da test yüklenerek
  seçilmiş dosyayı reddeder). Eşik val'de seçildi; testte cevap verilen görüntülerde doğruluk %97,3.

## Dağılım dışı (OOD) koruması

Sınıflandırıcı kapalı kümedir: yaprak olmayan bir fotoğrafı da üç sınıftan birine, bazen
%97 güvenle atar. Bu yüzden güven eşiğinden bağımsız ikinci bir kontrol var
(`src/zeytingoz/ood.py`):

- **Referans:** yalnızca train bölmesinin dondurulmuş EfficientNet-B0 embedding'leri (L2 normalize).
  Test bölmesi hiçbir adımda yüklenmez (`forbid_splits("test")`).
- **Skor:** en yakın 10 train embedding'ine ortalama kosinüs uzaklığı. Skor her zaman
  dondurulmuş omurganın embedding'iyle hesaplanır (son model fine-tune olsa bile).
- **Eşik:** val skorlarının 99. persentili (gerçek yaprakların ~%1'i reddedilir); skor > eşik
  ise `is_ood`. Val'in train'le md5 ve `group_id` paylaşmadığı eşikten önce doğrulanır.

```bash
python scripts/calibrate_ood.py     # app/ood_threshold.json (eşik, k, persentil, referans sayısı, tarih, sha256)
python scripts/evaluate_ood.py      # data/ood/ (git dışı) + val: AUROC, yakalama ve yanlış red oranları
```
`evaluate_ood.py` alt kümeleri dosya adı önekinden ayırır (`telefon_`, `bitki_`, `nesne_`;
kaynaklar `data/ood/SOURCES.md`) ve şunları yazar: `results/ood/ood_eval.csv` (AUROC, eşikte
yakalama ve yanlış red; val %95 persentili yalnızca bilgi sütunu), `results/ood_predictions.csv`
(görüntü başına skor, karar, sınıflandırıcı tahmini), `results/ood/ood_wood.csv` (ahşap yüzey
fotoğraflarında tahmin dağılımı) ve `results/figures/ood_scores.png`. OOD seti eşik seçiminde
kullanılmaz. **Keşifsel (ön kayıt dışı):** `results/ood_predictions.csv` ve `results/ood/ood_wood.csv`'deki sınıf ve güven sütunları, holdout'tan sonra final paketle (`logreg (final)`, model-v1) yeniden üretildi. OOD skorları ve kararları (`ood_score`, `is_ood`, `is_ood_p95`) sınıflandırıcıdan bağımsızdır ve değişmedi. Bu tablo ön kayıtlı holdout sonuçlarının parçası değildir; yaprak olmayan görüntülerde modelin ne dediğini gösteren betimsel bir kontroldür.
 Embedding dosyası ya da train bölmesi
değişirse uygulama eski eşiği kullanmaz, açılışta hata verir: eşiği yeniden hesaplayın.

## Metrikler

Doğruluk, kesinlik, duyarlılık, **özgüllük** (sınıf bazlı, bire karşı hepsi), F1
(macro, ana metrik), ağırlıklı F1 ve ROC-AUC (OvR). Tanımlar `src/zeytingoz/metrics.py`.

## Tahmin, API ve arayüz

Model paketi tek bir `.joblib` dosyasıdır: EfficientNet-B0 ağırlıkları + eğitilmiş
sınıflandırıcı Pipeline'ı (`src/zeytingoz/inference.py`). Görüntü ön işlemesi
embedding çıkarmayla aynı koddan gelir (`src/zeytingoz/features.py`).

**Final model (varsayılan).** `model-v1` Release'indeki `final_logreg.joblib`: dondurulmuş
EfficientNet-B0 + lojistik regresyon, holdout çalıştırmasında (`962b0c8`) train+val ile eğitildi.
Ön kayıt `02921bd`, sha256 `73488cf5be938d24568296115b06c27e37494b92f493cd1cc6d7ab6a00696680`.

**Geçici geliştirme modeli.** Arayüz geliştirmek için tüm 3.306 görüntüyle (test
dahil) eğitilir; skorları **raporda kullanılmaz**, dosya adında `dev` geçer. Artık varsayılan
değildir; yalnızca `ZEYTINGOZ_MODEL` ile seçilir ve seçilirse arayüz uyarı gösterir:
```bash
python scripts/train_dev_model.py            # models/dev_logreg.joblib (logreg, C=0.01)
```

Hangi paketin yükleneceği `ZEYTINGOZ_MODEL` ortam değişkeniyle seçilir (yerel yol
veya URL; URL'den indirilen paket `models/cache/` altında önbelleğe alınır).
Verilmezse final paket kullanılır: yerelde `models/final_logreg.joblib` varsa o, yoksa `model-v1`
Release'i; ikisi de `config.MODEL_RELEASE`'teki sha256 ile doğrulanır. Yerel örnek:
```powershell
python scripts/train_dev_model.py --model knn          # models/dev_knn.joblib
$env:ZEYTINGOZ_MODEL = "models/dev_knn.joblib"
```

```python
from zeytingoz.inference import Predictor
Predictor.load().predict("app/examples/healthy.jpg")
# {'label': 'healthy', 'label_tr': 'Sağlıklı', 'probabilities': {...}, 'confidence': 0.99,
#  'ood_score': None, 'is_ood': None}

from zeytingoz.ood import OODDetector       # OOD kontrolü için dedektör verilir (API ve arayüz verir)
Predictor.load(ood=OODDetector.from_threshold_file()).predict("app/examples/healthy.jpg")
# {..., 'ood_score': 0.126, 'is_ood': False}
```

### API (FastAPI)

```bash
uvicorn api.main:app --port 8000          # repo kökünden
# Swagger: http://127.0.0.1:8000/docs
curl http://127.0.0.1:8000/health
curl -F "file=@app/examples/healthy.jpg;type=image/jpeg" http://127.0.0.1:8000/predict
```

| Uç nokta | Dönüş |
|---|---|
| `GET /health` | 200 model yüklü (`model`, `purpose`, `classes`); 503 model veya OOD indeksi yüklenemedi |
| `POST /predict` (form alanı `file`) | 200 `label`, `label_tr`, `probabilities`, `confidence`, `ood_score`, `is_ood` |

`is_ood: true` ise görüntüde zeytin yaprağı algılanmadı: sınıf ve olasılıklar yine döner,
ama istemci bunları teşhis olarak göstermemeli (Streamlit göstermez).

Hata kodları: 400 boş dosya, 413 10 MB'tan büyük ya da 40 megapikselden yüksek çözünürlük,
415 içerik türü `image/*` değil, 422 görüntü bozuk, yarıda kesilmiş, görüntü değil ya da biçimi
JPG/PNG/WEBP/BMP dışında, 503 model veya OOD indeksi yok. Görüntü hatalarında yanıt
`{"detail": {"error": ..., "message": ..., "detail": ...}}` biçimindedir. API ve Streamlit, görüntüyü
modele ve ekrana vermeden önce aynı fonksiyonla doğrular (`src/zeytingoz/image_validation.py`).

### Arayüz (Streamlit)

```bash
streamlit run app/streamlit_app.py        # http://localhost:8501
```

Uygulama modeli doğrudan çağırır (API'nin açık olması gerekmez). Sekmeler:

| Sekme | İçerik |
|---|---|
| Teşhis | Dosya yükleme, kamera, "Örnek görüntüyle dene"; olasılık çubukları ve güven skoru. Güven `config.ABSTAIN_THRESHOLD` (final eşik 0,57) altındaysa "Emin değilim" uyarısı ve en olası iki sınıf. Grad-CAM ve bakım önerisi (`app/recommendations.json`) için ayrılmış alanlar. |
| Model Karşılaştırma ve HPO Laboratuvarı | `results/hpo/` (ya da deneme için `results/smoke/`) altındaki yöntem dizinlerinden: özet tablo, interaktif model ve yöntem seçimi, en iyi skor–deneme eğrileri (ortalama ± std), süre karşılaştırması, en iyi parametreler |
| Model Kartı | `app/model_card.md` ve yüklü model paketinin bilgileri |

**Örnek görüntüler** (`app/examples/`) şimdilik her sınıftan birer tane. `splits.csv`
gelince **test bölmesinden yeniden seçilecek**, böylece demoda son model bu
görüntüleri eğitimde görmemiş olur: `python scripts/select_app_examples.py` (her sınıftan bir,
beyaz zeminli, ahşap zemin hiç; seçim ve kural `app/examples/selection.json`'a yazılır;
ayrıntı: `app/examples/README.md`).

Streamlit kurulu paketleri (`zeytingoz`) yalnızca açılışta yükler; `src/` altında
değişiklik yaptıysanız uygulamayı yeniden başlatın.

### Deploy (Streamlit Community Cloud)

| Ayar | Değer |
|---|---|
| Ana dosya | `app/streamlit_app.py` |
| Python | 3.12 (deploy'dan sonra değiştirilemez) |
| Bağımlılıklar | `app/requirements.txt` (Community Cloud önce giriş dosyasının klasörüne bakar) |
| Secrets | `.streamlit/secrets.toml.example` şablonu: `GITHUB_TOKEN` |

- **İki requirements dosyası:** Kökteki `requirements.txt` yerel geliştirme içindir
  (tam torch, optuna, fastapi, pytest). `app/requirements.txt` yalnızca uygulamanın
  ihtiyacını içerir ve torch'un **CPU sürümünü** (Linux, Python 3.12 wheel'i) kullanır.
- **Paket kurulumu yok:** Community Cloud `pip install -e .` çalıştırmaz; uygulama
  `zeytingoz`'u bulamazsa `src/` klasörünü `sys.path`'e ekler.
- **Model dosyası repoda değil**, GitHub Release'te durur. Adresi ve sha256 özeti
  tek yerde: `config.MODEL_RELEASE`. Uygulama paketi oradan indirir, özeti doğrular ve
  `models/cache/` altında önbelleğe alır. Repo gizli olduğu için indirme GitHub API'si
  üzerinden `GITHUB_TOKEN` ile yapılır (fine-grained, yalnızca bu repo, Contents: Read-only).
  Token yalnızca Streamlit secrets'ta durur; repoya girmez.
- Hangi paketin yükleneceği: `ZEYTINGOZ_MODEL` > yerel `models/final_logreg.joblib` (sha256
  doğrulanır) > `model-v1` Release'i. `model-dev` Release'i duruyor ama varsayılan değil.

Modeli değiştirmek (yeni bir sürüm gerekirse; `model-v1` holdout'la eşleştiği için değiştirilmez):
```bash
gh release create model-v2 models/final_logreg.joblib --target <tam commit sha> --title "..."
python -c "from zeytingoz.inference import _sha256; print(_sha256('models/final_logreg.joblib'))"
# config.MODEL_RELEASE içinde tag, asset ve sha256'yı güncelleyip commit'leyin
```

Fine-grained token'ın Release dosyasını indirebildiğini yerelde denemek (token gizli
girilir; Windows PowerShell 5.1 ve PowerShell 7'de çalışır). Çıktı `healthy` olmalı:
```powershell
$sec = Read-Host -AsSecureString "Token"
$env:GITHUB_TOKEN = [System.Net.NetworkCredential]::new("", $sec).Password
Remove-Item -Recurse -Force models\cache -ErrorAction SilentlyContinue
python -c "from zeytingoz import config; from zeytingoz.inference import Predictor; print(Predictor.load(config.model_release_url()).predict('app/examples/healthy.jpg')['label'])"
Remove-Item Env:GITHUB_TOKEN
```

Release'teki modeli `gh` oturumuyla denemek (token ekrana yazılmaz):
```powershell
$env:GITHUB_TOKEN = gh auth token
python -c "from zeytingoz import config; from zeytingoz.inference import Predictor; print(Predictor.load(config.model_release_url()).predict('app/examples/healthy.jpg'))"
Remove-Item Env:GITHUB_TOKEN
```

## Testler ve görselleştirme

```bash
python -m pytest -q                      # birim testleri
python scripts/visualize_embeddings.py   # PCA ve t-SNE grafikleri -> results/figures/
python scripts/sample_grid.py            # her sınıftan 8 train görüntüsü -> results/figures/sample_grid.png
python scripts/dummy_baseline.py         # dummy baseline -> results/baseline/dummy_results.csv
python scripts/leakage_cv.py             # gruplu vs grupsuz CV -> results/leakage/, results/figures/leakage_cv.png
```

**Dummy baseline:** `most_frequent` ve `stratified` (seed 42–46), HPO ile aynı 5 gruplu katta
(`objective.evaluate` + `cv_folds`), yalnızca train. Her model bu skorları aşmalı. `stratified`
sabit seed'le her katta aynı rastgele diziyi ürettiği için kat std'si küçük görünür; asıl
belirsizlik seed'ler arasındadır (özet satırındaki std ikisini birlikte içerir).

**Sabit parametreli A8 deneyi.** Resmî A9 train’de lojistik regresyonla (`C=1.0`)
gruplu macro-F1 0,953621, grupsuz macro-F1 0,960393 oldu. Grupsuz CV’de doğrulama
görünümlerinin %12,89’u eğitimle grup paylaştı. Gruplu CV’de ortak grup sayısı sıfırdı.
Bölücüler kat bileşimlerini de değiştirdiği için +0,6772 yüzde puanlık farkın ne
kadarının grup kesişimine bağlı olduğu belirlenemedi. [A8 raporu](docs/duplicate_report.md) · [Bayes ayarlı önceki deney](results/leakage/cv_grouped_vs_ungrouped.csv)

Ön işleme adımlarının ayrıntısı ve arka plan kısayolu bulgusu: `docs/on_isleme.md`.

[EDA notebook’u](notebooks/01_eda.ipynb) · [Aykırı değer notebook’u](notebooks/02_outliers.ipynb) · [Resmî A9 bölmesi](docs/report_sections/03_resmi_a9_veri_bolmesi.md) · [Sabit parametreli A8 protokolü ve çalıştırma kaydı](docs/a8_cv_protocol.md)

[Bakım önerilerinin resmî kaynakları](docs/care_recommendations.md) · [Grad-CAM ve örtme duyarlılığı](docs/gradcam_plan.md) · [Model kartı](docs/model_card_draft.md) · [Hata analizi (keşifsel)](docs/report_sections/08_hata_analizi.md) · [Saha testi planı](docs/field_test_plan.md)

## Omurga

`efficientnet_b0` (timm, ImageNet, `ra` ağırlıkları). Ağırlıklar timm'in GitHub
release'inden indirilir, HuggingFace erişimi gerekmez. Görüntüler kırpılmadan
224x224'e ölçeklenir; telefon fotoğraflarının EXIF yönü düzeltilir. Aynı girdiyle
iki çalıştırma birebir aynı embedding'i üretir.
