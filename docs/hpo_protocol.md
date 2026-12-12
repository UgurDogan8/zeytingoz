# ZeytinGöz HPO protokolü · G06F

## Veri ve çapraz doğrulama

Arama, resmî A9 bölmesinin 2.313 train görüntüsünde yürür. HPO giriş noktası `forbid_splits("val", "test")` uygular. Dış CV `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` kullanır. Her denemede aynı katlar ve aynı model seed'i (42) kullanılır. Optimizasyon, beş dış doğrulama katının ortalama macro-F1 skorunu maksimize eder. RF ve k-NN her fit içinde tek iş ile çalışır. BLAS/OpenMP tek iş parçacığıyla sınırlandırılır ve `--n-jobs` dış katları paralelleştirir.

| Veri dosyası | SHA-256 |
|---|---|
| `splits.csv` | `bf89975d82fce100525cbfd99e7e783f8f36ffd777199a9538bfc551a5b4cec1` |
| Embedding index | `24fd66be3fb11c062764851c209db68da7fdec4bd0d5c2b3efcb4a65fd5ad6ee` |
| Embedding matrisi | `36e3657eaa5201a31232b32d0b4be6122e964bfdba7b394efb52d00c4eeab0b9` |

A9 sayımları 2.313 train, 496 val, 497 test, 3.306 görüntü ve 3.034 gruptur. 1744/1745 çifti train'de `group_id=1744` altında birleşir. Sınıf sırası `healthy`, `aculus_olearius`, `peacock_spot` ve etiket kimlikleri sırasıyla `0`, `1`, `2`'dir.

### SVM olasılık kalibrasyonu

Önceki akış dış train'de ölçekleyiciyi fit ediyor ve SVC kalibrasyonunu grup bilgisi olmadan yürütüyordu. Yeni akışta `CalibratedClassifierCV`, `StandardScaler → SVC` Pipeline'ını sarar. İç `StratifiedGroupKFold`, `n_splits=3`, `shuffle=True`, `random_state=42` ile yalnızca o fit çağrısının yerel `group_id` dizisinden üretilir. Her iç scaler, ilgili iç eğitim kısmını görür. Her sınıfın iki tarafta da temsili ve grup çakışmasının sıfır olması doğrulanır. Eksik grup bilgisi veya üretilemeyen güvenli katlar hata verir.

`ensemble=False`, iç katlardan elde edilen kat dışı karar skorlarıyla tek kalibratör öğrenir ve `StandardScaler → SVC` zincirini dış train'in tamamında yeniden fit eder. Dış doğrulama grupları yalnızca dış skorlamada kullanılır. Bir SVM denemesi 5 dış fit ve 15 ek iç fit içerir. SVM için `calibration=None` sigmoid (Platt), `"sigmoid"` veya `"isotonic"` açık yöntem, `"none"` kalibrasyonsuz karar skoru softmax'ıdır. `build_model` hazır kat listesi alıyorsa liste, fit girdisine ait protokol katlarıyla eşleşir. Fit çağrısında `clf__groups=groups` iletilir. `group_fit_params` diğer modellerin fit imzasını korur.

Threshold seçiminde model ve kalibratör train'de fit edilir. Uğur'un yöntem karşılaştırması ve kapsama–doğruluk eşiği ayrı val bölmesinde belirlenir. Holdout komutu seçilen model ve kalibrasyonu train+val üzerinde yeniden fit eder. SVM bu birleşimden üç yerel grup katı üretir. `post_search.py` test yükleme yasağını korur.

### HGB ve MLP iterasyonları

HGB ve MLP için `early_stopping=False` ve `max_iter=500` bütün arama yöntemlerinde sabittir. Önceki validation-tabanlı durdurma eğitim satırlarından bir alt küme ayırıyordu. Bu alt küme artık kullanılmadığı için HGB'nin özel `validation_fraction=0.1` ve `n_iter_no_change=20` ayarları kaldırıldı. HGB'nin `StandardScaler → PCA → HistGradientBoostingClassifier` Pipeline'ı dış katta fit edilir. MLP'nin scaler'ı da dış Pipeline'da kalır. MLP, Adam ile eğitim kaybı `tol` kadar iyileşmezse `n_iter_no_change=15` üzerinden yakınsama nedeniyle durabilir. Bu koşul eğitim kaybını izler. Validation-tabanlı early stopping ayrı bir alt kümenin skorunu izler.

## Arama uzayları ve bütçeler

Aynı model için Grid, Random ve Bayes aynı parametre boyutlarını kullanır. Tablo, önceki Random/Bayes uzayının da korunduğu ortak desteği ve önceki/yeni Grid seviyelerini gösterir. `L` log ölçeğini, `I` tamsayıyı, `K` kategorik seçeneği belirtir.

| Model | Parametre | Ortak destek | Önceki Grid | G06 Grid |
|---|---|---|---|---|
| Lojistik | `C` | [1e-5, 100] L | 1e-4, 1e-3, 1e-2, 0.1, 1, 10 | 1e-5, 2.5e-4, 0.0063, 0.16, 4, 100 |
| Lojistik | `class_weight` | None, balanced K | None, balanced | None, balanced |
| SVM | `C` | [0.1, 100] L | 0.3, 1, 3, 10, 30 | 0.1, 0.56, 3.16, 17.8, 100 |
| SVM | `gamma` | [3e-5, 0.01] L | 1e-4, 3e-4, 1e-3, 3e-3 | 3e-5, 0.000208, 0.00144, 0.01 |
| RF | `n_estimators` | [100, 600] I | 300 | 100, 350, 600 |
| RF | `max_features` | [0.01, 0.2] L | 0.02, 0.05, 0.1 | 0.01, 0.045, 0.2 |
| RF | `max_depth` | None, 10, 20, 40 K | None, 20 | None, 10, 20, 40 |
| RF | `min_samples_leaf` | [1, 10] I | 1, 3 | 1, 5, 10 |
| k-NN | `n_neighbors` | [1, 50] L/I | 3, 5, 7, 11, 15, 21 | 1, 2, 5, 10, 23, 50 |
| k-NN | `weights` | uniform, distance K | uniform, distance | uniform, distance |
| k-NN | `metric` | euclidean, cosine K | euclidean, cosine | euclidean, cosine |
| HGB | `learning_rate` | [0.01, 0.3] L | 0.05, 0.1, 0.2 | 0.01, 0.031, 0.097, 0.3 |
| HGB | `max_leaf_nodes` | [8, 64] L/I | 15, 31 | 8, 16, 32, 64 |
| HGB | `l2_regularization` | [0, 5] | 0, 1 | 0, 2.5, 5 |
| HGB | `min_samples_leaf` | [5, 50] L/I | sabit 20 | 5, 11, 23, 50 |
| HGB | `pca_components` | 32, 64, 128, 256 K | 64, 128 | 32, 64, 128, 256 |
| MLP | `hidden_layer_sizes` | 128, 256, 512, 256-128, 512-256 K | 256, 512, 256-128 | 128, 256, 512, 256-128, 512-256 |
| MLP | `alpha` | [1e-6, 0.1] L | 1e-4, 1e-3, 1e-2 | 1e-6, 4.6e-5, 0.00215, 0.1 |
| MLP | `learning_rate_init` | [1e-4, 0.01] L | 1e-3, 3e-3 | 1e-4, 0.00046, 0.00215, 0.01 |
| MLP | `batch_size` | 32, 64, 128 K | 64 | 32, 64, 128 |

Grid, lojistik, SVM ve k-NN'de seviyelerin Kartezyen çarpımını kullanır. RF, HGB ve MLP seviyelerinin tam çarpımı sırasıyla 108, 768 ve 240 deneme tutardı. Grid bu üç modelde sabit tasarım seed'i 42 ile dengeli bir kısmi faktöriyel tasarım kullanır. Her düzey, kendi parametresi içindeki diğer düzeylerle eşit sayıda veya en fazla bir kez daha fazla temsil edilir. Tam çarpımın bazı etkileşim kombinasyonları taramanın dışında kalır. Manifest gerçek Grid noktalarının tamamını sırasıyla kaydeder.

Random ve TPE başlangıcı, kategorileri eşit olasılıkla, doğrusal tamsayıları düzgün ve log-tamsayıları `exp(U(log(low−0.5), log(high+0.5)))` sonucunu en yakın tamsayıya yuvarlayarak seçer. Önceki Random, `floor(exp(U(log(low), log(high+1))))` kullandığından özellikle düşük `n_neighbors` değerlerini daha az ağırlıklandırıyordu. Aynı prior, farklı RNG'lerle aynı seed altında aynı örnek dizisini vermez. TPE, model bütçesinin üçte biri kadar başlangıç denemesi kullanır (en az 3, en fazla 10) ve sonra adapte olur. `--max-trials` başlangıç sayısını değiştirmez.

Arama dışında kalan parametreler aynı model fabrikasından gelir. Başlıca sabitler lojistikte `solver=lbfgs`, `max_iter=5000`, SVM'de RBF ve gruplu sigmoid, RF'de Gini ve bootstrap, k-NN'de `algorithm=auto` ve `leaf_size=30`, HGB ve MLP'de `max_iter=500`, MLP'de Adam ve ReLU'dur. Manifest, model fabrikasının açık bilimsel varsayılanlarını kaydeder. HGB `pca_components` ve k-NN `n_neighbors` üst sınırları resmî dış eğitim katlarının örnek sayısıyla uyumludur.

| Model | Eski → G06 Grid | G06 Random | G06 Bayes | Dış CV fit | SVM ek iç fit |
|---|---:|---:|---:|---:|---:|
| Lojistik | 12 → 12 | 60 | 60 | 660 | 0 |
| SVM | 20 → 20 | 100 | 100 | 1.100 | 3.300 |
| RF | 12 → 12 | 60 | 60 | 660 | 0 |
| k-NN | 24 → 24 | 120 | 120 | 1.320 | 0 |
| HGB | 24 → 24 | 120 | 120 | 1.320 | 0 |
| MLP | 18 → 18 | 90 | 90 | 990 | 0 |
| **Toplam** | **110 → 110** | **550** | **550** | **6.050** | **3.300** |

Grid tek deterministik taramadır. Random ve Bayes'in her biri, her modelin Grid bütçesini 42–46 seed'lerinin her birinde uygular. Grid / Random / Bayes dış fit sayıları 550 / 2.750 / 2.750, ek SVM iç fit sayıları 300 / 1.500 / 1.500'dür. Önceki SVM de üç ek iç fit yapıyordu. G06, iç katları ve scaler fit'ini grup uyumlu hale getirir. Grid, Random ve Bayes toplam 1.210 deneme ve 9.350 sınıflandırıcı fit'i içerir.

## Bilimsel kimlik ve ortam

Her yöntem dizinindeki `protocol_manifest.json`, `protocol` alanını sıralı anahtarlarla, UTF-8 ve boşluksuz JSON olarak serileştirir. Bu içeriğin SHA-256 değeri `scientific_protocol_hash` alanındadır. Üç yöntem aynı train girdisiyle aynı değeri üretir.

- Aktif split ve embedding index CSV'leri sıralı hücreler üzerinden hash'lenir. LF/CRLF, UTF-8 BOM ve CSV alıntılama farkları aynı hücreleri üretiyorsa hash değişmez. Embedding matrisinin dosya SHA-256 değeri ve sıralı fit girdisinin `X`, etiket ve grup hash'leri de dahildir. Fit girdisi train ile sınırlıdır.
- Sınıf sıralaması, etiket eşlemeleri, altı modelin varsayılanları ve ortak arama uzayları, sıralı Grid noktaları, kısmi Grid tasarımı, eğitim ve kalibrasyon ayarları, CV ve seed politikası dahildir.
- Optimizasyon metriği ve yönü, üç deneme bütçesi, Random ve Optuna TPE ayarları ve bilimsel şema sürümü dahildir. Bilimsel davranış değiştiğinde protokol tanımını ve şema sürümünü güncelleyin.

Yöntem seçimi, checkout dizini, yürütme zamanı, Git commit'i, kaynak kod SHA değerleri, Python ve bağımlılık sürümleri, işletim sistemi, donanım, `--n-jobs`, thread sınırları ve smoke deneme tavanı bilimsel kimlik dışında kalır. Onaylı A9 ham SHA-256 ve kullanılan split ile index'in gözlenen ham SHA-256 değerleri koşunun `data_provenance` alanındadır.

Dizindeki `environment.json` hash'e göre indekslenmiş yürütme ortamlarını tutar. Her kayıt Python ve paket sürümlerini, işletim sistemini, SQLite sürümünü, modelleme kaynaklarının LF-normalize SHA-256 değerlerini, Git commit'ini ve çalışma ağacının durumunu, CPU/RAM bilgisini, `n_jobs` ve native thread ayarlarını içerir. Manifestteki koşular ve CSV'deki tamamlanmış denemeler ilgili `environment_hash` değerine başvurur. Analiz ortam farklarını alan değerleriyle bildirir ve bilimsel kimlikler aynıysa birleştirmeye izin verir. Devam sırasında ortam değişirse uyarı yeni koşu kaydında izlenebilir ve eski satırların ortam kimliği korunur. Donanım ve native kütüphane farkları süreleri ve kayan nokta sonuçlarını etkileyebilir. Süre karşılaştırmalarında donanımı ve dış iş sayısını kaydedin.

## Kurulum

HPO, sonuç analizi ve `post_search` için `requirements-lock.txt` kullanın. Doğrulanan ortam CPython 3.12.3'tür. Ekip aynı Python sürümünü ve lock dosyasını kullanır. Windows kurulumu bu çalışma kapsamında denenmedi. Windows'ta `colorlog` platforma özel `colorama` bağımlılığını kurar. Görüntü çıkarımı, uygulama ve tam test paketi için ek proje bağımlılıkları `requirements.txt` içindedir. Gerekirse `python -m pip install -r requirements.txt -c requirements-lock.txt` ile bunları ortak sürümleri koruyarak kurun.

### Ubuntu veya WSL

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python -m pip check
python --version
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
```

### Windows PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe --version
$env:OMP_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
```

## Çıktılar, devam ve sonuç birleştirme

| Yöntem | Dizin | Sonuç |
|---|---|---|
| Grid | `results/hpo/grid/` | `grid_results.csv` |
| Random | `results/hpo/random/` | `random_results.csv` |
| Bayes | `results/hpo/bayes/` | `bayes_results.csv`, `optuna.db` |

Her dizinde kendi manifesti, ortam kayıtları ve tek-yazarlı `.hpo.lock` dosyası vardır. CSV ve JSON kayıtları aynı dizindeki geçici dosyalardan atomik olarak güncellenir. `--out-dir` kullanılan yöntemin doğrudan çıktı dizinidir. Geçici bölmenin varsayılanı `results/smoke/<yöntem>/` altındadır. Git sonuç CSV'lerini, manifestleri, ortam kayıtlarını ve Bayes veritabanını kabul eder. Kilitler, geçici yazma dosyaları ve SQLite yan dosyaları Git dışında kalır.

Devam etmek için aynı yöntem, split ve çıktı diziniyle komutu yineleyin. Bilimsel hash uyuşmazlığı, hash'siz eski kayıt ve yinelenen deneme kimliği hata verir. Grid ve Random, beklenen noktaları denetler ve eksik ya da geçersiz skorlu noktaları değerlendirir. Eski sonuçları kendi dizinlerinde saklayın.

Bayes'te SQLite tamamlanmış denemelerin kaynağıdır. Tam sonuç önce SQLite'a yazılır, deneme tamamlanır ve CSV güncellenir. Görülen skoru eksik `RUNNING` kaydı `FAIL` olarak korunur. Tam skoru yazılmış `RUNNING` kaydı tamamlanabilir. İlk oturumda önerilen denemeler `resumed=False` taşır. Aynı model/seed için sampler, önceki trial sayısı ve arama seed'iyle yeniden başlatıldığında yeni öneriler `resumed=True` taşır. SQLite'tan kurtarılan satır özgün bayrağını ve ortam kimliğini korur. Sonuç özeti `n_resumed` sayısını yöntem ve model bazında verir. Sampler RNG durumu saklanmadığından adaptif öneri dizisinin kesintisiz koşuyla birebir eşleşmesi garanti edilmez.

İki makinede iş paylaşırken bir yöntemin tamamını tek makineye atayın. Koşular kapandıktan sonra her makineden üretilen yöntem dizinini bütün halinde ortak bir kökün altına kopyalayın. Bayes dizini SQLite dosyasını da içerir. İki makineden aynı yöntem dizini gelirse klasörleri üst üste kopyalamayın. Analiz kökü `grid/`, `random/` ve `bayes/` alt dizinlerini içerir. Başka bir kök için `post_search.py --results-dir <kök>` veya `load_search_results(<kök>)` kullanın.

`analysis.py` ve uygulama doğrulanmış tamamlanmış satırları kullanır, eksik yöntemleri veya bütçeleri bildirir. `post_search.py` aynı okuyucuyla her yöntem/model/seed bütçesini ve aktif train protokolünü doğrular. Bayes'te CSV satırı SQLite'taki `COMPLETE` kaydıyla eşleşir. `post_search.py`, eksikler giderilince Optuna grafikleri, öğrenme eğrileri ve val üzerinden threshold seçimini çalıştırır. Test bölmesine erişim yasağı sürer.

## Çalıştırma ve ortak commit

A9 ve nihai HPO kodu main'e merge edildikten sonra ekip aynı temiz main commit'ini checkout eder. `hpo-v1` etiketi o ortak commit üzerinde ekip kararıyla oluşturulur. İki makinede kısa train-only denemeleriyle bilimsel hash'i karşılaştırın ve ardından gerçek yöntemleri paylaşılan commit üzerinden başlatın. `ZEYTINGOZ_SPLITS_PATH` geçici override'ını kaldırın.

```bash
python scripts/run_search.py --method grid --n-jobs 2
python scripts/run_search.py --method random --n-jobs 2
python scripts/run_search.py --method bayes --n-jobs 2
```

Resmî train'de kısa bir deneme için her yönteme ayrı bir çıktı dizini verin. Bayes devamını doğrulamak için aynı Bayes dizininde `--max-trials 2` ile yineleyin. Aşağıdaki komut örneğinde yalnızca seed 42 ve lojistik regresyon çalışır.

```bash
for method in grid random bayes; do
  python scripts/run_search.py --method "$method" --models logreg --seeds 42 --max-trials 1 \
    --out-dir ".cache/omer_g06f/smoke/$method"
done
```

## G06 ölçümleri (önceki manifest şeması)

Smoke protokolü `da8c12b1435c507053c30408f02ac4c75eedce17d2a9c73a629e41aa33b4dbc8`. Her yöntem ve modelden seed 42 ile birer deneme, toplam 18 deneme. Dizin `.cache/omer_g06/smoke/`. Optuna çalışma kimliği ve CSV eşleşmeleri doğrulandı. Ek bir lojistik denemesinde süreç SQLite tamamlandıktan ve CSV yazılmadan önce SIGKILL ile durduruldu. Devam işlemi ilk denemeyi SQLite’tan kurtardı ve ikinci denemeyi ekledi.

Donanım Intel Core i7-9750H, 6 fiziksel çekirdek / 12 iş parçacığı, Linux WSL2 6.6.87.2, 7,7 GiB RAM ve 2,0 GiB swap. Smoke başlangıcında 7,0 GiB kullanılabilir RAM ve 0 MiB swap vardı. Smoke boyunca gözlenen en yüksek süreç ağacı RSS toplamı 875 MiB, en düşük kullanılabilir sistem belleği 6.30 GiB, en yüksek sistem swap kullanımı 0 MiB oldu. RSS toplamı, paylaşılan sayfaları birden fazla kez sayabilir.

Ölçüm ortamı python 3.12.3, numpy 2.5.5, scipy 1.18.1, pandas 3.1.2, scikit-learn 1.9.1, optuna 5.1.0, joblib 1.6.0, threadpoolctl 3.8.0. Native kütüphaneler OpenBLAS 0.3.34.237.2 ve 0.3.31.dev ile sklearn OpenMP. Her biri ölçümde tek iş parçacığı kullandı.

| Model | Deneme, sn | Grid tahmini, dk | Random/Bayes ayrı ayrı, dk |
|---|---:|---:|---:|
| logreg | 0.51–2.12 | 0.10–0.42 | 0.51–2.12 |
| svm | 9.78–25.96 | 3.26–8.65 | 16.30–43.26 |
| rf | 14.72–161.96 | 2.94–32.39 | 14.72–161.96 |
| knn | 0.41–0.44 | 0.16–0.18 | 0.81–0.88 |
| hgb | 12.51–95.50 | 5.00–38.20 | 25.01–191.00 |
| mlp | 4.11–37.22 | 1.23–11.17 | 6.17–55.83 |
| **Toplam** | | **12.7–91.0** | **63.5–455.1** |

Deneme aralığı üç smoke noktasının en küçük ve en büyük CV duvar saati süresidir. Tahminler modelin tam bütçesiyle bu değerlerin çarpımından gelir. CSV/SQLite kayıt maliyeti bu toplamlara eklenmedi. Bayes adaptif noktaları, Random/Grid’deki geniş ve pahalı köşe kombinasyonları ve uzun yükteki CPU frekansı gözlenen aralığın dışına çıkabilir. Smoke yöntem duvar süreleri grid 164.4 s, random 46.1 s, bayes 327.0 s.

Aynı RF noktasında ayrı ayrı, taze süreçlerde ölçüldü (`n_estimators=100`, `max_depth=20`, `max_features=0.045`, `min_samples_leaf=5`).

| `n_jobs` | CV duvar süresi, sn | Süreç ağacı tepe RSS, MiB | Min. kullanılabilir RAM, GiB | Maks. swap, MiB |
|---:|---:|---:|---:|---:|
| 2 | 13.50 | 730 | 6.14 | 0 |
| 3 | 10.56 | 935 | 6.04 | 0 |
| 5 | 7.97 | 1364 | 5.78 | 0 |

Başlangıç için `n_jobs=2` altı modelin tamamında doğrulandı. `n_jobs=3` ve `n_jobs=5` aynı RF noktasında ölçüldü. Bu iki seçeneğin HGB/MLP tepe belleği ve uzun süreli CPU yükü ölçülmedi. Gerçek yöntemleri tek tek ve aynı paralellikte çalıştırın.

`n_jobs=3` RF profilinde 2 işe göre yaklaşık %22 daha kısa sürdü ve 935 MiB RSS ile bu makinede ara bir seçenek. `n_jobs=5` aynı noktada yaklaşık %41 daha kısa sürdü ve 1.364 MiB RSS kullandı. Beş işe geçme kararı için daha pahalı HGB/MLP noktalarında bellek ve CPU davranışının ayrıca ölçülmesi gerekir.

## Doğrulama

Tam pytest paketi worktree kaynak koduyla ve ana repodaki ham görüntülerle çalıştırıldı. 202 test geçti, başarısız veya atlanan test yok. Pytest süresi 87,48 saniye. Tek uyarı, sentetik bir MLP fit'inin 500 iterasyon tavanına ulaşmasıydı. Holdout script testleri A9 test gruplarını dışarıda bırakan geliştirme bölmesinde çalıştı. A9 veri dosyaları taban commit'le bayt düzeyinde eşleşti. Ham manifestteki 3.400 dosyanın MD5'i eşleşti.
