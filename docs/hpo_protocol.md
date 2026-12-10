# ZeytinGöz HPO protokolü · G06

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

Arama dışında kalan parametreler aynı model fabrikasından gelir. Başlıca sabitler lojistikte `solver=lbfgs`, `max_iter=5000`, SVM'de RBF ve gruplu sigmoid, RF'de Gini ve bootstrap, k-NN'de `algorithm=auto` ve `leaf_size=30`, HGB ve MLP'de `max_iter=500`, MLP'de Adam ve ReLU'dur. Manifest, sürüme bağlı varsayılanları da kaydeder. HGB `pca_components` ve k-NN `n_neighbors` üst sınırları resmî dış eğitim katlarının örnek sayısıyla uyumludur.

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

## Protokol kimliği ve devam

`protocol_manifest.json`, sıralı anahtarlarla, UTF-8 ve boşluksuz kanonik JSON üzerinden SHA-256 üretir. Hash şunları kapsar.

- Aktif split, embedding index ve matris dosyalarının ham bayt hash'leri. Ayrıca fit'e giren sıralı `X`, `y` ve grup dizileri.
- Omurga, sınıf sırası ve sınıf–etiket eşlemesi.
- Ortak uzaylar, bütün Grid noktaları, sklearn Pipeline ve varsayılanları, sabit değerler, dış/iç CV, kalibrasyon, HGB/MLP durdurma ve iterasyon ayarları.
- Seed, metrik, bütçe, TPE başlangıcı ve native thread politikası.
- İlgili kaynak dosyalarının LF-normalize SHA-256 değerleri. Python, NumPy, pandas, SciPy, scikit-learn, joblib, threadpoolctl ve Optuna sürümleri.

Çıktı yolu, zaman damgası, Git commit kimliği, model/yöntem alt seçimi, `--max-trials` ve dış iş sayısı kimliğe dahil edilmez. Bağımlılık sürümleri ve veri baytları değişirse kimlik değişir. CSV için satır sonu dönüşümü veri hash'ini de değiştirir. Donanım ve BLAS derlemesi aynı sürümlerde bile kayan nokta sonuçlarını etkileyebilir. Karşılaştırmalı süreleri aynı donanımda ve aynı dış iş sayısıyla ölçün.

Aynı manifestin `runs` alanı, hash dışında kalan yürütme isteklerini kaydeder. Her istek yöntem, model, seed, dış iş sayısı, istenen ve etkin deneme tavanı, CSV adı ve UTC zamanını içerir. Denemenin tamamlandığı CSV veya Optuna kaydından doğrulanır.

Her CSV satırı ve Optuna çalışmasının `user_attrs` alanı aynı `protocol_hash` değerini taşır. Devam etmeden önce manifest, CSV şeması, kimlikler, geçerli skorlar ve yöntem/model/seed/trial eşleşmeleri kontrol edilir. Grid ve Random tam nokta sırasından eksik denemeleri seçer. Geçersiz skor satırı, parametreleri doğruysa yeniden değerlendirilir. Yinelenen veya uyuşmayan kimlikler, hatalı parametre sırası ve hash'siz eski çıktı hata verir. Eski denemeleri korumak için yeni çıktı dizini kullanın. Çıktı dizinini bir süreç yazar. CSV ve manifest aynı dizindeki geçici dosyadan atomik olarak güncellenir.

Bayes'te Optuna otoritedir. Denemenin tüm sonuç satırı SQLite'a kaydedilir, sonra deneme tamamlanır ve CSV güncellenir. Veri tabanı sonucu varsa eksik veya skoru bozuk CSV satırı kurtarılır. Tam skor kaydedilmiş bir `RUNNING` denemesi tamamlanır. Tam skoru bulunmayan `RUNNING` denemesi `FAIL` olarak korunur. CSV'nin Optuna'da eşleşmeyen kaydı veya Optuna'daki geçersiz tamamlanmış sonuç ilerlemeyi durdurur. Çalışma yaratılıp ilk hash yazılmadan süreç kesilirse boş hash'siz çalışma da reddedilir.

Bayes sampler RNG durumu SQLite'a yazılmaz. Devam ederken seed, arama seed'i ve önceki deneme sayısından türetilir. Böylece ilk RNG akışı baştan tekrar etmez. Geçmiş denemeler ve skorları korunur. Kesintisiz koşuyla birebir aynı sonraki öneriler garanti edilmez. Dizin taşınacaksa manifest, üç CSV ve SQLite dosyasını arama kapalıyken birlikte taşıyın.

## Çalıştırma

Uğur'un incelemesinden sonra A9 split ile aşağıdaki komutları tek tek çalıştırın. `ZEYTINGOZ_SPLITS_PATH` ayarlıysa kaldırın. Varsayılan `results/` eski bir protokol içeriyorsa üç komutta aynı yeni `--out-dir` değerini, `post_search.py` için de `--results-dir` seçeneğini kullanın.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python scripts/run_search.py --method grid --n-jobs 2
python scripts/run_search.py --method random --n-jobs 2
python scripts/run_search.py --method bayes --n-jobs 2
```

Kısa bir resmi-train smoke için örnek komut aşağıdadır. Çok yöntemli kontrolde her yöntemi seed 42 ile çalıştırın ve aynı izole dizini kullanın. Smoke skorları model seçimi, holdout veya rapor için kullanılmaz.

```bash
python scripts/run_search.py --method grid --models logreg --max-trials 1 --n-jobs 2 \
  --out-dir .cache/omer_g06/smoke
```

## G06 ölçümleri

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
