# 4. Model karşılaştırması (B4)

## 4.1 Train içi çapraz doğrulama

Altı modelin her biri için Grid, Random ve Bayes yöntemlerinin ayrı en iyi konfigürasyonları çıkarıldı. Aşağıdaki tablo, her model için üç yöntemdeki en yüksek tam hassasiyetli ortalama macro-F1 satırını kullanır. Eşitlik sırası Grid, Random, Bayes, ardından artan arama seed’i ve sıfır tabanlı deneme numarasıdır. Kat ortalamaları ve popülasyon standart sapmaları özgün HPO kayıtlarından alındı. Kazanan konfigürasyonların skorları arama sırasında da kullanıldığı için betimsel ve seçim sonrasıdır. [18 yönteme göre en iyi konfigürasyon](../../results/g10/hpo_method_best.csv) · [Tüm metrikler, kat SS’leri ve parametreler](../../results/model_comparison.csv)

| Model | Doğruluk | Makro kesinlik | Makro duyarlılık | Makro özgüllük | Macro-F1 ± SS | Ağırlıklı F1 | Makro ROC-AUC (OvR) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MLP | 0,9620 | 0,9604 | 0,9618 | 0,9808 | 0,960935 ± 0,008581 | 0,9620 | 0,9958 |
| Lojistik regresyon | 0,9602 | 0,9594 | 0,9592 | 0,9798 | 0,959022 ± 0,006443 | 0,9603 | 0,9955 |
| SVM (RBF) | 0,9598 | 0,9582 | 0,9599 | 0,9797 | 0,958876 ± 0,009974 | 0,9598 | 0,9919 |
| HistGradientBoosting | 0,9321 | 0,9322 | 0,9287 | 0,9650 | 0,929759 ± 0,021722 | 0,9320 | 0,9910 |
| Random forest | 0,9243 | 0,9259 | 0,9194 | 0,9606 | 0,921689 ± 0,010162 | 0,9242 | 0,9861 |
| k-NN | 0,9140 | 0,9147 | 0,9153 | 0,9564 | 0,913727 ± 0,011937 | 0,9144 | 0,9740 |
| Dummy, çoğunluk | 0,4410 | 0,1470 | 0,3333 | 0,6667 | 0,204021 ± 0,000150 | 0,2699 | 0,5000 |
| Dummy, tabakalı | 0,3303 | 0,3102 | 0,3103 | 0,6561 | 0,309811 ± 0,008060 | 0,3296 | 0,4832 |

Dummy kayıtları train boyutu 2.313, beş kat, CV seed’i 42 ve `dev_split=False` ile yayımlandı. Betik aynı resmî train yükleyicisini, grup bölücüsünü ve metrik fonksiyonunu kullanır. Baseline CSV’sinde bilimsel hash veya kat üye listesi yer almadığından protokol uygunluğu kod ve bu metadata üzerinden doğrulandı. Tabakalı Dummy’nin SS’si aynı beş kat üzerinde 42–46 model seed’lerinin havuzlanmış betimsel sapmasıdır. Bu satırın tarihsel süreleri beş koşunun toplamıdır. [Dummy betiği](../../scripts/dummy_baseline.py) · [Upstream Dummy sonuçları](../../results/baseline/dummy_results.csv)

Özgün HPO şeması doğruluk, makro kesinlik, duyarlılık ve özgüllük, macro-F1, ağırlıklı F1 ve makro ROC-AUC için kat ortalaması ve SS kaydeder. Ağırlıklı kesinlik, duyarlılık ve özgüllük alanları ile ayrıştırılmış çıkarım süresi özgün HPO kayıtlarında yer almaz. CV duvar süresi, fit, skor üretimi ve CV’nin diğer işlerini birlikte içerir. Bu yüzden çıkarım için ölçümlü sabit konfigürasyon koşusu kullanıldı. [HPO sonuç şeması](../../src/zeytingoz/objective.py) · [Ölçümlü ek CV](../../results/g10/fixed_cv_folds.csv)

## 4.2 Eğitim ve çıkarım maliyeti

B4 zamanlama koşusunda aynı altı sabit aday ve iki Dummy, A9 train’in 43 seed’li beş gruplu katında seri çalıştırıldı. Hazır embedding çıkarımında her katta dört ısınma çağrısı sonrasında aynı 16 doğrulama embedding’i tek örneklik `predict_proba` çağrılarıyla ölçüldü. Tablodaki değer, kat medyanlarının medyanıdır. Fit süresine pipeline dönüşümleri ve varsa kalibrasyon dahildir. Ham görüntüden olasılığa süreler, parametre ve kaynak denemesi eşleşen üç adayın mevcut upstream val kayıtlarından alınmıştır. O kayıt AMD CPU’da sekiz iş parçacığı, beş ısınma görüntüsü ve 50 ölçüm görüntüsüyle dosya açmayı, ön işlemeyi, EfficientNet-B0 ve sınıflandırıcıyı kapsar. Diğer modeller için bu kapsamda bir süre kaydı bulunmadı. [Sabit CV çalışma kaydı](../../results/g10/fixed_cv_run.json) · [Önceki val süre ölçümü](../../results/model_selection/val_comparison.md)

| Model | Tarihsel fit toplamı (sn) | G10 seri fit toplamı (sn) | Hazır embedding (ms/görüntü) | Upstream ham görüntü (ms/görüntü) |
| --- | ---: | ---: | ---: | ---: |
| MLP | 170,656 | 70,118 | 0,326 | 27,266 |
| Lojistik regresyon | 2,525 | 1,324 | 0,297 | 27,033 |
| SVM (RBF) | 13,111 | 13,690 | 1,900 | 28,316 |
| HistGradientBoosting | 40,035 | 31,202 | 13,510 | — |
| Random forest | 69,990 | 52,437 | 30,320 | — |
| k-NN | 0,179 | 0,101 | 5,214 | — |
| Dummy, çoğunluk | 0,117 | 0,083 | 0,322 | — |
| Dummy, tabakalı | 0,589 | 0,081 | 0,322 | — |

![HPO CV macro-F1 ve hazır embedding’den çıkarım maliyeti](../../results/figures/g10/model_comparison.png)

MLP, tarihsel maksimum macro-F1’de lojistik regresyonun **+0,1913 yüzde puan** önünde yer aldı. Aynı seri G10 ölçümünde toplam fit maliyeti yaklaşık **53 kat** iken ölçülen tek örnek çıkarım süreleri birbirine yakındı. SVM’in tarihsel maksimum skoru MLP’den **0,2059**, lojistik regresyondan **0,0146 yüzde puan** düşüktür. Bu ölçümler MLP’yi yüksek gözlenen skor, lojistik regresyonu düşük fit maliyeti ve SVM’i yakın macro-F1 ile gruplu olasılık kalibrasyonu gerekçeleriyle ortak aday değerlendirmesine taşır. Eşleşmiş CV bulguları ve seçim yanlılığı değerlendirmesi aday kararının parçasıdır. [Eşleşmiş CV testi](06_istatistiksel_karsilastirmalar.md)

## Yeniden üretim

Kayıtlı CSV’lerden G10 tablolarını ve grafikleri üretmek için repo kökünde çalıştırın. Komut arşivlenmiş ek CV skorlarını ve upstream zamanlama kaydını okur.

```bash
env -u ZEYTINGOZ_SPLITS_PATH PYTHONPATH="$PWD/src" MPLCONFIGDIR=/tmp/zeytingoz-g10-mpl \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python scripts/analyze_g10.py
```

Ek CV’yi yeniden çalıştırmak için boş bir çıkış konumu seçin. Komut sabit plandaki config ve bölmelerde 80 dış fit çalıştırır. İlk tekrarda adaylar ve Dummy’ler tek işte ölçülür. Sonraki dört tekrarda yalnızca B5’in iki adayı, en fazla iki dış işle çalışır. İlk tekrarın MLP ve lojistik regresyon katları B5 ile ortaktır. G10 çalıştırması **421,09 saniye** sürdü. Çıktılardaki sürelerin yeniden ölçümde değişmesi beklenir.

```bash
run_dir=$(mktemp -d /tmp/zeytingoz-g10.XXXXXX)
env -u ZEYTINGOZ_SPLITS_PATH PYTHONPATH="$PWD/src" \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python scripts/evaluate_g10_cv.py --out "$run_dir/cv"
```

CSV’ye her dış katın veri boyutları, üyelik özeti, yedi metrik, fit süresi ve zamanlama tekrarında çıkarım süresi yazılır. Çalıştırma JSON’u plan hash’i, donanım, paketler ve thread ayarlarını kaydeder. [Sabit CV planı](../../results/g10/cv_plan.json) · [Çalıştırma JSON’u](../../results/g10/fixed_cv_run.json) · [Kat bazında CSV](../../results/g10/fixed_cv_folds.csv)

İlk analiz komutuna `--cv-dir "$run_dir/cv"` eklenerek yeni ek CV kayıtlarından tablolar ve grafikler üretilebilir.
