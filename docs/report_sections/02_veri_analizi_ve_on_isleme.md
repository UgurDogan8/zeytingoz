# 2. Veri Analizi ve Ön İşleme

## Veri tipleri ve kayıt yapısı (A2)

| Alan veya artefakt | Veri tipi | Açıklama |
| --- | --- | --- |
| Görüntü | JPEG, RGB, kanal başına 8 bit | EXIF yön düzeltmesi sonrasında 3.306 tekil görüntünün tamamı 800 × 600 pikseldir. Model ön işlemesi görüntünün tamamını bikübik olarak 224 × 224’e ölçekler ve ImageNet normalizasyonu uygular. |
| `path` | Metin | Ham veri köküne göre dosya yolu. |
| `md5` | 32 karakterlik onaltılık metin | Dosya baytlarının özeti, tekilleştirme ve tablolar arası eşleme anahtarı. |
| `label`, `label_id` | Üç düzeyli kategorik etiket ve tamsayı kodu | `0 = healthy`, `1 = aculus_olearius`, `2 = peacock_spot`. Kodlar kategorileri temsil eder. |
| `orig_split`, `n_copies`, `is_primary` | Kategorik metin, tamsayı, mantıksal | Manifestte sırasıyla kaynak ayrımı, MD5 grubunun dosya adedi ve seçilen temsilci. |
| Embedding matrisi | 3.306 × 1.280, `float32` | Her satır index ile aynı sırada bir tekil görüntüyü, her sütun sürekli bir model özelliğini temsil eder. |
| `group_id` | Tamsayı, kategorik grup anahtarı | Olası yakın kopyaları aynı bölmede ve CV katında tutar. Yalnızca bölümleme sırasında kullanılır. |
| `split` | Üç düzeyli kategorik etiket | Resmî A9 üyeliği `train`, `val` veya `test`. |

[Manifest](../../data/processed/manifest.csv) · [Embedding index’i](../../data/processed/embeddings_efficientnet_b0_index.csv) · [EDA notebook’u](../../notebooks/01_eda.ipynb) · [Ortak görüntü ön işlemesi](../../src/zeytingoz/features.py)

## Eksik ve bozuk veri (A3)

Beş arşivden çıkarılan 3.400 dosya Pillow ile doğrulanmış ve pikselleri çözümlenmiştir. Sıfır baytlı, okunamayan, çözümlenirken uyarı veren veya etiketi belirlenemeyen dosya sayısı sıfırdır. Tüm dosyalar JPEG ve RGB biçimindedir. Manifestin 3.400 yolu ham dosyalarla eşleşmiştir. Manifestteki birincil kayıtlar ile embedding index’indeki 3.306 kayıt yol, MD5, etiket ve etiket kodu bakımından uyumludur. Embedding matrisinin tüm elemanları sonludur. Bu denetimler sonucunda eksik değer doldurma gerekmemiştir. [Ham veri ve embedding denetimi](../../results/data_review/raw_data_audit.json)

## Sınıf dağılımı (A4)

| Sınıf | Ham dosya | Tekil görüntü | Tekil pay |
| --- | ---: | ---: | ---: |
| Sağlıklı | 1.050 | 972 | %29,40 |
| *Aculus olearius* | 890 | 876 | %26,50 |
| Halkalı leke | 1.460 | 1.458 | %44,10 |
| **Toplam** | **3.400** | **3.306** | **%100** |

En büyük sınıfın en küçük sınıfa oranı 1.458 / 876 ≈ 1,66’dır. Bu dengesizlik, grup bütünlüğü gözetilerek sınıf oranlarının bölmelerde korunması ve her sınıfa eşit ağırlık veren macro-F1’in ana ölçüt olarak kullanılmasıyla ele alınmıştır. Sınıf ağırlığını destekleyen adayların arama uzayında `class_weight="balanced"` seçeneği bulunur. Sentetik örnekleme uygulanmamıştır. [Sınıf sayımları](../../results/data_review/class_distribution.csv) · [Arama uzayları](../../src/zeytingoz/search_spaces.py)

![Tekil görüntülerin sınıflara göre sayı ve yüzde dağılımı](../../results/figures/data_review/class_distribution.png)

## Örnek görüntüler (A5)

Mevcut ızgara resmî A9 train bölmesinden sınıf başına sekiz farklı grubu gösterir. [Örnek ızgarası](../../results/figures/sample_grid.png) · [Örnek kimlikleri](../../results/figures/sample_grid.csv)

## Görüntü düzeyinde aykırı değerler (A6)

EXIF yönü düzeltildikten sonra genişlik ve yükseklik kaydedilmiştir. Parlaklık gri ton değerlerinin ortalaması, kontrast standart sapması, keskinlik ise Pillow `FIND_EDGES` çıktısının varyansı ile ölçülmüştür. Keskinlik skoru kenar tepkisini ölçer. Örneğin dokulu bir zemin skoru yükseltebilir. Aykırı değer sınırları her ölçüt için veri genelindeki birinci ve üçüncü çeyreklerden `Q1 − 1,5 × IQR` ve `Q3 + 1,5 × IQR` olarak belirlenmiştir. [Ölçümler ve aykırı değer bayrakları](../../results/data_review/image_statistics.csv)

| Ölçüt | Alt sınır | Üst sınır | Alt uç sayısı | Üst uç sayısı |
| --- | ---: | ---: | ---: | ---: |
| Genişlik | 800 | 800 | 0 | 0 |
| Yükseklik | 600 | 600 | 0 | 0 |
| Piksel sayısı | 480.000 | 480.000 | 0 | 0 |
| Parlaklık | 153,70 | 207,67 | 251 | 28 |
| Kontrast | 7,13 | 66,83 | 0 | 10 |
| Keskinlik | −31,78 | 732,81 | 0 | 308 |

En az bir ölçütte **579 tekil görüntü** işaretlenmiştir. En karanlık, en parlak ve en düşük keskinlik skorlu beşer görüntünün bulunduğu galeride 15 konum, 13 tekil görüntüye karşılık gelir. Görsel inceleme sonucunda 13 görüntünün de korunması önerilmiştir. [Uç görüntü galerisi](../../results/figures/data_review/extreme_images_contact_sheet.png) · [Görsel inceleme kararları](../../results/data_review/outlier_review_decisions.csv)

![Parlaklık, kontrast ve keskinliğin sınıflara göre kutu grafikleri](../../results/figures/data_review/image_statistics_by_class.png)

## Embedding uzayında aykırı değerler (A7)

Veri kalitesi denetiminde 1.280 embedding bileşeni `StandardScaler` ile standartlaştırılmıştır. Isolation Forest, rastgele ağaçlarda görece kısa yollarla ayrılan örnekleri, Local Outlier Factor (LOF) ise komşularına göre yerel yoğunluğu düşük örnekleri işaretler. Her iki yöntemin `contamination` değeri 0,01, Isolation Forest seed’i 42, LOF komşu sayısı 20’dir. Bu ölçekleme keşifsel denetim kapsamındadır. Model CV’sinde ölçekleyici her katın eğitim verisine ayrı ayrı uyarlanır. [A7 ayarları ve sayımları](../../results/data_review/raw_data_audit.json) · [Aykırı değer notebook’u](../../notebooks/02_outliers.ipynb)

Isolation Forest ve LOF 34’er görüntüyü işaretlemiştir. Birleşimde 56, kesişimde 12 görüntü bulunur. Ortak 12 örneğin 7’si halkalı leke, 3’ü *Aculus olearius* ve 2’si sağlıklı etiketlidir. Birleşim ve kesişim yöntemlerin tarama kapsamını gösterir. Görsel olarak incelenen 12 ortak örneğin tamamı için tutma kararı verilmiştir. İnceleme kayıtlarında A6 uçları, A7 kesişimi, karışık etiketli çiftler ve arka plan örnekleri birlikte 40 tekil görüntüyü kapsar. Ekip, işaretlenen görüntüler dâhil 3.306 örneğin tamamının korunmasını onaylamıştır. [Yöntem skorları](../../results/data_review/embedding_outliers.csv) · [Görsel karar tablosu](../../results/data_review/outlier_review_decisions.csv) · [Onaylı veri politikası](../data_review.md)

![Isolation Forest ve LOF tarafından ortak işaretlenen 12 görüntü](../../results/figures/data_review/embedding_outliers_contact_sheet.png)

Keşifsel t-SNE ve DBSCAN incelemesinde ahşap masa ile ilişkilendirilen kümedeki 206 görüntünün 187’si sağlıklı (%90,8), koyu kenarlı gri zeminin görüldüğü kümedeki 196 görüntünün 134’ü halkalı leke (%68,4) etiketlidir. Zemin ile etiket arasındaki bu ilişki, arka planın tahminde kısayol olarak kullanılabileceğine işaret eder. Zemin tanımları iki kümeden seçilen toplam 12 görüntünün görsel incelemesine dayanır. Özgün kümelerin üye listeleri bulunmadığı için yeniden üretim sayım ve sınıf dağılımı düzeyinde değerlendirilmeli, modelin zemine duyarlılığı sonradan açıklanabilirlik ve hata analiziyle sınanmalıdır. [Küme denetimi](../../results/data_review/background_audit.json) · [Arka plan galerisi](../../results/figures/data_review/background_contact_sheet.png) · [Yeniden üretim ayrıntıları](../data_review.md#arka-plan-kısayolu-riski-ve-dbscan-sınırları)

## Kopyalar ve veri sızıntısı (A8)

Dosya baytlarından hesaplanan MD5 özetine göre 84 grup birden fazla dosya içermektedir. Grup başına bir temsilci seçildiğinde 94 fazladan dosya elenmiş ve 3.400 kayıttan 3.306 tekil görüntü elde edilmiştir. Kaynağın özgün eğitim ve test klasörleri **24 ortak MD5** içerir. Aşağıdaki dört çakışma, kaynak ayrımını doğrudan kullanmanın doğurabileceği sızıntı riskini örnekler. [Tam MD5 ve dosya yolları](../../results/data_review/exact_duplicate_examples.csv)

![Kaynak train ve test klasörlerinde eşleşen dört MD5 çifti](../../results/figures/data_review/exact_duplicates.png)

Yakın kopya grupları, ölçeklenmemiş EfficientNet-B0 embedding’lerinin kosinüs benzerliğinden oluşturulmuştur. Benzerliği **0,95’i aşan** çiftler bir grafikte bağlanmış ve bağlı bileşenler grup kabul edilmiştir. Dolaylı bağlar nedeniyle bir bileşendeki bütün çiftlerin eşiği aşması gerekmez. Eşik 0,92’ye indirildiğinde en büyük bileşenin dört görüntüden 87’ye büyümesi, benzerlik zincirlerinin genişlediğini gösterir. Bu nedenle otomatik gruplamada 0,95 kullanılmıştır. [Gruplama özeti](../../results/data_review/duplicate_group_summary.csv) · [Örnek çiftler ve kosinüs değerleri](../../results/data_review/near_duplicate_examples.csv)

| Gruplama | Toplam grup | Çok görüntülü grup | Çok görüntülü gruplardaki görüntü | En büyük grup |
| --- | ---: | ---: | ---: | ---: |
| Otomatik, kosinüs > 0,95 | 3.035 | 240 | 511 | 4 |
| Eşik karşılaştırması, kosinüs > 0,92 | 2.749 | 366 | 923 | 87 |
| Resmî A9 index’i, kosinüs > 0,95 ve bir manuel birleştirme | 3.034 | 241 | 513 | 4 |

![Otomatik gruplamada eşiği aşan üç yakın kopya çifti](../../results/figures/data_review/near_duplicates.png)

Önceki adayda biri train, diğeri val bölmesinde yer alan 1744 ve 1745 gruplarındaki iki halkalı leke görüntüsünün kosinüs benzerliği 0,924421’dir. Karşılıklı en yakın komşuluk, sap ve leke yerleşimleri ile hizalanmış yaprak penceresindeki 0,993 parlaklık korelasyonu, bunların aynı yaprağa ait olabileceğini destekler. Resmî index, bu iki kaydı ekip onayıyla aynı grupta tutar. Sağlıklı ve halkalı leke etiketlerinin birlikte bulunduğu 1402 ve 1405 grupları, uzman doğrulaması bekleyen olası etiket gürültüsü olarak kaydedilmiş ve arşiv etiketleri korunmuştur. [1744/1745 karşılaştırması](../../results/figures/data_review/near_duplicate_1744_1745.png) · [MD5 birleştirme kaydı](../../data/manual_group_merges.csv) · [Karışık etiketli çiftler](../../results/data_review/mixed_label_groups.csv)

### Sabit parametreli çapraz doğrulama sonuçları

G09I, resmî A9 train bölmesindeki 2.313 görüntünün dondurulmuş EfficientNet-B0 embedding’lerini (görüntü başına 1.280 bileşen, toplam 2.125 grup) kullandı. Her iki kolda lojistik regresyon `C=1.0`, `class_weight=None`, `solver="lbfgs"`, `l1_ratio=0.0`, `max_iter=5000`, `tol=1e-4` ve model seed’i 42 ile sabitlendi. `StandardScaler` her katta yalnızca o katın fit bölümüne uyarlandı. `StratifiedGroupKFold` resmî `group_id` değerlerini kullanırken `StratifiedKFold` sınıf oranlarına göre grupları gözetmeden böldü. Her iki bölücüde karıştırma açık, kat sayısı 5 ve CV seed’leri 42–46 idi. Fit ve değerlendirme kapsamı A9 train ile sınırlıydı. [A8 protokolü](../a8_cv_protocol.md) · [Ham kat sonuçları](../../results/leakage/a8/folds.csv) · [G09I deney kaydı](../../results/leakage/a8/summary.json)

| CV seed’i | Gruplu macro-F1 | Grupsuz macro-F1 | Fark, yüzde puan | Grupsuz ortak grup sayımı | Grupsuz etkilenen doğrulama görüntüsü |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | 0,954760 | 0,957584 | +0,2824 | 304 | 310 |
| 43 | 0,953613 | 0,956996 | +0,3383 | 275 | 282 |
| 44 | 0,953877 | 0,960051 | +0,6174 | 287 | 295 |
| 45 | 0,950291 | 0,963051 | +1,2760 | 284 | 295 |
| 46 | 0,955563 | 0,964282 | +0,8718 | 300 | 309 |
| **Ortalama skor / toplam sayım** | **0,953621** | **0,960393** | **+0,6772** | **1.450** | **1.491** |

Her seed’de 2.313 doğrulama görüntüsü, her kolda 11.565 doğrulama görünümü oluştu. Gruplu CV’nin 25 katında ortak grup ve etkilenen görüntü sayıları sıfırdı. Grupsuz CV’nin 25 katının tamamında ortak grup vardı. Kat başına 49–70 grup ve 49–71 doğrulama görüntüsü etkilendi. Kat düzeyindeki toplamlar, grup veya görüntü tekrarladığında her görünümü sayar. Grupsuz kolda etkilenen 1.491 görünüm (%12,89), beş seed boyunca 169 farklı gruba ait 357 farklı görüntüye karşılık gelir. [Kat bazında metrikler ve çakışmalar](../../results/leakage/a8/fold_metrics.csv) · [Seed özeti](../../results/leakage/a8/seed_summary.csv)

| Metrik | Gruplu ortalama ± SS | Grupsuz ortalama ± SS |
| --- | ---: | ---: |
| Macro-F1 | 0,953621 ± 0,002014 | 0,960393 ± 0,003230 |
| Doğruluk | 0,954948 ± 0,001794 | 0,961264 ± 0,003067 |
| Makro kesinlik | 0,953488 ± 0,002240 | 0,960651 ± 0,003133 |
| Makro duyarlılık | 0,954368 ± 0,001916 | 0,960626 ± 0,003313 |
| Makro özgüllük | 0,977263 ± 0,000833 | 0,980184 ± 0,001597 |
| Ağırlıklı F1 | 0,955016 ± 0,001777 | 0,961262 ± 0,003096 |
| Makro ROC-AUC (OvR) | 0,994475 ± 0,000646 | 0,995846 ± 0,000359 |

SS, beş seed ortalamasının örneklem standart sapmasıdır. Yirmi beş kat skorunun betimsel macro-F1 standart sapması gruplu kolda 0,012008, grupsuz kolda 0,008401’dir. Katlar ortak fit örnekleri içerir. Ana betik 13,69 saniyede tamamlandı. Ek metrik ve süre ölçümü 15,23 saniye sürdü ve aynı ham kat sonuçlarını verdi. Ölçümlü tekrarda toplam fit süreleri gruplu ve grupsuz kollar için sırasıyla 4,047 ve 4,015 saniye, toplam `predict` süreleri 0,039 ve 0,038 saniyeydi. [Metrik ve süre özeti](../../results/leakage/a8/summary.json)

Grupsuz eksi gruplu ortalama macro-F1 farkı **+0,006772 (+0,6772 yüzde puan)** oldu. Grup kesişimleri, yakın kopya bilgisinin kat sınırını aşabildiğini gösterir. Bölücü seçimi kat bileşimlerini de değiştirdiğinden gözlenen skor farkının ne kadarının grup kesişiminden kaynaklandığı bu tasarımla belirlenemez. Gruplu CV kayıtlı grupları birlikte tutar. Grup tanımının kapsamadığı benzer çekimler kalabilir. [Kopya raporu](../duplicate_report.md) · [Farklı parametrelerle yürütülen önceki karşılaştırma](../../scripts/leakage_cv.py)

![Gruplu ve grupsuz CV için seed bazında macro-F1 ve grup çakışmasından etkilenen doğrulama payı](../../results/figures/a8_cv_grouping.png)
