# Zeytin yaprağı veri setinde birebir ve yakın kopyalar

## Birebir kopyalar

G02, 3.400 ham dosyanın baytları üzerinden MD5 hesapladı ve 3.306 farklı MD5 elde etti. Birden çok dosya içeren **84 MD5 grubunda**, her gruptaki ilk temsilci hariç toplam **94 fazladan dosya** var. Her MD5 için tek temsilci embedding index'ine alındı. Kaynak arşivlerin train ve test taraflarında **24 ortak MD5** bulundu. Çakışmalar, kaynak arşiv ayrımının doğrudan bir model değerlendirmesi için veri sızıntısı riski taşıdığını gösterir. [G02 veri denetimi](../results/data_review/raw_data_audit.json) · [Mevcut veri incelemesi](data_review.md)

Aşağıdaki dört örneğin her satırında kaynak train ve test JPEG dosyalarının tam MD5'i eşleşir. Örnekler iki sağlıklı ve iki *Aculus olearius* çiftinden seçildi. Dosya adları farklı olduğunda da bayt özeti eşleşebilir. Tam özetler ve ham veri köküne göre yollar CSV'de yer alır. [Birebir kopya örnekleri](../results/data_review/exact_duplicate_examples.csv)

![Dört orijinal train/test MD5 çakışmasının yan yana görünümü](../results/figures/data_review/exact_duplicates.png)

## Yakın kopyalar ve eşik seçimi

Otomatik gruplama, StandardScaler uygulanmamış EfficientNet-B0 embedding'lerini L2 normuna böler, iki vektörün kosinüs benzerliği **0,95'i kesin olarak aştığında** aralarına bir kenar ekler ve grafiğin bağlı bileşenlerini `group_id` olarak kullanır. Aynı bileşendeki iki görüntü, ortak komşular üzerinden bağlanıyorsa birbirlerinin eşiğini aşmayabilir. G09A yalnızca hazır embedding'lerde mevcut gruplama fonksiyonunu kullanarak rehberdeki 0,92 karşılaştırmasını doğruladı. 0,95'te çıkan grup vektörü G01 ile satır satır eşleşti. [Gruplama kodu](../scripts/extract_embeddings.py) · [Grup özeti](../results/data_review/duplicate_group_summary.csv)

| Gruplama | Toplam grup | Çok görüntülü grup | Bu gruplardaki görüntü | En büyük grup |
| --- | ---: | ---: | ---: | ---: |
| G01 otomatik, kosinüs > 0,95 | 3.035 | 240 | 511 | 4 |
| Eşik karşılaştırması, kosinüs > 0,92 | 2.749 | 366 | 923 | 87 |
| G04 adayı, 0,95 ve bir manuel düzeltme | 3.034 | 241 | 513 | 4 |

0,95 seçimi 0,92'de görülen uzun zincirleri ve büyük grupları sınırlar. Ölçek, açı ve arka plan değiştiğinde aynı yaprak olabilecek fotoğraflar yine ayrı kalabilir. Ayrıca görsel benzerlik tek başına aynı yaprak kimliğini kanıtlamaz. Aşağıda her sınıftan eşiği doğrudan aşan bir çift gösterilir. [Otomatik çiftlerin yolları, MD5'leri ve kosinüsleri](../results/data_review/near_duplicate_examples.csv)

![Otomatik gruplamadan üç yakın kopya çiftinin yan yana görünümü](../results/figures/data_review/near_duplicates.png)

## G04 adayında manuel MD5 düzeltmesi

G01'de 1744 ve 1745 birer tek görüntülü gruptu. Halkalı leke etiketli çiftin ölçeklenmemiş kosinüsü **0,924421**. Dosya adları arasında dokuz saniye fark var ve çekim zamanı EXIF ile doğrulanamadı. Sap, kıvrım ve leke yerleşimi, karşılıklı en yakın komşuluk ve hizalanan yaprak bölgesindeki 0,993 parlaklık korelasyonu, aynı yaprağın farklı çekimleri olma ihtimalini destekliyor. G01 adayında bir görüntü train, diğeri val tarafındaydı. G04 adayı çifti aynı gruba aldı. [G03 görsel ve sayısal inceleme](data_review.md#1744-ve-1745-yakın-kopya-incelemesi)

Manuel kayıtta `keep_md5` değeri `ced8c0aee2b92191968f621a3145e13c`, `merge_md5` değeri `c82eb7cbeae1409c4fc6db3c3c7f8543` olarak yer alır. Kural otomatik gruplama sonrasında `merge_md5` grubundaki üyeleri `keep_md5`'in o çalışmadaki grubuna taşır. Böylece grup numaraları yeniden atanırsa kayıt hâlâ doğru çifti tanımlar. G04 adayında tek değişen grup hücresi ikinci dosyanın `1745` değerinin `1744` olmasıydı. İki dosya kendi arşiv etiketleriyle tutuldu. [MD5 düzeltme kaydı](../data/manual_group_merges.csv) · [Grup birleştirme uygulaması](../src/zeytingoz/grouping.py)

![G04 adayında MD5 ile birleştirilen 1744 ve 1745 yakın kopya çifti](../results/figures/data_review/near_duplicate_1744_1745.png)

## Sabit parametreli CV karşılaştırması

A8, resmî A9 train bölmesinde sabit lojistik regresyon (`C=1.0`, `class_weight=None)) ile tamamlandı. 42–46 seed’lerinin her birinde beş kat kullanıldı. Her katın scaler’ı kendi fit verisine uyarlandı. Gruplu CV’de 25 katın tamamında eğitim ve doğrulama grupları ayrık kaldı. Grupsuz CV’de 1.450 kat-grup kesişimi ve eğitimle grup paylaşan 1.491 doğrulama görünümü (%12,89) sayıldı. Bunlar beş seed boyunca 169 farklı gruba ait 357 farklı görüntüyü kapsadı. [A8 deney protokolü](a8_cv_protocol.md) · [Kat bazında sonuçlar](../results/leakage/a8/fold_metrics.csv)

Macro-F1, gruplu CV’de 0,953621 ± 0,002014, grupsuz CV’de 0,960393 ± 0,003230 oldu. Standart sapmalar beş seed ortalaması üzerinden hesaplandı. Ölçülen fark, grupsuz eksi gruplu, +0,006772 (+0,6772 yüzde puan) idi. Katların üyelikleri de değiştiği için farkın ne kadarını grup kesişiminin açıkladığı belirlenemedi. [Akademik raporda tam sonuçlar](report_sections/02_veri_analizi_ve_on_isleme.md#sabit-parametreli-çapraz-doğrulama-sonuçları) · [Grafik](../results/figures/a8_cv_grouping.png) · [Upstream’in ayrı Bayes ayarlı deneyi](../results/leakage/cv_grouped_vs_ungrouped.csv)
