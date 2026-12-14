# ZeytinGöz veri incelemesi ve resmî A9 bölmesi

**G05 · 10 Aralık 2026.** Uğur ekip adına 3.306 tekil görüntünün tamamının korunmasını, 1402 ve 1405 gruplarının mevcut etiketleriyle kullanılmasını, 1744 ve 1745 gruplarının birleştirilmesini ve 2.313 / 496 / 497 görüntülü A9 bölmesini onayladı. G04'te doğrulanan aday resmî bölme olarak kaydedildi. [Resmî bölme](../data/processed/splits.csv)

## Ham veri ve birebir kopyalar

G02, sabitlenmiş kaynak commit'indeki beş arşivden gelen 3.400 RGB JPEG'i Pillow ile doğruladı ve tüm pikselleri çözebildi. Boş, bozuk, etiketsiz veya çözme uyarısı veren dosya bulunmadı. Aynı MD5'e sahip dosyalarda sınıf çelişkisi yok. G03, `~/zeytingoz/data/raw` üzerinden `prepare_data.py` ile geçici bir manifest üretti. Sürümlenmiş manifest ile bayt düzeyinde eşleşti. [Veri seti arşivleri](https://github.com/sinanuguz/CNN_olive_dataset/tree/9cfb701f9ea23ef5338ff077827ea773c2ce3d5b) · [G02 ham veri denetimi](../results/data_review/raw_data_audit.json)

| Kontrol | Sonuç |
| --- | ---: |
| Ham JPEG | 3.400 |
| Tekil MD5 | 3.306 |
| Birebir kopya grubu / fazladan dosya | 84 / 94 |
| Kaynak arşivlerin train ve test taraflarında ortak MD5 | 24 |
| Tekil sağlıklı / Aculus olearius / halkalı leke | 972 / 876 / 1.458 |

G02'de birincil manifest kayıtları ile embedding index'i yol, MD5, sınıf ve sınıf kimliği alanlarında eşleşti. Hazır `float32` embedding matrisi 3.306 × 1.280 boyutunda ve tüm elemanları sonlu. Otomatik yakın kopya gruplaması ölçeklenmemiş vektörler üzerinde kosinüsü kesin olarak `> 0.95` olan çiftlerden bağlı bileşenler kuruyor. G01 index'inde 3.035 grup vardı. Bunların 240'ı birden fazla görüntü içeriyordu ve 511 görüntüyü kapsıyordu. En büyük grup dört görüntüden oluşuyordu. [Gruplama kodu](../scripts/extract_embeddings.py)

## A6 ve A7 görsel incelemesi

**A6.** EXIF yön düzeltmesi sonrası 3.306 görüntünün tamamı 800 × 600 piksel. Parlaklık gri ton ortalaması, kontrast gri ton standart sapması, keskinlik `FIND_EDGES` çıktısının varyansı olarak ölçüldü. Veri geneli `Q1 − 1,5 × IQR` ve `Q3 + 1,5 × IQR` sınırlarına göre en az bir ölçütte 579 görüntü işaretlendi. Üç uç galerideki 15 sıra 13 tekil görüntüye karşılık geliyor. [A6 ölçümleri](../results/data_review/image_statistics.csv) · [A6 uç galerileri](../results/figures/data_review/extreme_images_contact_sheet.png) · [A6 sınıf dağılımları](../results/figures/data_review/image_statistics_by_class.png)

| Ölçüt | IQR alt / üst uç sayısı |
| --- | ---: |
| Genişlik, yükseklik, piksel sayısı | 0 / 0 |
| Parlaklık | 251 / 28 |
| Kontrast | 0 / 10 |
| Keskinlik | 0 / 308 |

**A7.** `StandardScaler` bu veri kalitesi incelemesinde kullanıldı. `IsolationForest(contamination=0.01, random_state=42)` ve `LocalOutlierFactor(n_neighbors=20, contamination=0.01)` 34'er görüntü işaretledi. Birleşimde 56, kesişimde 12 görüntü var. Kesişimde 7 halkalı leke, 3 Aculus olearius ve 2 sağlıklı örnek bulunuyor. [A7 skorları](../results/data_review/embedding_outliers.csv) · [A7 kesişim galerisi](../results/figures/data_review/embedding_outliers_contact_sheet.png)

| Görsel inceleme kapsamı | Tekil görüntü | Veri tutma önerisi |
| --- | ---: | --- |
| A7 kesişim galerisi | 12 | Tümünü koru |
| A6 uç galerileri | 13 | Tümünü koru |
| 1402 ve 1405 karşılaştırması | 4 | Görüntüleri ve arşiv etiketlerini koru, olası etiket gürültüsünü kaydet |
| Arka plan galerisindeki örnekler | 12 | Küme üyelerini koru |
| **Görsel olarak incelenen toplam** | **40** | Bir örnek hem A6 hem arka plan galerisinde yer alıyor |
| **Görsel olarak incelenmeyen** | **3.266** | Otomatik eleme uygulanmadı |

Onaylanan veri politikası 3.306 tekil görüntünün tamamını korur. IQR veya embedding aykırı değer bayrağı taşıyan görüntüler de bölmede yer alır. Tarihsel G03 CSV'sindeki `policy_approval` alanı denetim günündeki durumu kaydeder. `visual_review_status` ile `retention_recommendation` inceleme ve tutma kararını, `review_galleries` görsel inceleme kaynağını, `automatic_exclusion_applied` eleme durumunu gösterir. `g02_review_decision` ve `g02_reason` alanları G02'nin 73 başlangıç kaydını korur. Orijinal G02 CSV'sinin SHA-256 özeti `7938145cbd0bd2f9cdcea4543880ebe2916bec2686cb86afa4c335a3319dc29b`. Galeriler ve karar CSV’leri G09A’da kaydedilen denetim çıktılarıdır. [G03 karar CSV'si](../results/data_review/outlier_review_decisions.csv) · [Orijinal G02 CSV'si](../results/data_review/outlier_review.csv)

## Karışık etiketli gruplar

1402 ve 1405 gruplarının her birinde bir `healthy` ve bir `peacock_spot` görüntü var. Ham arşiv, manifest ve index etiketleri dört dosyada da eşleşiyor. İki çift de resmî A9 bölmesinde kendi grubuyla birlikte train'de. Fotoğraflar benzer görünse de doğru biyolojik etiket uzman görüşü olmadan belirlenemedi. Ekibin onayladığı politika uyarınca grup üyelikleri ve mevcut etiketler korundu. Sonraki hata analizinde aşağıdaki dört MD5 olası etiket gürültüsü olarak işaretlenecek. [Görsel karşılaştırma](../results/figures/data_review/mixed_label_groups_contact_sheet.png)

| Grup | Healthy MD5 | Peacock spot MD5 | Ölçeklenmemiş embedding kosinüsü | Dosya adlarından zaman farkı | G01 A9 katı (0 tabanlı) |
| --- | --- | --- | ---: | ---: | ---: |
| 1402 | `b67980f6fc7e8d57ed12aa53a42c485c` | `6fb665c4b0f680294e8325a4f07a76cf` | 0,973401 | 2 sn | 17 |
| 1405 | `10ba22c6eb5a3ba9260db258ed4527ec` | `045402a56409a609b5c368b615b73ec2` | 0,963300 | 3 sn | 14 |

## 1744 ve 1745 yakın kopya incelemesi

İki JPEG de ham veri kökündeki `test/test/olive_peacock_spot/` dizininde ve `peacock_spot` etiketli. Okunan ham dosya baytlarının MD5'leri manifest ve index ile eşleşiyor. İki dosya da 800 × 600 piksel. Pillow ve ExifTool çekim zamanı, kamera üreticisi veya kamera modeli içeren EXIF kaydı bulmadı. 9 saniye fark dosya adlarından geliyor. Kaynak arşivdeki `test` dizini ile A9 üyeliği farklı bölme tanımlarıdır. [Tam çözünürlüklü yan yana karşılaştırma](../results/figures/data_review/near_duplicate_1744_1745.png)

| A7 | Dosya | MD5 | G01 grup / bölme / kat | G04 grup / bölme / kat |
| --- | --- | --- | --- | --- |
| #01 | `IMG_20190729_202702.jpg` | `ced8c0aee2b92191968f621a3145e13c` | 1744 / train / 18 | 1744 / train / 12 |
| #03 | `IMG_20190729_202711.jpg` | `c82eb7cbeae1409c4fc6db3c3c7f8543` | 1745 / val / 4 | 1744 / train / 12 |

A9 katları 0 tabanlıdır. G04'te gerçek MD5'ler ham JPEG baytları, manifest, eski index ve karşılıklı eş kayıtları içeren G03 CSV'si üzerinden doğrulandı. [G03 karar CSV'si](../results/data_review/outlier_review_decisions.csv)

| Ölçüm | Sonuç |
| --- | ---: |
| Ölçeklenmemiş embedding kosinüsü | 0,9244212772 |
| `0.95` gruplama eşiğine fark | 0,0255787228 aşağıda |
| Tam kare DCT pHash Hamming uzaklığı | 14 / 63 bit |
| Tam kare yatay dHash Hamming uzaklığı | 10 / 64 bit |
| Hizalamasız tam kare gri ton Pearson `r` | 0,677 |
| Hizalanmış geniş yaprak penceresi parlaklık `r` | 0,993 |
| Hizalanmış orta koyu leke / yeşil-sarı geçiş / uç lekesi parlaklık `r` | 0,966 / 0,962 / 0,869 |

Çift karşılıklı en yakın embedding komşusu. Kendi eşleri hariç en yüksek kosinüsler sırasıyla 0,711096 ve 0,740525. G01 index'inde iki grup da tek üyeli ve iki görüntünün de `> 0.95` komşusu yok. Hash uzaklıkları tam kare üzerinden ölçüldü. pHash için gri görüntü 32 × 32'ye küçültüldü, ortonormal DCT'nin sol üst 8 × 8 bloğunda DC dışındaki katsayılar medyanla eşiklendi. dHash için 9 × 8 gri görüntüde yatay komşular karşılaştırıldı.

Hizalamada iki yaprak ucuna elle konan noktalarla tek benzerlik dönüşümü kullanıldı. Sol görüntüdeki `(205, 359)` ve `(607, 276)` noktaları sağdaki `(136, 335)` ve `(653, 225)` noktalarına eşlendi. Ölçek 1,288 ve dönüş −0,35°. Sağ görüntü bilineer örneklendi. Korelasyon, `0.299 R + 0.587 G + 0.114 B` üzerinde, sol görüntüde sırasıyla `x=202:610, y=260:363`, `x=335:455, y=326:349`, `x=455:530, y=305:331` ve `x=552:592, y=285:308` pencerelerinde ölçüldü. Geniş pencere arka plan ve gölgenin bir kısmını da içeriyor. İşaret noktaları ve pencereler bu çift için seçildiği için korelasyon yardımcı kanıt olarak değerlendirildi.

Sap, kıvrım ve leke yerleşimi, karşılıklı en yakın komşuluk ve hizalanmış bölgelerin benzerliği aynı yaprağın farklı çekimleri olma ihtimalini güçlü biçimde destekliyor. Çekim kimliği kesinleştirilemedi. G01'deki train/val ayrımından doğan sızıntı riskini gidermek için G04 index'inde yalnızca `c82eb7cbeae1409c4fc6db3c3c7f8543` satırının `group_id` değeri `1745`'ten `1744`'e alındı.

Uğur'un onayladığı manuel kayıt `keep_md5` ve `merge_md5` alanlarıyla iki görüntüyü tanımlar ve birleştirme gerekçesini `reason` alanında saklar. Extraction her çalışmada otomatik gruplamayı mevcut `> 0.95` eşiğiyle tamamladıktan sonra `merge_md5` grubunun tüm üyelerini `keep_md5`'in o çalışmadaki grubuna alır. Sayısal grup kimlikleri yeniden atanabilir. CSV sırası deterministiktir ve kural aynı index'e yeniden uygulandığında sonuç aynı kalır. Eksik, bozuk veya index'te bulunamayan bir MD5 işlemi hata ile durdurur. [MD5 kaydı](../data/manual_group_merges.csv) · [Uygulama](../src/zeytingoz/grouping.py) · [Extraction](../scripts/extract_embeddings.py)

## Arka plan kısayolu riski ve DBSCAN sınırları

| G02 kümesi | Toplam | Sağlıklı | Aculus olearius | Halkalı leke | A7 birleşim / kesişim |
| --- | ---: | ---: | ---: | ---: | ---: |
| A · Ahşap masa | 206 | 187 (%90,8) | 6 | 13 | 6 / 2 |
| B · Koyu kenarlı gri zemin | 196 | 35 | 27 | 134 (%68,4) | 5 / 2 |

Arka plan ve sınıf dağılımlarının birlikte değişmesi, modelin çekim zeminini sınıf tahmini için bir kısayol olarak kullanması riskini doğuruyor. Görsel kontrol her kümeden sınıf başına iki örneği, toplam 12 görüntüyü kapsadı. G02 küme üyeliği hesaplamayla belirlendi. Arka plan kısayolu riski henüz model üzerinde doğrulanmadı. [Arka plan galerisi](../results/figures/data_review/background_contact_sheet.png) · [Üye listeleri ve parametreler](../results/data_review/background_audit.json)

G02, sürümlenmiş `StandardScaler → PCA(50) → t-SNE(2B, perplexity=30, init=pca, seed=42)` akışını çalıştırıp `DBSCAN(eps=4.0, min_samples=5, metric="euclidean")` ile belgelenmiş iki küçük kümenin boyut ve sınıf dağılımlarını elde etti. 126 parametre bileşimi aynı iki üye listesini üretti ve bağımsız tekrar iki MD5 kümesini yeniden verdi. Özgün DBSCAN parametreleri ve MD5 listeleri erişilen kaynaklarda yok. Belgedeki 2.652 üyeli ana küme yeniden elde edilemedi. G02 ayarında en büyük küme 2.859, gürültü 15. Eski tabloda üç kümenin dışında kalan 252 örneğin durumu belgelenmemiş. Küçük kümelerin tarihsel üyeliğini doğrulamak için özgün listeler gerekir. [Ön işleme belgesi](on_isleme.md) · [G02 raporu](../../omer_g02/g02_report.md)

## A9 protokolü ve doğrulama

`StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=42)` index'teki `group_id` değerleriyle çalışır. 0–2 test, 3–5 val, 6–19 train olur. CSV index sırasını korur ve `md5,split` sütunlarını taşır. G04 adayı G01 üreticisiyle iki kez oluşturuldu ve çıktılar bayt düzeyinde eşleşti. Üretim ortamı Python 3.12.3, scikit-learn 1.9.1, pandas 3.1.2 ve NumPy 2.5.5. [A9 görev rehberi](Ömer_Görev_Rehberi.md) · [G01 üreticisi](../scripts/make_splits.py) · [G04 adayı](../.cache/omer_g04/a9_candidate.csv) · [G04 tekrarı](../.cache/omer_g04/a9_repeat.csv)

G01 adayında, G04 adayında ve resmî A9 bölmesinde bölme ve sınıf adetleri aynı.

| Bölme | Sağlıklı | Aculus olearius | Halkalı leke | Toplam | Pay | G01 → G04 grup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 681 | 612 | 1.020 | 2.313 | %69,9637 | 2.126 → 2.125 |
| Val | 145 | 132 | 219 | 496 | %15,0030 | 454 → 454 |
| Test | 146 | 132 | 219 | 497 | %15,0333 | 455 → 455 |
| **Toplam** | **972** | **876** | **1.458** | **3.306** | **%100** | **3.035 → 3.034** |

A9 yeniden hesaplandığında 1.213 görüntü (%36,6909) bölme değiştirdi. 2.093 görüntü önceki bölmesinde kaldı.

| G01 ↓ / G04 → | Train | Val | Test |
| --- | ---: | ---: | ---: |
| Train | 1.790 | 252 | 271 |
| Val | 279 | 147 | 70 |
| Test | 244 | 97 | 156 |

| Denetim | Sonuç |
| --- | --- |
| G04 doğrulamasının taban commit'i | `04b2595933ad7b59b297d458312e82e4435561e1` |
| Index bütünlüğü | 3.306 → 3.306 görüntü, 3.035 → 3.034 grup, 240 → 241 çok görüntülü grup. 0 görüntü çıkarıldı, 0 etiket değişti. Satır sırası, `md5`, `path`, `label` ve `label_id` aynı. Bayt farkı yalnızca bir `group_id` hücresinde |
| Manifest, `.npy` ve embedding metası | Ana repo ve worktree arasında bayt düzeyinde aynı. Meta gruplama alanı içermiyor. `n_images` ve `dim` mevcut matrisle uyumlu |
| Ortak yükleyici, config, model ve HPO kodu | G01 özetleriyle eşleşiyor |
| G01 aday SHA-256 | `312f8dcd6d00f90c4fdf9677bb067ae64c5fbea3e6cd006253bafa22bd80248d` |
| G04 aday ve tekrar SHA-256 | `bf89975d82fce100525cbfd99e7e783f8f36ffd777199a9538bfc551a5b4cec1` |
| G04 index SHA-256 | `24fd66be3fb11c062764851c209db68da7fdec4bd0d5c2b3efcb4a65fd5ad6ee` |
| Her iki adayda kapsam ve grup bütünlüğü | İlgili index'e göre 3.306/3.306 eşleşme, 0 eksik ve 0 fazla görüntü, 0 MD5 ve 0 `group_id` çakışması |
| Ortak `load_split` ile G04 doğrulaması | Üç bölmenin satır sırası, etiketleri ve embedding dilimleri doğrulandı |
| G04 hedefli testleri | 71 geçti, 1 atlandı. Ön işleme paritesi testinin beklediği `data/raw` yolu o koşuda worktree'de yoktu |
| Resmî `data/processed/splits.csv` SHA-256 | `bf89975d82fce100525cbfd99e7e783f8f36ffd777199a9538bfc551a5b4cec1` |

G01 ve tekrar dosyası ana reponun `.cache` dizininde korundu. Hazır `.npy` üzerinden sadece otomatik gruplama tekrar hesaplandığında eski grup vektörü birebir elde edildi. Ardından MD5 kaydı uygulanınca G04 index'i bayt düzeyinde yeniden üretildi. `.npy` yeniden üretilmedi. [G01 adayı](../../omer_candidate_splits.csv) · [G01 tekrarı](../../omer_candidate_splits_repeat.csv)

Ortak `objective.cv_folds` G04 train'indeki 2.313 görüntü ve 2.125 grup üzerinde çalıştırıldı. Varsayılan seed 42 ile validasyon katlarında sırasıyla 463, 463, 463, 462, 462 görüntü var. Her görüntü bir kez validasyona düştü ve hiçbir katta eğitim ile validasyon arasında ortak grup çıkmadı. Birleşen çift birlikte 2. validasyon katına düştü (0 tabanlı 1). Seed 43–46 ile grubun 1 tabanlı validasyon katları sırasıyla 3, 2, 2, 4 ve tüm katlarda grup çakışması yine sıfır. G01'de 1744, seed 42 ile 5. validasyon katındaydı ve 1745 A9 val'deydi. A9 test bölmesi dosya, üyelik ve dağılım açısından kontrol edildi. Model performansı ölçülmedi, holdout ve HPO başlatılmadı. [Ortak CV kodu](../src/zeytingoz/objective.py)

## Resmî bölmeyi yeniden üretme

Index düzeltmesini embedding çıkarmadan doğrulamak için G04 tabanındaki index'i Git'ten okuyup MD5 kaydını uygulayın. A9 üreticisini ayrı bir çıktı yoluyla çalıştırıp sonucu sürümlenmiş resmî dosyayla karşılaştırın.

```bash
set -euo pipefail
base=04b2595933ad7b59b297d458312e82e4435561e1
index=data/processed/embeddings_efficientnet_b0_index.csv
official=data/processed/splits.csv

git show "$base:$index" | PYTHONPATH=src python -c '
import sys
import pandas as pd
from zeytingoz.grouping import apply_manual_group_merges

original = pd.read_csv(sys.stdin)
corrected = apply_manual_group_merges(original)
corrected.to_csv(sys.stdout, index=False, lineterminator="\n")
' | cmp - "$index"

run_dir=$(mktemp -d)
candidate="$run_dir/a9_candidate.csv"
python scripts/make_splits.py --out "$candidate"
cmp "$candidate" "$official"
printf '%s  %s\n' \
  24fd66be3fb11c062764851c209db68da7fdec4bd0d5c2b3efcb4a65fd5ad6ee "$index" \
  bf89975d82fce100525cbfd99e7e783f8f36ffd777199a9538bfc551a5b4cec1 "$official" \
  | sha256sum --check --strict
```

`ZEYTINGOZ_SPLITS_PATH` geçici bir dosyanın yüklenmesini sağlar. Resmî üreticinin varsayılan çıktı yolu `data/processed/splits.csv` olarak kalır ve üretici var olan dosyayı korur.
