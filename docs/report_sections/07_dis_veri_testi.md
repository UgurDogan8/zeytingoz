# 7. Dış Veri Seti Testi (keşifsel, ön kayıt dışı)

> Bu bölüm ön kayıtlı holdout değerlendirmesinin parçası değildir. Plan saha testiydi: kampüste telefonla çekilmiş gerçek yapraklar. Bu fotoğraflar toplanamadı. Yerine, eğitim verisiyle hiç örtüşmeyen, internette yayımlanmış iki bağımsız zeytin yaprağı veri setinde son model (model-v1, sha256 `73488cf5…`) denendi. Sonuçlar keşifsel. Model, eşikler ve kod bu testten sonra **değiştirilmedi**.

## 7.1 Veri

| Kaynak | İçerik | Bizim sınıflarla ilişkisi |
|---|---|---|
| SparkWorks / IoT-NGIN, `SparkWorksnet/olive-leaf-dataset` (GitHub; lisans dosyası yok) | 82 "healthy", 8 "peacock_spot". Mavi kumaş zemin üzerinde tek yaprak, 2000×1500 | Aynı sınıf adları, farklı çekim koşulları |
| Osco-Mamani & Chaparro-Cruz 2023, IJACSA 14(4), doi:10.14569/IJACSA.2023.0140494; `ichaparroc/OliveLeafDiseaseDatasetTacna` | 773 görüntü, 224×224, beyaz zemin: besin eksikliği (258), fumajin/negrilla (257), virüs (258) | **Modelin bilmediği** hastalıklar, yani kapalı küme dışı |

Aynı veri setini yeniden yayımlayan iki depo (`ahmed123234/olive-leaf-dataset`, `dvegamar/repilo_en_olivos`) testten çıkarıldı. Bunlar Uğuz & Uysal 2021'in kopyaları. Kalan 863 görüntünün eğitim, doğrulama ve test verimizle md5 örtüşmesi **0**. Görüntüler lisans belirsizliği nedeniyle depoya konmadı. Yalnızca özet tablo `results/external/summary.csv` paylaşıldı.

Uygulamadaki ayarlar aynen kullanıldı: çekimserlik eşiği 0,57, OOD eşiği 0,3076 (k-NN kosinüs, k=10).

## 7.2 Sonuçlar

**SparkWorks (aynı sınıflar, farklı ortam)**

| Koşul | Sınıf | n | Doğru (tümü) | OOD reddi | Cevaplanan → doğru |
|---|---|---|---|---|---|
| Orijinal fotoğraf | healthy | 82 | %24,4 | %35,4 | 48 → %35,4 |
| Orijinal fotoğraf | peacock_spot | 8 | %100 | %62,5 | 3 → %100 |
| Yaprak kırpılmış | healthy | 82 | %20,7 | %46,3 | 41 → %31,7 |
| Mavi zemin açık renge çevrilmiş | healthy | 82 | **%50,0** | %53,7 | 36 → %58,3 |
| Mavi zemin açık renge çevrilmiş | peacock_spot | 8 | %100 | %50,0 | 4 → %100 |

Halkalı leke örneklerinin hepsi doğru bilindi. Buna karşılık "sağlıklı" etiketli yaprakların çoğu halkalı leke sanıldı.

Hatalar elle incelendi ve iki ayrı neden görüldü:

1. **Etiket gürültüsü / tanım farkı.** 82 "sağlıklı" yapraktan 14'ü belirgin biçimde sararmış. Bazılarında kenar nekrozu ya da açık renkli lekeler var. Bu 14 yaprağın hiçbiri, hiçbir koşulda "sağlıklı" bulunmadı. Uğuz & Uysal tanımıyla bunlar sağlıklı sayılmazdı. Bu durumda modelin "sağlıklı değil" demesi büyük ölçüde savunulabilir.
2. **Arka plan kayması.** Koyu yeşil ve temiz görünen 68 yaprakta yalnızca zemin rengi değiştirildi; yaprak pikselleri aynı kaldı. Bu tek değişiklikle doğruluk %25'ten **%60'a** çıktı. Model kararında arka plan rengine anlamlı ölçüde dayanıyor. Bu, 8. bölümdeki Grad-CAM gözlemiyle tutarlı: açık zemin, "sağlıklı" puanını taşıyor.

**Tacna (bilinmeyen hastalıklar, açık küme)**

| Hastalık | n | OOD reddi | Kalanların ham tahmini |
|---|---|---|---|
| Virüs | 258 | **%99,2** | — (2 görüntü geçti) |
| Fumajin (negrilla) | 257 | %83,7 | çoğunlukla peacock_spot |
| Besin eksikliği | 258 | %53,5 | çoğunlukla peacock_spot |

Model bu üç hastalığı tanımıyor. Kapalı küme bir sınıflandırıcı olduğu için en yakın "hastalıklı" sınıfa, yani halkalı lekeye kayıyor. OOD koruması virüs ve fumajin örneklerinin büyük kısmını yakaladı. Besin eksikliğinde ise yaprak görünümü eğitim verisine daha yakın olduğundan görüntülerin yarısı geçti. Çekimserlik eşiği (0,57) bu örneklerde neredeyse hiç devreye girmedi (%2–5). Yanlış tahminler yüksek güvenle veriliyor.

## 7.3 Yorum ve sınırlar

- Holdout'taki %96,7 makro-F1, **aynı çekim protokolü** için geçerli. Farklı zemin, ışık ve kamerada başarı belirgin biçimde düşüyor. Uygulamada kullanıcıya "yaprağı açık renkli düz bir zemine koyun" yönergesi verilmesi bu nedenle gerekli.
- OOD koruması yaprak olmayan görüntülerde neredeyse kusursuz (AUROC 0,9998). "Başka bir zeytin hastalığı" durumunda ise kısmen çalışıyor. Model kartındaki "yalnızca iki hastalık + sağlıklı" uyarısı bu yüzden kritik.
- Bu test gerçek bir saha testi değildir. Görüntüler başkalarınca, başka amaçla çekildi; etiket tanımları bizimkiyle birebir örtüşmüyor; SparkWorks'te peacock_spot için yalnızca 8 örnek var. Holdout'ta görülen ahşap/kâğıt zemin kısayolu da bu verilerle test edilemiyor, çünkü iki kaynakta da ahşap zemin yok.
- Olası iyileştirmeler (bu çalışmada uygulanmadı): eğitimde arka plan çeşitlendirme veya yaprak bölütleme, çok kaynaklı eğitim verisi, "diğer hastalık" sınıfı.
