### Model ne yapar?

ZeytinGöz, tek bir zeytin yaprağı fotoğrafını üç sınıftan birine ayırır: **sağlıklı**, ***Aculus olearius*** (zeytin pasakarı) ve **halkalı leke**. Sonuç bir ön değerlendirmedir. Teşhis ve ilaçlama kararı için ziraat mühendisine danışın.

| | |
| --- | --- |
| Model | Dondurulmuş EfficientNet-B0 (ImageNet) + lojistik regresyon (`C = 0,0382`) |
| Paket | GitHub Release `model-v1`, SHA-256 `73488cf5…6680`; uygulama yüklerken doğrular |
| Eğitim verisi | Uğuz ve Uysal zeytin yaprağı veri seti (Denizli), tekilleştirilmiş 3.306 görüntüden A9 train + val bölmesindeki 2.809 görüntü |
| Seçim | Bayes (Optuna TPE) araması; train içi gruplu CV macro-F1 0,959, doğrulama macro-F1 0,956 |
| Çekimser kalma | Güven 0,57'nin altındaysa sınıf gösterilmez (eşik doğrulama bölmesinde seçildi) |
| OOD koruması | Görüntü eğitim verisine benzemiyorsa (k-NN uzaklığı > 0,3076) tahmin gizlenir |

### Test sonuçları

Eğitimde hiç kullanılmamış 497 test görüntüsü, ön kayda uygun olarak **bir kez** değerlendirildi. Köşeli parantezler %95 güven aralığıdır (yakın kopya grubu düzeyinde 1.000 tekrarlı bootstrap).

| Metrik | Değer [%95 GA] |
| --- | --- |
| Macro-F1 | 0,967 [0,946–0,985] |
| Doğruluk | 0,966 [0,943–0,984] |
| Makro kesinlik | 0,968 [0,945–0,987] |
| Makro duyarlılık | 0,967 [0,947–0,984] |
| Makro özgüllük | 0,982 |
| Makro ROC-AUC | 0,996 [0,992–0,999] |
| Kalibrasyon hatası (ECE) | 0,018 [0,014–0,041] |
| Kapsama, güven ≥ 0,57 | 0,986 [0,972–0,996] |
| Cevap verilenlerde doğruluk | 0,973 [0,957–0,988] |
| Gerçek yapraklarda OOD yanlış reddi | 0,012 [0,002–0,026] |

| Sınıf | Test görüntüsü | Duyarlılık | Özgüllük [%95 GA] | F1 |
| --- | ---: | ---: | --- | ---: |
| Sağlıklı | 146 | 0,979 | 0,977 [0,948–0,997] | 0,963 |
| Aculus olearius | 132 | 0,962 | 0,997 [0,991–1,000] | 0,977 |
| Halkalı leke | 219 | 0,959 | 0,971 [0,949–0,989] | 0,961 |

En sık hata, lekesi az olan halkalı leke yapraklarının sağlıklı sanılmasıdır (219 görüntüden 8'i).

### Sınırlamalar

- **Yalnızca üç sınıf.** Başka hastalık, besin eksikliği ya da zararlıları tanımaz; bunlar için de üç sınıftan birini verebilir. OOD koruması yalnızca veri setine hiç benzemeyen görüntüleri (başka nesneler, başka bitkiler) yakalar. Zeytin yaprağındaki bilinmeyen bir hastalığı yakalamayabilir.
- **Laboratuvar koşulları.** Eğitim ve test fotoğrafları, koparılmış yaprakların düz zemin üzerinde benzer ışıkta çekilmesiyle elde edildi. Ağaç üzerinde ya da karmaşık arka planda başarı düşebilir.
- **Arka plan kısayolu riski.** Veri setinde ahşap masada çekilen yaprakların %91'i sağlıklı. Model "ahşap zemin = sağlıklı" ilişkisini öğrenmiş olabilir. Yaprağı **düz, açık renkli bir zemine** koyarak çekin.
- **Tek bölge.** Veri yalnızca Denizli'den. Başka bölge ve çeşitlerde sonuçlar farklı olabilir.
- **Saha testi bekleniyor.** Gerçek kullanım koşullarındaki başarı henüz ölçülmedi. Test sonuçları saha başarısını temsil etmez.

*Bu bir karar destek aracıdır; uzman görüşünün yerine geçmez.*
