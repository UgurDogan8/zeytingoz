# Hata Analizi

> **Keşifsel (ön kayıt dışı).** Bu bölüm, resmî holdout'tan (commit `962b0c8`) sonra yapıldı. Ön kayıtta yer almaz. Yalnızca `results/holdout/test_predictions.csv` okundu. Model, eşikler ve holdout sonuçları değiştirilmedi. Buradaki bulgular hiçbir model ya da eşik kararına girmez. Test seti tükendiği için bu örüntüleri doğrulamak saha testine ya da yeni veriye kalır.

## Kapsam ve yöntem

Final paket (`model-v1`, LogReg, `C = 0,0382`, train+val ile eğitildi) A9 testindeki 497 görüntünün 480'ini doğru sınıflandırdı (doğruluk 0,966). 17 görüntüyü yanlış sınıflandı. Güven 0,57'nin altında kaldığı için 7 görüntüde çekimser kaldı. Bu 7 görüntünün 4'ü yanlış sınıflanan görüntülerdendi. Böylece incelenen görüntü sayısı 20 oldu. Bu 20 görüntünün hiçbiri OOD reddine düşmedi. Cevap verilen 490 görüntüde 13 hata var (doğruluk 477/490 = 0,973).

Grad-CAM, tahmin edilen sınıfın skoru için final paketle hesaplandı. Haritalar çizilmeden önce paketin her görüntüde holdout olasılıklarını ve OOD skorunu 1e-4 toleransla yeniden ürettiği denetlendi; 20 görüntünün hepsi bu denetimden geçti. Arka plan kümesi EDA'daki DBSCAN kümelerinden alındı (`background_cluster`: A = ahşap masa, B = koyu kenarlı gri zemin, diğerleri = açık zeminli ana kütle). Parlaklık gri ton ortalamasıdır. Keskinlik, `FIND_EDGES` varyansıdır; düşük değer bulanık görüntü demektir. Parlaklık ve keskinlik, test görüntüleri arasında üçte birlik dilimlere ayrıldı. [Veri analizi](02_veri_analizi_ve_on_isleme.md) · [Ön işleme bulguları](../on_isleme.md)

| Gerçek \ Tahmin | Sağlıklı | Aculus olearius | Halkalı leke |
| --- | ---: | ---: | ---: |
| Sağlıklı (146) | 143 | 0 | 3 |
| Aculus olearius (132) | 0 | 127 | 5 |
| Halkalı leke (219) | **8** | 1 | 210 |

En sık karışıklık halkalı lekeden sağlıklıya (8 görüntü). İkinci sırada Aculus olearius → halkalı leke var (5 görüntü). Model Aculus olearius'u sağlıklı yaprakla hiç karıştırmadı.

## Yanlış sınıflanan görüntüler

> **Keşifsel (ön kayıt dışı).** 17 yanlış sınıflanan test görüntüsü, en düşük güvenden başlayarak sıralandı. Her görüntünün sağında tahmin edilen sınıfın Grad-CAM haritası yer alır.

![Yanlış sınıflanan test görüntüleri](../../results/error_analysis/gallery_errors.png)

Hataların güveni %50,7 ile %99,3 arasında değişir. 17 hatanın 13'ü 0,57 eşiğinin üstünde kaldığı için çekimser kalma bu hataların çoğunu yakalamaz. Yanlış sınıflanan görüntülerin OOD skoru medyanı 0,168, doğru sınıflananlarınki 0,170. Hatalar dağılım içi zor örneklerdir. OOD koruması bu hataları yakalamak için tasarlanmamıştır ve yakalamadı.

## Çekimser kalınan görüntüler

> **Keşifsel (ön kayıt dışı).** Güveni 0,57'nin altında kalan 7 test görüntüsü. Uygulama bu görüntülerde sınıf yerine "Emin değilim" gösterir.

![Çekimser kalınan test görüntüleri](../../results/error_analysis/gallery_abstained.png)

Çekimser kalınan 7 görüntünün 4'ü yanlış sınıflanmıştı. Bu 4 hata eşik sayesinde kullanıcıya gösterilmez. Kalan 3 görüntü doğru sınıflanmıştı; bu görüntülerde eşik doğru bir cevabı gizledi. Sağlıklı etiketli `IMG_20190729_181621` ve `181624` aynı yakın kopya grubundandır (grup 1425). Soluk, açık renkli bu yaprak bir çekimde sağlıklı (%43,2), diğerinde halkalı leke (%56,3) tahmin edilmiş, iki çekimde de eşiğin altında kalmıştır.

## Halkalı leke → sağlıklı karışıklığı

> **Keşifsel (ön kayıt dışı).** Halkalı leke etiketli olup sağlıklı tahmin edilen 8 test görüntüsü. Grad-CAM, sağlıklı sınıfının skoru içindir.

![Halkalı leke → sağlıklı karışıklığı](../../results/error_analysis/peacock_to_healthy.png)

- **Hatalar birkaç yaprakta toplanıyor.** 8 görüntü 5 yakın kopya grubundan gelir. Bunların 4'ü aynı yaprağın farklı çekimleridir (grup 2212: `IMG_20190729_180206`, `180213`, `181649`, `181655`). Bu yaprağın ortasında tek, küçük ve soluk bir leke vardır. Diğer yapraklarda da leke azdır ya da belirsizdir. Bunlar erken evre ya da hafif enfeksiyon örnekleri olabilir. Etiket gürültüsü de dışlanamaz.
- **Hataların hepsi aynı kaynak klasörlerden geliyor.** 8 hatanın tümü `train3` ve `train4` arşivlerindendir. Bu klasörler yalnızca halkalı leke görüntüsü içerir ve testte bu klasörlerden 178 halkalı leke görüntüsü vardır. `test` arşivindeki 41 halkalı leke görüntüsünde bu karışıklık hiç görülmedi. Klasörler farklı çekim oturumlarını yansıtıyor olabilir.
- **Grad-CAM çoğunlukla zemini gösteriyor.** 8 haritanın 6'sında sağlıklı skoru yapraktan çok açık zemine ve yaprağın uçlarına bağlanıyor. Yalnızca `IMG_20190806_165728` ve `170431` haritaları yaprağın ortasında yoğunlaşıyor. Leke bölgesi hiçbirinde öne çıkmıyor. Bu, modelin "belirgin leke yok → sağlıklı" kararını yaprağın belirli bir bölgesine dayandırmadığını düşündürür. Grad-CAM nedensel bir kanıt değildir. Haritalar, en son konvolüsyon katmanının 7 × 7 çözünürlüğünden büyütülmüştür.
- **Eşik bu hataların yalnızca 2'sini gizliyor.** Grup 2212'den iki görüntü %51,7 ve %51,9 güvenle çekimser kaldı. Diğer 6 görüntünün güveni %69,9 ile %95,5 arasındadır.

## Hataların dağılımı

> **Keşifsel (ön kayıt dışı).** Betimsel tablo. Güven aralığı ya da hipotez testi yoktur. Hata sayıları küçük olduğu için dilimler arasındaki farklar rastlantıyla uyumludur. Yakın kopyalar bağımsız olmadığından hatalı grup sayısı da verilmiştir.

| Faktör | Düzey | Test | Gerçek sağlıklı oranı | Yanlış | Hatalı grup | Hata oranı | Çekimser | Halkalı leke → sağlıklı |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Arka plan | Ahşap masa (küme A) | 26 | 0,962 | 0 | 0 | 0,000 | 0 | 0 |
| Arka plan | Açık zemin (ana kütle) | 441 | 0,259 | 16 | 13 | 0,036 | 7 | 8 |
| Arka plan | Koyu kenarlı gri (küme B) | 30 | 0,233 | 1 | 1 | 0,033 | 0 | 0 |
| Parlaklık | Düşük | 166 | 0,313 | 5 | 4 | 0,030 | 2 | 4 |
| Parlaklık | Orta | 165 | 0,224 | 8 | 7 | 0,048 | 4 | 4 |
| Parlaklık | Yüksek | 166 | 0,343 | 4 | 4 | 0,024 | 1 | 0 |
| Keskinlik | Düşük (bulanık) | 166 | 0,313 | 2 | 2 | 0,012 | 1 | 1 |
| Keskinlik | Orta | 165 | 0,327 | 6 | 6 | 0,036 | 2 | 3 |
| Keskinlik | Yüksek | 166 | 0,241 | 9 | 6 | 0,054 | 4 | 4 |
| Yakın kopya grubu | Tek görüntü | 419 | 0,234 | 12 | 12 | 0,029 | 3 | 4 |
| Yakın kopya grubu | Grup (≥ 2 görüntü) | 78 | 0,615 | 5 | 2 | 0,064 | 4 | 4 |
| Kaynak klasör | `test` | 90 | 0,311 | 5 | 5 | 0,056 | 2 | 0 |
| Kaynak klasör | `Train1` | 118 | 1,000 | 1 | 1 | 0,008 | 0 | 0 |
| Kaynak klasör | `Train2` | 111 | 0,000 | 3 | 3 | 0,027 | 2 | 0 |
| Kaynak klasör | `train3` | 64 | 0,000 | 5 | 2 | 0,078 | 2 | 5 |
| Kaynak klasör | `train4` | 114 | 0,000 | 3 | 3 | 0,026 | 1 | 3 |

[Tablonun CSV'si](../../results/error_analysis/breakdown.csv) · [20 görüntünün öznitelikleri](../../results/error_analysis/cases.csv)

- **Arka plan.** Ahşap masa kümesindeki 26 test görüntüsünde hata yoktur. Bu, arka plan kısayolunun olmadığını göstermez. Bu görüntülerin 25'i sağlıklıdır, yani "ahşap = sağlıklı" kısayolu bu görüntülerde de doğru cevap verirdi. Testte ahşap zeminde yalnızca bir hastalıklı yaprak var. Kısayolu sınamak için ahşap zeminde çekilmiş hastalıklı yapraklar gerekir. Bu, saha testinde ayrıca denenmelidir. [Saha testi planı](../field_test_plan.md)
- **Parlaklık ve keskinlik.** Hatalar parlaklık dilimlerine dengeli dağılmıştır. Bulanık görüntülerde hata artmıyor. Hatalar keskin dilimde biraz daha fazla, ancak bu dilimdeki 9 hata 6 gruptan geliyor ve 4'ü grup 2212'ye ait.
- **Yakın kopya grubu.** Grupta yer alan görüntülerde hata oranı daha yüksek görünür (0,064 / 0,029). Ancak bu 5 hata yalnızca 2 gruptan gelir. Fark tek bir yaprağın (grup 2212) dört çekimiyle açıklanır.
- **Kaynak klasör.** Halkalı leke → sağlıklı karışıklığı yalnızca `train3` ve `train4` arşivlerinde görüldü. Bu, en tutarlı örüntüdür. Ancak bu iki klasördeki 8 hata yalnızca 5 yapraktan gelir.

## Sonuç

Hataların çoğu, belirtileri zayıf ya da belirsiz yapraklarda ve sınıf sınırına yakın örneklerde toplanıyor. En belirgin zayıflık, lekesi az olan halkalı leke yapraklarının sağlıklı sanılmasıdır. Bu hatalar `train3`/`train4` çekim oturumlarındaki birkaç yaprakta yoğunlaşır. Görüntü kalitesi (parlaklık, bulanıklık) hatalarla belirgin bir ilişki göstermiyor. Ahşap zemin kısayolu test bölmesinde ne doğrulanabilir ne de çürütülebilir. Saha testinde ahşap ve koyu zeminde çekilmiş hastalıklı yapraklar bu soruyu yanıtlamak için öncelikli olmalıdır.

## Yeniden üretim

```bash
python scripts/error_analysis.py
```

Galeriler için `data/raw/` altında ham görüntüler ve `models/final_logreg.joblib` gerekir. Paket `model-v1` Release'inden indirilebilir; betik paketin `final` amaçlı olduğunu denetler. Yalnızca tablolar için `--no-figures` kullanılabilir. Betik holdout dosyalarına yazmaz; çıktılar `results/error_analysis/` altına gider. [Betik](../../scripts/error_analysis.py)
