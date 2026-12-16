# ZeytinGöz model kartı

**Durum.** Final model `model-v1` yayında. A9 test bölmesi ön kayda uygun olarak bir kez değerlendirildi (commit `962b0c8`). Saha doğrulaması bekleniyor. Uygulamadaki Model Kartı sekmesinin metni [`app/model_card.md`](../app/model_card.md) dosyasındadır. [Streamlit uygulaması](https://zeytingoz.streamlit.app)

## Amaç ve hedef kullanıcılar

ZeytinGöz, tek bir zeytin yaprağı fotoğrafı için üç sınıftan birine ait olasılık tahminleri sunan bir karar destek aracıdır. Üreticiler ve saha gözlemcileri, sonucu bir ön değerlendirme olarak kullanabilir. Hastalık veya zararlı teşhisi ve mücadele kararı için ziraat mühendisi değerlendirmesi gerekir. Sınıfa özel bakım metinleri genel izleme ve kültürel bakım adımlarını içerir. [Bakım metinleri ve resmî kaynaklar](care_recommendations.md)

| Model çıktısı | Yorum |
| --- | --- |
| `healthy` | Sağlıklı görünüme benzerlik. Tek yaprak üzerinden ağacın genel sağlığı belirlenemez. |
| `aculus_olearius` | *Aculus olearius* zararıyla ilişkilendirilen örneklere benzerlik. |
| `peacock_spot` | Halkalı leke etiketli örneklere benzerlik. |
| Çekimser sonuç | Sınıf skorlarından hesaplanan güven dağıtım eşiğinin altında kalmıştır. |
| OOD reddi | Görüntü embedding’inin referans örneklere uzaklığı, k-NN tabanlı dağılım dışı (OOD) korumasının sınırını aşmıştır. OOD reddinde veya karar alınamadığında tahmin, ısı haritası ve bakım önerisi gizlenir. |

## Veri ve model hattı

Denizli’de toplanan Uğuz ve Uysal veri setindeki 3.400 dosya MD5 ile tekilleştirilmiştir. Kalan 3.306 görüntünün 972’si sağlıklı, 876’sı *Aculus olearius* ve 1.458’i halkalı leke etiketlidir. Resmî A9 bölmesinde 2.313 train, 496 val ve 497 test görüntüsü bulunur. Olası yakın kopyalar `group_id` ile aynı bölmeye atanmıştır. [Veri seti seçimi](report_sections/01_veri_seti_secimi.md) · [Resmî A9](report_sections/03_resmi_a9_veri_bolmesi.md)

Görüntü, EXIF yönü düzeltilip RGB’ye çevrildikten sonra kırpılmadan bikübik olarak 224 × 224 boyutuna getirilir ve ImageNet normalizasyonu uygulanır. Dondurulmuş EfficientNet-B0, 1.280 bileşenli bir embedding üretir. Klasik sınıflandırıcı adayları lojistik regresyon, RBF SVM, Random Forest, k-NN, HistGradientBoosting ve MLP’dir. [Ön işleme](on_isleme.md) · [HPO protokolü](hpo_protocol.md)

| Nihai dağıtım bilgisi | Durum |
| --- | --- |
| Sınıflandırıcı, hiperparametreler ve seçim gerekçesi | Dondurulmuş EfficientNet-B0 + `StandardScaler` → lojistik regresyon, `C = 0,0382`, `class_weight = None`, L2, `lbfgs`. Bayes (Optuna TPE) araması, seed 43, deneme 5. Seçim kanıtı: train içi gruplu CV macro-F1 0,959 ± 0,006, val macro-F1 0,956. [Ön kayıt](holdout_preregistration.md) · [Val karşılaştırması](../results/model_selection/val_comparison.md) |
| Eğitim verisi | A9 train + val, 2.809 görüntü. Test görüntüleri eğitimde yoktur |
| Artefakt sürümü, SHA-256 ve dağıtım kodu sürümü | GitHub Release `model-v1`, `final_logreg.joblib`, SHA-256 `73488cf5be938d24568296115b06c27e37494b92f493cd1cc6d7ab6a00696680`. Etiket holdout commit'i `962b0c8`'i gösterir; ön kayıt `02921bd`. Uygulama paketi yüklerken özeti doğrular |
| Olasılık kalibrasyonu ve çekimserlik eşiği | Ek kalibrasyon yok (`predict_proba`). Çekimserlik eşiği 0,57: val'de cevap verilenlerde doğruluk ≥ 0,97 olan en düşük güven. [Eşik kaydı](../results/final/abstention_threshold.json) |
| Güncel OOD referans kümesi, uzaklık tanımı, `k` ve eşik | Aşağıda belgelenmiştir |
| Açıklama yöntemi ve modelle uyum doğrulaması | [Grad-CAM ve açıklanabilirlik planı](gradcam_plan.md) |

## Güncel OOD koruması

İndeks, resmî A9 train bölmesindeki 2.313 adet L2 normalize EfficientNet-B0 embedding’inden kurulur. Skor en yakın 10 referansa olan kosinüs uzaklıklarının ortalamasıdır. Eşik A9 val bölmesindeki 496 skorun 99. persentilidir ve kayıtlı değeri `0.30764320492744446`’dır. Yalnızca `skor > eşik` olduğunda OOD reddi verilir. Sınıflandırıcı omurgası fine-tune edilmiş olsa bile OOD için aynı dondurulmuş ImageNet omurgası kullanılır. Uygulama yüklenirken embedding dosyasının ve train referans kimliklerinin SHA-256 özetleri denetlenir. [Dedektör](../src/zeytingoz/ood.py) · [Eşik kaydı](../app/ood_threshold.json)

Upstream, telefon, başka bitki yaprağı ve nesne/sahne alt kümelerinden toplam 67 OOD görüntüsünü değerlendirdi. A9 val, eşik belirleme ve dağılım içi karşılaştırma için kullanıldı. Kampüs saha doğrulaması bekliyor. [Upstream OOD değerlendirmesi](../results/ood/ood_eval.csv) · [Saha testi planı](field_test_plan.md)

Görüntü bazlı CSV’deki sınıf ve güven sütunları, holdout’tan sonra final paketle (`logreg (final)`, model-v1) yeniden üretildi; önceki sürüm `logreg (dev)` paketindendi. OOD skorları ve kararları dondurulmuş omurgaya ve train referans indeksine dayanır, değişmedi. **Keşifsel (ön kayıt dışı):** bu tablo ön kayıtlı holdout sonuçlarının parçası değildir. [Görüntü bazlı OOD kaydı](../results/ood_predictions.csv) · [Dev model ve holdout denetimi](dev_model_holdout_audit.md)

## Değerlendirme

Aday seçiminde ana ölçüt, A9 train üzerinde beş katlı gruplu CV ile hesaplanan macro-F1’dir. Doğrulama bölmesi aday karşılaştırması, kalibrasyon ve çekimserlik eşiği seçimi için ayrılır. Nihai model sabitlendikten sonra A9 test bir kez değerlendirilir. Skorların hangi tahmin evrenine ait olduğu açıkça belirtilir. Tüm test görüntülerindeki sınıflandırma metrikleri ile dağıtım filtreleri sonrasındaki kapsama ve kabul edilen görüntülerdeki metrikler ayrı verilir. [Holdout değerlendirme kodu](../scripts/evaluate_holdout.py)

Geliştirme paketi (`model-dev`) bütün tekil görüntülerle, A9 test üyeleri dahil, fit edilmişti. Bu paket için test metriği raporlanmaz ve uygulama artık onu varsayılan olarak yüklemez. Aşağıdaki sonuçlar yalnızca final pakete aittir. [Dev model ve holdout denetimi](dev_model_holdout_audit.md)

### A9 holdout sonuçları

497 test görüntüsü, 455 yakın kopya grubu. Köşeli parantezler %95 güven aralığıdır: `group_id` düzeyinde 1.000 tekrarlı yüzdelik bootstrap, seed 42. Her metrikte 1.000 tekrarın hepsi tanımlıdır (`n_valid = 1000`). Sınıflandırma metrikleri tüm test görüntülerinde, OOD ve çekimserlik filtreleri uygulanmadan hesaplanmıştır. [Metrikler](../results/holdout/metrics.json) · [Güven aralıkları](../results/holdout/bootstrap_ci.csv)

| Metrik | Değer [%95 GA] |
| --- | --- |
| Macro-F1 | 0,967 [0,946–0,985] |
| Doğruluk | 0,966 [0,943–0,984] |
| Makro kesinlik | 0,968 [0,945–0,987] |
| Makro duyarlılık | 0,967 [0,947–0,984] |
| Makro özgüllük | 0,982 (güven aralığı ön kayıtta yok; sınıf bazında aşağıda) |
| Ağırlıklı F1 | 0,966 [0,943–0,984] |
| Makro ROC-AUC (bire karşı hepsi) | 0,996 [0,992–0,999] |
| ECE (15 kutu) | 0,018 [0,014–0,041] |
| Kapsama, güven ≥ 0,57 | 0,986 [0,972–0,996] (490 / 497) |
| Cevap verilenlerde doğruluk | 0,973 [0,957–0,988] (477 / 490) |
| Test yapraklarında OOD yanlış reddi | 0,012 [0,002–0,026] (6 / 497) |

| Sınıf | Destek | Kesinlik | Duyarlılık | Özgüllük [%95 GA] | F1 |
| --- | ---: | ---: | ---: | --- | ---: |
| Sağlıklı | 146 | 0,947 | 0,979 | 0,977 [0,948–0,997] | 0,963 |
| Aculus olearius | 132 | 0,992 | 0,962 | 0,997 [0,991–1,000] | 0,977 |
| Halkalı leke | 219 | 0,963 | 0,959 | 0,971 [0,949–0,989] | 0,961 |

| Gerçek \ Tahmin | Sağlıklı | Aculus olearius | Halkalı leke |
| --- | ---: | ---: | ---: |
| Sağlıklı | 143 | 0 | 3 |
| Aculus olearius | 0 | 127 | 5 |
| Halkalı leke | 8 | 1 | 210 |

Val sonucuyla tutarlıdır: val macro-F1 0,956, testte 0,967 ve val değeri testin güven aralığı içindedir. En sık hata halkalı lekenin sağlıklı sanılmasıdır (8 görüntü). Keşifsel hata analizine göre bu hatalar, lekesi az olan birkaç yaprakta toplanır. [Hata analizi](report_sections/08_hata_analizi.md) · [Karmaşıklık matrisi](../results/holdout/confusion_matrix.png) · [ROC eğrileri](../results/holdout/roc_curves.png)

Saha koşullarında gerçek yapraklardaki OOD yanlış reddi ve kapsama henüz ölçülmedi. [Saha testi planı](field_test_plan.md)

## Uygulama koşulları ve sınırlamalar

Uygulama tek yaprağın kadrajı doldurduğu, gün ışığında ve açık renkli düz zeminde çekilmiş fotoğraflar için tasarlanmıştır.

- **Kapalı küme.** Model yalnızca üç sınıf bilir: sağlıklı, *Aculus olearius*, halkalı leke. Başka hastalıklar, beslenme bozuklukları, böcek zararları ya da başka bitki türleri için de bu üç sınıftan birini ve yüksek bir güveni verebilir. OOD koruması bunu kısmen önler: embedding'in en yakın 10 train referansına ortalama kosinüs uzaklığı 0,3076'yı aşarsa tahmin gizlenir. Ancak koruma yalnızca "görüntü bu veri setine benzemiyor" sorusunu yanıtlar. Zeytin yaprağındaki bilinmeyen bir hastalık veri setine benzeyeceği için kabul edilebilir. Koruma gerçek yaprakları da reddedebilir; testte bu oran %1,2'dir.
- **Laboratuvar koşulları.** Görüntülerin büyük çoğunluğu, toplanmış yaprakların düz zemin üzerinde, benzer ışık ve açıyla çekilmesiyle elde edilmiştir. Ağaç üzerinde, rüzgârda, gölgede ya da karmaşık arka planda çekilmiş fotoğraflarda başarı düşebilir. Test metrikleri aynı koşullardan gelen görüntülere aittir ve saha başarısını temsil etmez.
- **Arka plan kısayolu riski.** Ahşap masada çekilen 206 görüntünün %91'i sağlıklıdır. Model "ahşap zemin = sağlıklı" ilişkisini öğrenmiş olabilir. Testteki 26 ahşap zemin görüntüsünün 25'i sağlıklı olduğundan test bu riski ölçemez. Uygulama bu yüzden açık renkli düz zemin önerir. [Hata analizi](report_sections/08_hata_analizi.md)
- **Tek bölge.** Veri yalnızca Denizli'de toplanmıştır. Başka bölgelerdeki çeşitler, iklim ve hastalık görünümleri farklı olabilir. Ayrıca yakın kopyalar ve olası etiket gürültüsü genelleme gücünü sınırlar.
- **Saha testi bekleniyor.** Kampüste çekilecek fotoğraflarla saha doğrulaması planlandı. Sonuçlar gelene kadar uygulama bir karar destek aracıdır ve ziraat mühendisi değerlendirmesinin yerine geçmez. [Saha testi planı](field_test_plan.md)

Güven skoru ek kalibrasyon yapılmadan `predict_proba` çıktısıdır. Testte ECE 0,018'dir. Güven, saha verisiyle birlikte yorumlanmalıdır. [Veri analizi](report_sections/02_veri_analizi_ve_on_isleme.md)
