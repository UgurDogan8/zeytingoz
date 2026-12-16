# ZeytinGöz model kartı taslağı

**Durum.** Nihai model seçimi, holdout sonuçları ve saha doğrulaması bekleniyor. [Streamlit uygulaması](https://zeytingoz.streamlit.app)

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
| Sınıflandırıcı, hiperparametreler ve seçim gerekçesi | Bekleniyor |
| Artefakt sürümü, SHA-256 ve dağıtım kodu sürümü | Bekleniyor |
| Olasılık kalibrasyonu ve çekimserlik eşiği | Bekleniyor |
| Güncel OOD referans kümesi, uzaklık tanımı, `k` ve eşik | Aşağıda belgelenmiştir |
| Açıklama yöntemi ve modelle uyum doğrulaması | [Grad-CAM ve açıklanabilirlik planı](gradcam_plan.md) |

## Güncel OOD koruması

İndeks, resmî A9 train bölmesindeki 2.313 adet L2 normalize EfficientNet-B0 embedding’inden kurulur. Skor en yakın 10 referansa olan kosinüs uzaklıklarının ortalamasıdır. Eşik A9 val bölmesindeki 496 skorun 99. persentilidir ve kayıtlı değeri `0.30764320492744446`’dır. Yalnızca `skor > eşik` olduğunda OOD reddi verilir. Sınıflandırıcı omurgası fine-tune edilmiş olsa bile OOD için aynı dondurulmuş ImageNet omurgası kullanılır. Uygulama yüklenirken embedding dosyasının ve train referans kimliklerinin SHA-256 özetleri denetlenir. [Dedektör](../src/zeytingoz/ood.py) · [Eşik kaydı](../app/ood_threshold.json)

Upstream, telefon, başka bitki yaprağı ve nesne/sahne alt kümelerinden toplam 67 OOD görüntüsünü değerlendirdi. A9 val, eşik belirleme ve dağılım içi karşılaştırma için kullanıldı. Kampüs saha doğrulaması bekliyor. [Upstream OOD değerlendirmesi](../results/ood/ood_eval.csv) · [Saha testi planı](field_test_plan.md)

Görüntü bazlı CSV’deki sınıf ve güven sütunları, holdout’tan sonra final paketle (`logreg (final)`, model-v1) yeniden üretildi; önceki sürüm `logreg (dev)` paketindendi. OOD skorları ve kararları dondurulmuş omurgaya ve train referans indeksine dayanır, değişmedi. **Keşifsel (ön kayıt dışı):** bu tablo ön kayıtlı holdout sonuçlarının parçası değildir. [Görüntü bazlı OOD kaydı](../results/ood_predictions.csv) · [Dev model ve holdout denetimi](dev_model_holdout_audit.md)

## Değerlendirme

Aday seçiminde ana ölçüt, A9 train üzerinde beş katlı gruplu CV ile hesaplanan macro-F1’dir. Doğrulama bölmesi aday karşılaştırması, kalibrasyon ve çekimserlik eşiği seçimi için ayrılır. Nihai model sabitlendikten sonra A9 test bir kez değerlendirilir. Skorların hangi tahmin evrenine ait olduğu açıkça belirtilir. Tüm test görüntülerindeki sınıflandırma metrikleri ile dağıtım filtreleri sonrasındaki kapsama ve kabul edilen görüntülerdeki metrikler ayrı verilir. [Holdout değerlendirme kodu](../scripts/evaluate_holdout.py)

Arayüz geliştirme paketi bütün tekil görüntülerle, A9 test üyeleri dahil, fit edilmiştir. Teknik eşdeğerlik kontrolleri yalnızca tahmin ve açıklama uygulamalarının uyumuna dair kanıt sağlar. Nihai model için resmî test metriği bu denetimde bulunamadı. [Dev model ve holdout denetimi](dev_model_holdout_audit.md)

| Nihai A9 test çıktısı | Değer |
| --- | --- |
| Macro-F1 ve doğruluk | Bekleniyor |
| Makro kesinlik, duyarlılık ve özgüllük | Bekleniyor |
| Makro ROC-AUC (bire karşı hepsi) | Bekleniyor |
| Sınıf bazında destek, metrikler ve karmaşıklık matrisi | Bekleniyor |
| OOD reddi, düşük güvenle çekimserlik ve kapsama | Bekleniyor |
| Gerçek yapraklarda OOD yanlış reddi ve saha kapsamı | Saha testi bekleniyor |

## Uygulama koşulları ve sınırlamalar

Uygulama tek yaprağın kadrajı doldurduğu, gün ışığında ve açık renkli düz zeminde çekilmiş fotoğraflar için tasarlanmıştır. Diğer hastalıklar, beslenme bozuklukları, türler ve birden fazla belirti içeren fotoğraflarda üç sınıfın dışında olasılıklar vardır. Denizli örneklemi, benzer çekimler, olası etiket gürültüsü ve sınıfla ilişkili arka planlar genelleme gücünü sınırlar. OOD koruması uzaklığa dayanır. Gerçek yaprakları reddedebilir ve tanımadığı bazı görüntüleri kabul edebilir. Güven skoru, kalibrasyon ve saha verisiyle birlikte yorumlanır. [Veri analizi](report_sections/02_veri_analizi_ve_on_isleme.md) · [Saha testi planı](field_test_plan.md)

Nihai paket ve sonuçlar doğrulandıktan sonra bu kartın uygulama sürümü `app/model_card.md` olarak hazırlanır.
