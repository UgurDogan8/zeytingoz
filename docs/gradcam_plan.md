# EfficientNet-B0 ve klasik sınıflandırıcılar için açıklanabilirlik planı

**Durum.** Yöntem ve doğrulama protokolü hazır. Uygulama, örnek ısı haritaları ve kabul kontrolleri nihai sınıflandırıcı seçimini bekliyor.

## Modelin hangi skoru açıklanacak?

Standart Grad-CAM, hedef sınıf skorunun seçilen konvolüsyon katmanındaki aktivasyonlara göre türevini kullanır. Kanal başına uzamsal ortalama gradyan hesaplanır, aktivasyonlar bu ağırlıklarla birleştirilir ve pozitif katkılar bir ısı haritası olarak gösterilir. EfficientNet-B0’nun dondurulmuş olması, aktivasyonlara göre türev hesaplanmasına engel oluşturmaz. Mevcut NumPy embedding çıkarma yolu `torch.inference_mode()` kullanır ve gradyan grafiğini korumaz. Açıklama yolu aynı ağırlıklar ve ön işleme ile gradyanı etkin ayrı bir ileri geçiş gerektirir. [Selvaraju ve diğerleri, Grad-CAM](https://openaccess.thecvf.com/content_ICCV_2017/papers/Selvaraju_Grad-CAM_Visual_Explanations_ICCV_2017_paper.pdf#page=1) · [Ortak özellik çıkarma kodu](../src/zeytingoz/features.py)

| Nihai sınıflandırıcı | Uygulanacak açıklama |
| --- | --- |
| Lojistik regresyon | Fit edilmiş ölçekleyicinin `mean_` ve `scale_` değerleri ile doğrusal başlığın katsayıları, bias değeri ve `classes_` sırası PyTorch’a taşınır. Son konvolüsyondan seçilen sınıfın logitine kesintisiz gradyan alınır. |
| MLP | Ölçekleyici, `coefs_`, `intercepts_`, gizli katman aktivasyonları ve sınıf sırası PyTorch’ta birebir uygulanır. Grad-CAM logit üzerinden hesaplanır. |
| RBF SVM | Analitik RBF çekirdek skoru türevlenebilir. Dağıtımda scikit-learn/numpy çağrısı, çok sınıflı skor birleşimi ve kalibrasyon Torch gradyan grafiğine bağlı değildir. Karar hattının eşdeğerliği gösterilene kadar nihai model puanına dayalı örtme analizi uygulanır. |
| Random Forest, HistGradientBoosting, k-NN | Ağaç bölmeleri ve komşu seçimi ayrık adımlar içerir. Standart Grad-CAM için gerekli sınıf duyarlılığı bu karar hattında güvenilir biçimde elde edilemez. Nihai model puanına dayalı örtme analizi uygulanır. |

Kalibrasyon veya sınıf birleştirme adımları bulunan bir modelde, açıklanan logit ve arayüzdeki kalibre olasılık ayrı ayrı tanımlanır. Doğrudan Grad-CAM’in uygun olmadığı bir durumda ekip görsel karşılaştırma isterse, A9 train üzerinde eğitilen türevlenebilir lojistik regresyon veya MLP vekili kullanılabilir. Bu haritalar açıkça **“vekil modelin Grad-CAM haritası”** olarak etiketlenir. Dağıtımdaki modelle vekilin tahmin uyumu A9 val üzerinde sınıf bazında raporlanır. [Ortak sınıflandırıcı ve kalibrasyon kodu](../src/zeytingoz/models.py)

## Uygulama ve denetim

1. Dağıtılan omurga ağırlıklarını, sınıflandırıcıyı ve sınıf sırasını sabitle. `features.load_image()` ve `preprocess()` ile EXIF, RGB, kırpmasız bikübik yeniden boyutlandırma ve normalizasyonu koru. Omurgayı değerlendirme modunda tut. `model.conv_head` aday katmanında ileri ve geri yakalamaların uzamsal aktivasyon ve sonlu gradyan verdiğini nihai `timm` sürümünde doğrula.
2. Türevlenebilir başlıkta sabit A9 val örnekleri üzerinde embedding, sınıf sırası, karar skoru ve tahmin paritesini doğrula. Kalibrasyonsuz softmax veya eşdeğer kalibrasyon kullanıldığında olasılıkları da karşılaştır. Önerilen `float32` skor toleransı `atol=1e-5, rtol=1e-4` değerleridir. Parite veya gradyan doğrulaması başarısızsa nihai modele ait Grad-CAM gösterme. Haritayı EXIF yönü düzeltilmiş özgün görüntü boyutuna taşı.
3. Örtme analizinde orijinal görüntünün hedef sınıfını sabit tut. Örneğin 224 × 224 model girdisinde 4 × 4 ızgaranın her hücresini ayrı ayrı maskele ve nihai modeldeki özgün hedef sınıf olasılığı eksi maskelenmiş hedef sınıf olasılığını kaydet. Olası maske etkisini görmek için bulanık ve tek renkli iki maske türüyle sonucu karşılaştır. OOD kararı özgün görüntüde verilir. Gerekirse çevrimdışı analizde maskelenmiş türevlerin OOD işaretlerini ayrıca kaydet ve skor değişimlerini ihtiyatla yorumla. [Zeiler ve Fergus, örtme duyarlılığı](https://arxiv.org/abs/1311.2901)
4. Önce A9 val üzerinde her sınıftan doğru ve yanlış örnekleri, ayrıca ahşap masa ve diğer zeminleri kapsayan bir galeri hazırla. Nihai model sabitlendikten sonra holdout hata analizi örneklerini rapora ekle. Uygun örneklerde yaprak ve arka plan bölgelerini işaretleyip ısı haritası kütlesini bölge alanıyla birlikte veya örtme etkilerini bölgeye göre raporla. Grad-CAM düşük uzamsal çözünürlüklü model duyarlılığı gösterir. Lezyon sınırları ve biyolojik yorum için uzman incelemesi gerekir. [Arka plan denetimi](report_sections/02_veri_analizi_ve_on_isleme.md#embedding-uzayında-aykırı-değerler-a7)

## Streamlit kabul koşulu

Güncel OOD kodu entegre edildiğinde ilk karar `is_ood` üzerinden verilir. `is_ood=True` ise açıklama hesaplanmaz ve Grad-CAM, örtme haritası ile bakım önerisi arayüzde gösterilmez. Kullanıcıya dağılım dışı uyarısı ve yeniden çekim yönlendirmesi verilir. Kabul edilen ve güven eşiğini geçen görüntülerde doğrulanmış açıklama yöntemi ile bakım önerisi gösterilebilir. Sonraki entegrasyon kontrolünde, yüksek güven skorlu fakat `is_ood=True` dönen bir örnekte her iki panelin ve açıklama çağrısının atlandığı ayrıca doğrulanır.
