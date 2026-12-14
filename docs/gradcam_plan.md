# EfficientNet-B0 ve klasik sınıflandırıcılar için açıklanabilirlik

G09E'nin [açıklama modülü](../src/zeytingoz/gradcam.py), güncel Streamlit arayüzünde Grad-CAM ve isteğe bağlı örtme duyarlılığı sağlar. [Sentetik testler](../tests/test_gradcam.py) hesapları küçük model ve omurga örnekleriyle denetler.

## Geliştirme modeli ve girdi yolu

Projenin `model-dev` yayımındaki `dev_logreg.joblib` paketi, yüklemeden önce dağıtım yapılandırmasındaki SHA-256 özetiyle doğrulandı. Paket dondurulmuş EfficientNet-B0 ve `StandardScaler → LogisticRegression` hattını, `[0, 1, 2]` sınıf sırasıyla içeriyor. Paket metadatası eğitimde A9 test dâhil 3.306 görüntünün kullanıldığını kaydediyor. A9 val üzerindeki üç kontrol yalnızca çıkarım ve açıklama eşdeğerliğini ölçer. Açıklama yöntemi, paketin içindeki gerçek scikit-learn nesnelerine göre seçilir. [Dağıtım yapılandırması](../src/zeytingoz/config.py) · [Paket yükleyici](../src/zeytingoz/inference.py)

Girdi, embedding çıkarımı ve tahminle ortak `load_image()` ve `preprocess()` yolunu kullanır. EXIF yönü uygulanır, görüntü RGB'ye çevrilir, kırpmasız bikübik yöntemle 224 × 224 boyutuna getirilir ve ImageNet istatistikleriyle normalize edilir. Açıklama aynı yüklü EfficientNet-B0 nesnesini değerlendirme modunda kullanır. [Ortak görüntü işleme](../src/zeytingoz/features.py)

## Uygulanan yöntemler

| Paket içeriği | Açıklama |
| --- | --- |
| Çok sınıflı lojistik regresyon | `StandardScaler`, varsa PCA ve doğrusal başlık PyTorch işlemleriyle kurulur. Grad-CAM hedef sınıfın ham `decision_function` skorunu açıklar. |
| Softmax çıkışlı çok sınıflı MLP | Aynı dönüşümler, eğitilmiş ağırlıklar, bias ve MLP'nin gizli aktivasyonları kullanılır. Grad-CAM hedef sınıfın softmax öncesi logitini açıklar. |
| Kalibre edilmiş paket, SVM, RF, k-NN, HGB veya bilinmeyen dönüşüm | Grad-CAM çağrısı desteklenmediğini bildirir. İstenirse `explain_occlusion()` özgün sınıflandırıcının `predict_proba` çıktısı üzerinden ayrı bir örtme analizi yapabilir. |

Grad-CAM hedefi, `forward_features()` sonunda `conv_head` ve `bn2` içindeki SiLU sonrasında kalan son uzamsal aktivasyondur. Aynı omurganın `forward_head()` havuzlaması başlığa bağlanır. Hedef sınıf logitinin bu aktivasyona göre türevi alınır. Kanal ağırlıkları uzamsal ortalama gradyandan, harita ise kanalların ağırlıklı toplamının pozitif kısmından elde edilir. Sadece seçilen aktivasyondan sonraki hesapların gradyan grafiği tutulur. [Standart Grad-CAM yöntemi](https://openaccess.thecvf.com/content_ICCV_2017/papers/Selvaraju_Grad-CAM_Visual_Explanations_ICCV_2017_paper.pdf#page=1)

Sınıf sütunu `config.CLASS_TO_ID` ve `pipeline.classes_` üzerinden bulunur. Sınıf kümesi eksik veya geçersizse işlem durur. Ölçekleyicinin merkezleme ve ölçekleme ayarları, PCA merkezlemesi ve varsa whitening uygulanır. Aynı ileri geçişin havuzlanmış özellikleri üzerinde lojistik regresyon karar skorları, her iki başlığın olasılıkları ve en olası sınıfı scikit-learn ile karşılaştırılır. Skor toleransı `atol=1e-5, rtol=1e-4` değerleridir. Olasılık eşdeğerliği kurulamazsa harita üretilmez. Bu kontrol, farklı olasılık dönüşümü kullanan eski lojistik regresyon paketlerini de kapsar. `CalibratedClassifierCV` şu an desteklenmeyen bir adım olarak ele alınır. Güven eşiği Streamlit'te ayrı bir gösterim koşuludur.

Örtme analizi, hedef sınıfı sabit tutar. Ön işlenmiş girdide 4 × 4 ızgaranın her hücresini, kanal başına ImageNet ortalamasını temsil eden değerle örter. Özgün ve örtülü görüntülerdeki hedef olasılık farkının pozitif kısmını gösterir. Grad-CAM ile uyumlu bir başlık bulunmadığında Streamlit kullanıcı isteğiyle bu yöntemi **Örtme duyarlılığı** adıyla çalıştırır. İkinci maske türüyle karşılaştırma ve örtülü girdilerin OOD denetimi çevrimdışı kabul aşamasına ayrıldı. [Örtme duyarlılığı yöntemi](https://arxiv.org/abs/1311.2901)

İki yöntemin de haritası sonlu değerler açısından denetlenir, pozitif tepesine bölünerek `[0, 1]` aralığına taşınır ve EXIF yönü düzeltilmiş özgün görüntü boyutuna bilineer örneklenir. Sıfır katkılı piksellerde özgün görüntü korunur.

## OOD ve Streamlit

İki açıklama işlevi de açık bir `is_ood=False` kararı gerektirir. Streamlit, `Predictor.predict()` sonucundan upstream OOD kararını alır. Ret durumunda mevcut uyarıyı ve OOD skorunu gösterir. OOD kararı alınamadığında yeniden deneme uyarısı gösterir. Her iki durumda da açıklama hesabı, ısı haritası ve bakım önerisi atlanır. Kabul edilen görüntüde güven eşiğine ulaşıldığında açıklama düğmesi ve bakım kartı görünür. [Streamlit kodu](../app/streamlit_app.py) · [Streamlit sentetik testleri](../tests/test_streamlit_app.py)

## Geliştirme paketi kontrolü

Her sınıftan bir A9 val görüntüsüyle üç teknik kontrol yapıldı. Üçü de kayıtlı OOD eşiğinden geçti. Ortak ön işleme ve omurga embedding’leri, karar skorları, olasılıklar ve tahminler üretim hattıyla eşleşti. En büyük mutlak karar skoru farkı `4.77e-6`, olasılık farkı `1.79e-7` oldu. Üç Grad-CAM haritası sonlu, değişken, `[0, 1]` aralığında ve EXIF yönü düzeltilmiş kaynak boyutundaydı. Bu adımda yalnızca A9 val görüntüleri kullanıldı.

## Nihai paketle kabul

1. Paketin gerçek sınıflandırıcısını, sınıf sırasını, dönüşümlerini, kalibrasyonunu ve omurga ağırlıklarını doğrula. Paket desteklenen iki başlıktan biriyse sabit A9 val örneklerinde embedding, skor, olasılık, tahmin ve sonlu gradyan eşdeğerliğini denetle. Farklı veya kalibre edilmiş bir başlık için eşdeğerliği gösterilmiş bir uyarlayıcı ekle ya da ayrı örtme yöntemini değerlendir.
2. Nihai paketle, yüksek güvenli bir OOD örneğinde açıklama çağrısının, haritanın ve bakım önerisinin atlandığını doğrula. Kabul edilen bir görüntüde kullanıcı isteğiyle tek bir harita oluşturulduğunu kontrol et.
3. Önce A9 val üzerinde doğru ve yanlış tahminleri, yaprak ve arka plan bölgelerini değerlendir. Örtme analizi seçilirse maske türüne duyarlılığı ölç. Nihai model sabitlenince ayrı değerlendirme kapsamında holdout hata örneklerini incele. Haritalar düşük çözünürlüklü model duyarlılığı gösterir. Lezyon sınırı yorumu için uzman incelemesi gerekir. [Arka plan denetimi](report_sections/02_veri_analizi_ve_on_isleme.md#embedding-uzayında-aykırı-değerler-a7)
