# Veri seti seçimi

ZeytinGöz, tek bir zeytin yaprağı fotoğrafını üç sınıftan birine atamayı amaçlar. Sınıflar sağlıklı yaprak, *Aculus olearius* zararı ve zeytin halkalı leke hastalığıdır. Zeytin yetiştiriciliğinde belirtilerin erken fark edilmesi, üreticinin zamanında saha incelemesi istemesine yardımcı olabilir. Örneğin halkalı leke, yaprak dökülmesine ve verim azalmasına yol açabilir. Fotoğraf sınıflandırması bu amaçla bir ön değerlendirme olarak ele alınır. [Tarım ve Orman Bakanlığı, zeytin halkalı leke rehberi](https://arastirma.tarimorman.gov.tr/zmmae/Belgeler/Sol%20Menu/Zirai%20M%C3%BCcadele%20Rehberi/Meyve/Hastal%C4%B1k/13.pdf#page=1)

Uğuz ve Uysal’ın veri seti, Denizli’de ilkbahar ve yaz aylarında toplanmış örnekler ile Türkiye’de görülen iki yaprak sorununu ve sağlıklı yaprakları aynı sınıflandırma probleminde bir araya getirir. Kaynak arşivler erişilebilir ve veri seti hakemli bir çalışmada tanımlanmıştır. Bu özellikler, yerel tarım bağlamına uygun ve denetlenebilir bir veri seti sağlar. [Özgün veri arşivleri](https://github.com/sinanuguz/CNN_olive_dataset) · [ISUBÜ veri seti açıklaması](https://ailab.isparta.edu.tr/tr/veri-setleri/veri-setleri-17038s.html) · [Yayıncı kaydı](https://link.springer.com/article/10.1007/s00521-020-05235-5)

| Sınıf | Ham dosya | Tekil görüntü | Tekil pay |
| --- | ---: | ---: | ---: |
| Sağlıklı | 1.050 | 972 | %29,40 |
| *Aculus olearius* | 890 | 876 | %26,50 |
| Halkalı leke | 1.460 | 1.458 | %44,10 |
| **Toplam** | **3.400** | **3.306** | **%100** |

Tekil sayılar, dosya baytları aynı olan 94 fazladan kopyanın tekilleştirilmesiyle elde edilmiştir. Ölçülen görüntüler JPEG ve RGB biçimindedir. EXIF yönü düzeltildikten sonra tekil görüntülerin çözünürlüğü 800 × 600 pikseldir. Ahşap masa, açık ve gölgeli gri zeminler ile değişen yaprak açıları görsel çeşitlilik sağlar. *Aculus olearius* ve sağlıklı örneklerde belirtiler ince görsel farklarla ayrılabilir. Denizli ve iki mevsimle sınırlı örnekleme, sınıfla ilişkili olabilen arka planlar ve aynı yaprağa ait olabilecek yakın çekimler, farklı saha koşullarına genelleme hakkında yapılabilecek çıkarımları sınırlar. Bölgesel hastalık sıklığı ve sayısal ürün kaybı, erişilen kaynaklardan bu örneklem için doğrulanamadı. [Veri denetimi](data_review.md) · [Sınıf dağılımı](../results/data_review/class_distribution.csv)

3.306 görüntü, klasik sınıflandırıcıları aynı özellikler üzerinde karşılaştırmaya elverişli bir başlangıç sağlar. Bu örneklemde uçtan uca bir ağ eğitmenin veri ve hesaplama maliyeti nedeniyle transfer öğrenme seçilmiştir. ImageNet ile ön eğitilmiş EfficientNet-B0 dondurulur ve her görüntü global havuzlamadan gelen 1.280 boyutlu `float32` embedding ile temsil edilir. Önceden öğrenilmiş kenar ve doku özellikleri yeniden kullanılabilir. Aynı sabit temsil, sınıflandırıcı ve hiperparametre aramalarında görüntü özelliklerini her denemede yeniden çıkarmayı önler. Özelliklerin saha görüntülerine ne ölçüde genelleneceği, onaylanan değerlendirme protokolüyle ölçülecektir. [EfficientNet makalesi](https://proceedings.mlr.press/v97/tan19a.html) · [Projenin ön işleme akışı](on_isleme.md)

Uğuz, S. ve Uysal, N. (2021). *Classification of olive leaf diseases using deep convolutional neural networks*. Neural Computing and Applications, 33(9), 4133–4149. [DOI 10.1007/s00521-020-05235-5](https://doi.org/10.1007/s00521-020-05235-5)
