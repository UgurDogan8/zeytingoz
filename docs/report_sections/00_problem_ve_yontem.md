# Problem ve Yöntem

## Problem

ZeytinGöz, tek bir zeytin yaprağı fotoğrafını üç sınıftan birine atayan **üç sınıflı denetimli bir sınıflandırma** problemidir: sağlıklı, *Aculus olearius* (zeytin pasakarı) ve halkalı leke. Her görüntünün etiketi veri setinde vardır. Girdi bir RGB fotoğraf, çıktı üç sınıfın olasılıklarıdır. Sınıflar dengesiz olduğu için (972 / 876 / 1.458 tekil görüntü) ana ölçüt **macro-F1**'dir. Doğruluk, kesinlik, duyarlılık, özgüllük ve ROC-AUC da raporlanır. Ödevin ikinci sorusu, Grid, Random ve Bayes hiperparametre aramalarının **eşit bütçeyle** karşılaştırılmasıdır.

## Neden dondurulmuş EfficientNet-B0 + klasik sınıflandırıcılar?

Her görüntü bir kez, ImageNet'te eğitilmiş ve **dondurulmuş** EfficientNet-B0'dan geçirilir ve 1.280 boyutlu bir embedding'e dönüştürülür. Sınıflandırma bu embedding'ler üzerinde klasik modellerle yapılır.

- **Veri az.** 3.306 tekil görüntüyle bir CNN'i baştan eğitmek aşırı öğrenmeye açıktır. ImageNet öznitelikleri doku ve leke desenlerini zaten ayırt eder; t-SNE haritasında üç sınıf ayrı bölgelerde toplanır. [Ön işleme](../on_isleme.md)
- **HPO karşılaştırması ancak böyle mümkün.** Üç arama yöntemi toplam 1.210 deneme ve 6.050 CV fit'i gerektirdi. Embedding'lerle bir deneme (5 kat) CPU'da medyan 0,4 sn (k-NN) ile 45 sn (RF) arasında sürer. Her denemede bir CNN eğitmek bu bütçeyi olanaksız kılardı.
- **Fine-tune daha iyi değildi.** Val bölmesinde fine-tune edilmiş EfficientNet-B0 macro-F1 0,927 verdi, dondurulmuş omurga + lojistik regresyon 0,956. [Val karşılaştırması](../../results/model_selection/val_comparison.md)
- **Dağıtım basit.** Omurga ve sınıflandırıcı tek bir pakette CPU'da çalışır. Aynı embedding OOD korumasında da kullanılır.

## Aday modeller

Tüm adaylar `StandardScaler` içeren tek bir Pipeline'dır, aynı embedding'leri ve aynı gruplu CV katlarını kullanır. Referans olarak iki dummy sınıflandırıcı (çoğunluk ve tabakalı) eklenmiştir.

| Model | Neden aday | Aranan parametreler |
| --- | --- | --- |
| Lojistik regresyon | Doğrusal temel model. Yüksek boyutlu, iyi ayrışan embedding'lerde güçlü ve iyi kalibre olasılık verir | `C`, `class_weight` |
| SVM (RBF) | Doğrusal olmayan sınırlar için çekirdek yöntemi. Yüksek boyutta ve az örnekte güçlü | `C`, `gamma` |
| Random forest | Ağaç topluluğu. Ölçeklemeye duyarsız, doğrusal olmayan etkileşimleri yakalar | ağaç sayısı, `max_features`, derinlik, yaprak boyutu |
| k-NN | Parametrik olmayan, örnek tabanlı yöntem. Embedding uzayındaki komşuluğun ne kadar bilgi taşıdığını ölçer | `n_neighbors`, ağırlıklandırma, uzaklık (öklid / kosinüs) |
| HistGradientBoosting | Güçlü bir boosting yöntemi. 1.280 boyutta yavaş olduğu için önce PCA uygulanır | öğrenme hızı, yaprak sayısı, L2 düzenlileştirme, `min_samples_leaf`, PCA bileşeni |
| MLP | Küçük bir sinir ağı. Fine-tune'a gitmeden doğrusal olmayan bir baş katman dener | gizli katmanlar, `alpha`, öğrenme hızı, `batch_size` |

## Grid, Random ve Bayes: eşit bütçe tasarımı

- **Ortak uzay ve tek kaynak.** Üç yöntem aynı parametre boyutlarını ve aralıkları kullanır. Grid noktaları ve Random/Bayes uzayı tek dosyadan (`search_spaces.py`) üretilir. [HPO protokolü](../hpo_protocol.md)
- **Eşit bütçe.** Bir modelin Grid nokta sayısı, Random ve Bayes'in o model için her seed'deki deneme sayısıdır: lojistik 12, SVM 20, RF 12, k-NN 24, HGB 24, MLP 18 (toplam 110). Tam çarpımı çok büyük olan RF, HGB ve MLP'de Grid, seed 42 ile seçilmiş dengeli bir kısmi faktöriyel tasarımdır.
- **Tekrar.** Grid deterministiktir ve bir kez koşar (110 deneme). Random ve Bayes (Optuna TPE) 42–46 seed'leriyle beşer kez koşar (her biri 550 deneme). Yöntemler, aynı deneme sayısında ulaşılan en iyi skor ve en iyiye kaç denemede ulaşıldığıyla karşılaştırılır.
- **Aynı amaç fonksiyonu.** Üç yöntem de aynı fonksiyonu çağırır: A9 train bölmesinde `StratifiedGroupKFold` (5 kat, seed 42, `group_id` ile), her denemede aynı katlar ve aynı model seed'i (42). İki deneme arasındaki fark CV gürültüsünden değil, hiperparametreden gelir. Val ve test bölmeleri arama sırasında yüklenemez (`forbid_splits`).
