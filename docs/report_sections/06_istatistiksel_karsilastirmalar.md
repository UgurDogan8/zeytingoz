# 5.1 Eşleşmiş istatistiksel karşılaştırmalar (B3 ve B5)

## Random ve Bayes için Wilcoxon işaretli sıralar testi

Her model için aynı beş arama seed’inin, o modele verilen ortak bütçe sonundaki en iyi macro-F1 skorları eşleştirildi. Fark `Bayes − Random` yönündedir. Grid tek koşu olarak betimsel karşılaştırmada yer alır. Farklar sıra hesabından önce 12 ondalığa yuvarlandı. Sıfırlar Wilcox kuralıyla çıkarıldı. Aynı mutlak farklar ortalama sıra alır. Bu veride sıfır dışı mutlak fark bağı yoktu. k-NN’de dört sıfır fark vardı. İki taraflı p-değeri, sıfır dışı farkların tüm `2^n` işaret atamalarından gözlenen `min(W+, W−)` kadar veya daha uç olanların oranıdır. Sonuçlar SciPy ile doğrulandı. Beş fark bulunan modellerde tam işaret permütasyonu, tek sıfır dışı fark bulunan k-NN’de SciPy’nin exact hesabı kullanıldı. Altı model için Holm düzeltmesi uygulandı. [SciPy Wilcoxon belgeleri](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.wilcoxon.html) · [Eşleşmiş 30 skor](../../results/g10/wilcoxon_pairs.csv) · [Test CSV’si](../../results/g10/wilcoxon.csv)

| Model | Sıfır fark | W | Medyan fark (yüzde puan) | Rank-biserial korelasyon | Ham p | Holm p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Lojistik regresyon | 0 | 2 | +0,0075 | +0,7333 | 0,1875 | 0,9375 |
| SVM (RBF) | 0 | 5 | +0,0027 | +0,3333 | 0,6250 | 1,0000 |
| Random forest | 0 | 4 | +0,1439 | +0,4667 | 0,4375 | 1,0000 |
| k-NN | 4 | 0 | 0,0000 | +1,0000 | 1,0000 | 1,0000 |
| HistGradientBoosting | 0 | 0 | +0,0969 | +1,0000 | 0,0625 | 0,3750 |
| MLP | 0 | 4 | +0,1073 | +0,4667 | 0,4375 | 1,0000 | 1,0000 |

Rank-biserial korelasyon `(W+ − W−) / (W+ + W−)` olarak hesaplandı. k-NN için +1,0000 değeri yalnızca tek sıfır dışı eşleşmenin yönünü yansıtır. Beş sıfır dışı farkta iki taraflı en küçük ham exact p-değeri `2 / 2^5 = 0,0625` olduğundan, %5 düzeyinde tek modelde dahi anlamlılık elde etmek mümkün değildir. HGB beş seed’de de pozitif fark verdi, ancak Holm p-değeri 0,3750 oldu. Beş seed aynı veri ve dış CV katları üzerinde arama değişkenliğini örnekler. Sayılar bağımsız veri tekrarları veya yöntem eşdeğerliği için kanıt sağlamaz.

## MLP ve lojistik regresyon için Nadeau–Bengio düzeltmesi

HPO arama seed’leri aynı beş dış katı ve 42 model seed’ini kullandı. Bu nedenle HPO satırlarındaki kat skorları birleştirilerek bağımsız tekrar sayısı artırılamaz. Yeni skorlar üretilmeden önce, tam hassasiyetli HPO macro-F1’i en yüksek iki adayın seçileceği ve `MLP − lojistik regresyon` yönünde tek bir çiftin inceleneceği `c9b3dc9` commit’inde kaydedildi. İki konfigürasyon da Bayes seed 43’ten geldi. MLP sıfır tabanlı deneme 7 (`hidden_layer_sizes="256"`), lojistik regresyon deneme 5 (`C=0.03815823389432584`) idi. Tam parametreler ve eşitlik kuralı planda yer alır. [Önceden kaydedilen plan](../../results/g10/cv_plan.json)

Resmî A9 train üzerinde 43–47 bölme seed’leriyle beşer kat `StratifiedGroupKFold` kullanıldı. Model seed’i 42’de sabit tutuldu. İki model her tekrarda aynı fit ve doğrulama indekslerini kullandı. Doğrulama üyelikleri satır sırasındaki indekslerin SHA-256 özetiyle kaydedildi. Dış gruplar her katta ayrı kaldı. Model pipeline’larının ölçekleyicileri yalnızca ilgili dış katın fit satırlarına uyarlandı. Sabit konfigürasyonlu B4 SVM ölçümü ortak üç katlı iç grup kalibrasyonunu korudu. [Kat skorları ve üyelik özetleri](../../results/g10/fixed_cv_folds.csv) · [Eşleşmiş kat farkları](../../results/g10/b5_paired_folds.csv)

Her katta fark `d_i = F1(MLP)_i − F1(logreg)_i` olarak alındı. `N = 5 × 5 = 25`, `s_d²` bu farkların örneklem varyansı ve `r` 25 gerçekleşen kat için `n_doğrulama / n_fit` oranlarının aritmetik ortalamasıdır. Nadeau–Bengio tipi düzeltmede `SE = sqrt((1/N + r) × s_d²)` ve `t = ortalama(d) / SE` kullanıldı. İki taraflı p-değeri ve %95 düzeltilmiş aralık, `df = N − 1 = 24` olan t dağılımından hesaplandı. Tek önceden kaydedilmiş B5 çifti için Holm düzeltmesi p’yi değiştirmez. [Nadeau ve Bengio (2003)](https://mlanthology.org/mlj/2003/nadeau2003mlj-inference/) · [Tekrarlı k-kat düzeltmesinin uygulaması](https://cran.case.edu/web/packages/correctR/vignettes/correctR.html)

| Model çifti | Eşleşme | MLP ort. | Lojistik regresyon ort. | Fark (yüzde puan) | Düzeltilmiş %95 aralık (yüzde puan) | t (24 sd) | p = Holm p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MLP − lojistik regresyon | 25 | 0,956079 | 0,955725 | +0,0354 | [−0,6005, +0,6713] | 0,1148 | 0,9095 |

Gerçekleşen doğrulama/fit oranı ortalama 0,25000009, en küçük 0,24959481 ve en büyük 0,25027027’dir. Düzeltme çarpanı 0,29000009, eşleşmiş farkların örneklem SS’si 0,00572124 ve düzeltilmiş standart hata 0,00308098’dir. Küçük gözlenen fark ve iki yönü de kapsayan aralık, bu tasarımda modellerin tahmin performansı arasında kesin bir üstünlük göstermedi. [Düzeltilmiş test ve aralık](../../results/g10/nadeau_bengio.csv)

![MLP ile lojistik regresyonun 25 eşleşmiş kat farkı](../../results/figures/g10/b5_paired_differences.png)

Düzeltme, aynı veri üzerinde örtüşen eğitim kümelerinden kaynaklanan bağımlılığı yaklaşık olarak ele alır. Gruplu katlar, ortak örneklem ve HPO ile bu veri üzerinde yapılmış konfigürasyon seçimi nedeniyle sonuç keşifsel ve seçim sonrasıdır. Düzeltilmiş aralık ve p-değeri, yeni bir veri kümesindeki doğrulayıcı model karşılaştırmasının yerine geçmez.

## Holdout kapsamı

G09I A8 sonucunda gruplu CV macro-F1’i 0,953621 ± 0,002014, grupsuz CV macro-F1’i 0,960393 ± 0,003230 idi. Grupsuz eksi gruplu fark +0,006772 ve ortak grup içeren kat sayıları sırasıyla 0/25 ve 25/25’ti. Kat üyelikleri de değiştiği için bu farkın grup kesişiminden kaynaklanan payı belirlenemedi. [G09I A8 teslimi](https://github.com/UgurDogan8/zeytingoz/pull/5)

Dev modelin eğitimine 497 resmî A9 test üyesi dahil 3.306 görüntü girdi. G09I kayıt denetiminde dev model tahminlerinin HPO, aday seçimi veya sayısal OOD eşiği hesabına girdi olduğuna dair kanıt bulunamadı. Kayıt dışı karar etkisi belirsiz olduğundan nihai holdout’un bağımsızlığı kesinleşmiş değildir. G10’daki bütün yeni fit, tahmin ve ölçümler A9 train ile sınırlıydı. Nihai aday kararı ortak değerlendirmeye ayrılmıştır. [G09I holdout denetimi](https://github.com/UgurDogan8/zeytingoz/blob/769c057bc7540e1f2297895e4d3c8ed63b7dfd15/docs/dev_model_holdout_audit.md)
