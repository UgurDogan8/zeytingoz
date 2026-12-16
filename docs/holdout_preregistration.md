> Not: Bu ön kayıt 02921bd ile değiştirildi (--force kaldırıldı, atomik tek kullanım, NaN bootstrap); ayrıntı: docs/holdout_preregistration_amendment.md. Model, bölme, eşikler ve metrikler değişmedi.

# Holdout ön kaydı

**16 Aralık 2026.** Bu belge, A9 test bölmesi açılmadan önce final modeli, sabit eşikleri, raporlanacak her şeyi ve değişmezlik kuralını kayda geçirir. Makine okunur karşılığı [`results/final/preregistration.json`](../results/final/preregistration.json) dosyasıdır. `scripts/evaluate_holdout.py` gerçek bölmede bu dosyayı okur. Aşağıdaki özetlerden biri tutmazsa test çalışmaz. Ön kayıt, değerlendirme kodunu içeren `4eff5cf` commit'inin temiz çalışma ağacında üretildi. Bu belgenin yazıldığı ana kadar test bölmesinin etiketleri, embedding'leri ve tahminleri hiçbir adımda yüklenmedi.

## 1. Final konfigürasyon

| Alan | Değer |
|---|---|
| Model | EfficientNet-B0 (dondurulmuş, ImageNet, timm GitHub release ağırlıkları) + Lojistik Regresyon |
| Kaynak deneme | Bayes (Optuna TPE), arama seed'i 43, deneme 5 (sıfırdan sayım), [`results/g10/cv_plan.json`](../results/g10/cv_plan.json) |
| Hiperparametreler | `C = 0.03815823389432584`, `class_weight = None` |
| Diğer tüm parametreler | `penalty` varsayılan (L2, `l1_ratio = 0.0`), `solver = lbfgs`, `tol = 1e-4`, `max_iter = 5000`, `fit_intercept = True`, `intercept_scaling = 1`, `dual = False`, `warm_start = False`, `random_state = 42` |
| Ön işleme | `StandardScaler(with_mean=True, with_std=True)`, ardından sınıflandırıcı (tek Pipeline). Görüntü: 224 × 224, ImageNet ortalama ve standart sapması, 1.280 boyutlu embedding |
| Kalibrasyon | Yok. Olasılıklar `LogisticRegression.predict_proba` çıktısıdır |
| Seçim kanıtı | Train içi gruplu CV macro-F1 0,9590 ± 0,0064. Val macro-F1 0,9563, doğruluk 0,9556, ROC-AUC 0,9961 ([val karşılaştırması](../results/model_selection/val_comparison.md)) |

## 2. Eğitim ve test

- Model **train + val** (2.313 + 496 = **2.809** görüntü) ile, yukarıdaki parametrelerle bir kez yeniden fit edilir.
- Test: **497** görüntü, tek kullanım. Her kullanım, test yüklenmeden önce [`results/holdout_log.csv`](../results/holdout_log.csv)'ye "başladı" olarak yazılır. Yarıda kalan bir çalıştırma da kullanım sayılır.
- Test ile train+val arasında ortak md5 ve ortak `group_id` yoktur. Script bunu çalıştırmadan önce yeniden denetler.

Çalıştırılacak komut:

```
python scripts/evaluate_holdout.py --model logreg --params '{"C": 0.03815823389432584, "class_weight": null}'
```

## 3. Sabit eşikler

| Eşik | Değer | Nasıl seçildi |
|---|---|---|
| Çekimser kalma | **0,57** | Önceden belirlenen kural: cevap verilen görüntülerde doğruluk ≥ 0,97 olan en düşük güven eşiği. Adaylar 0,40–0,99, adım 0,01. Model yalnızca train'de eğitildi, eşik yalnızca val'de seçildi. Val'de kapsama %97,4 (483 / 496), cevap verilenlerde doğruluk %97,1. [JSON](../results/final/abstention_threshold.json) · [eğri](../results/final/abstention_curve_val.csv) · [grafik](../results/figures/final_coverage_accuracy.png) |
| OOD (dağılım dışı) | **0,30764** (`0.30764320492744446`) | En yakın 10 train embedding'ine ortalama kosinüs uzaklığı. Val skorlarının 99. persentili, skor > eşik ise OOD. [app/ood_threshold.json](../app/ood_threshold.json) |

Güven, en yüksek sınıf olasılığıdır. Güven ≥ eşik ise cevap verilir, altındaysa model çekimser kalır (`inference.is_uncertain` ile aynı yön). Holdout'ta model train+val ile yeniden eğitildiği halde eşik değişmeden uygulanır. OOD skoru, son model ne olursa olsun dondurulmuş embedding ve train referansıyla hesaplanır.

![Kapsama–doğruluk (val)](../results/figures/final_coverage_accuracy.png)

## 4. Dosya özetleri (sha256)

Metin dosyalarında satır sonları LF'ye normalize edilerek hesaplanır. Böylece `git show <commit>:<dosya> | sha256sum` her makinede aynı sonucu verir. `.npy` ham baytlarla hesaplanır.

| Dosya | sha256 |
|---|---|
| `data/processed/embeddings_efficientnet_b0.npy` | `36e3657eaa5201a31232b32d0b4be6122e964bfdba7b394efb52d00c4eeab0b9` |
| `data/processed/embeddings_efficientnet_b0_index.csv` | `24fd66be3fb11c062764851c209db68da7fdec4bd0d5c2b3efcb4a65fd5ad6ee` |
| `data/processed/splits.csv` | `bf89975d82fce100525cbfd99e7e783f8f36ffd777199a9538bfc551a5b4cec1` |
| `app/ood_threshold.json` | `153ce3195456584c7b23ab6d3a37524b8324debb3784582ceba9b6b694966384` |
| `results/final/abstention_threshold.json` | `51107ec74c74591b8e3adde90d5278b32931fabd361b596dc164a39b0a26cce8` |

Değerlendirme kodunun özetleri de JSON'dadır: `scripts/evaluate_holdout.py`, `src/zeytingoz/{holdout, metrics, calibration, models, ood, data}.py`. Bu dosyalardan biri değişirse holdout çalışmaz. Değişiklik gerekiyorsa sapma olarak belgelenir (bkz. 7).

## 5. Raporlanacaklar (hepsi önceden belirlendi)

Tahmin, en yüksek olasılıklı sınıftır (eşiksiz). Çekimser kalma ve OOD ayrı satırlar olarak raporlanır.

1. Doğruluk
2. Makro ve ağırlıklı kesinlik, duyarlılık, F1
3. Sınıf bazlı özgüllük (sağlıklı, Aculus olearius, halkalı leke)
4. ROC-AUC (bire karşı hepsi, makro)
5. Karmaşıklık matrisi (sayı ve satıra göre oran)
6. Sınıf başına ROC eğrileri
7. Seçilen eşikte (0,57) kapsama ve cevap verilenlerde doğruluk
8. Test görüntülerinde OOD yanlış red oranı (gerçek yaprakların OOD diye reddedilme oranı)
9. ECE (15 eşit genişlikte kutu, en yüksek olasılık üzerinden)
10. 1–4 ve 7–9'daki her skaler için **group_id düzeyinde bootstrap %95 güven aralığı**: 1.000 tekrar, seed 42, yüzdelik (percentile) yöntemi. Her tekrarda test grupları iadeli olarak, grup sayısı kadar çekilir. Bir gruptaki tüm görüntüler birlikte seçilir. Tanımsız kalan tekrarlar (ör. örnekte bir sınıfın hiç olmaması) dışarıda bırakılır ve sayıları raporlanır.

Çıktılar: `results/holdout/metrics.json`, `bootstrap_ci.csv`, `confusion_matrix.png`, `roc_curves.png`, `test_predictions.csv` ve `results/holdout_log.csv`. Sınıf bazlı kesinlik, duyarlılık ve F1 tablosu betimsel olarak, güven aralığı olmadan eklenir.

## 6. Kural

Holdout sonucu ne çıkarsa çıksın model, hiperparametreler, çekimser kalma eşiği, OOD eşiği ve ön işleme **değiştirilmez**. Sonuçlar olduğu gibi raporlanır. Holdout'tan sonra yapılan her ek analiz (hata analizi, Grad-CAM, arka plana göre kırılım vb.) "ön kayıt dışı (keşifsel)" olarak etiketlenir. Test bölmesi başka bir model ya da eşik seçmek için kullanılmaz.

## 7. Sapma

Ön kayıttan sapma gerekirse (ör. değerlendirme kodunda hata), sapma ve gerekçesi rapora yazılır. Eski ön kayıt silinmez. Yeni ön kayıt `write_preregistration.py --force` ile ayrı bir commit'te üretilir.

## 8. Veri kararları

- 3.306 tekil görüntünün tamamı tutuldu. Hiçbir görüntü çıkarılmadı.
- Etiket gürültüsü şüphesi olan 4 görüntünün (1402 ve 1405 grupları, hepsi train'de) arşiv etiketi korundu ([veri incelemesi](data_review.md)).
- 1744 ve 1745 gruplarının birleştirilmesi A9 bölmesinde uygulanmış durumda ([`data/manual_group_merges.csv`](../data/manual_group_merges.csv)).
