# Ön İşleme Pipeline'ı (ödev maddesi 2.2)

![Ön işleme akışı](preprocessing_pipeline.png)

Ön işleme iki katmanlıdır. Birinci katman veri setine **bir kez** uygulanır ve
sonuçları `data/processed/` altına yazılır. İkinci katman her modelin içindeki
scikit-learn `Pipeline`'ıdır ve **her CV katında yeniden, yalnızca o katın eğitim
kısmına** fit edilir. Bu ayrım veri sızıntısını önler.

## 1. Bir kez yapılanlar

| Adım | Ne yapılıyor | Neden | Kod |
|---|---|---|---|
| Kopya temizliği | Dosyaların md5 özeti alınır; aynı içerik tek satıra indirilir (3.400 → 3.306). | 94 fazladan kopya var, 24'ü hem orijinal train hem test'te. Silinmezse test skoru şişer. | `scripts/prepare_data.py` |
| Eksik / bozuk veri kontrolü | Açılamayan, etiketi anlaşılamayan dosyalar raporlanır. | Görüntü verisinde "eksik değer"in karşılığı. Sonuç: 0 bozuk, 0 etiketsiz; doldurma gerekmedi. | `scripts/prepare_data.py` |
| Etiket kodlama (kategorik → sayısal) | `healthy=0`, `aculus_olearius=1`, `peacock_spot=2` | Modeller sayısal hedef ister. Sıra `config.CLASSES` ile sabit. | `src/zeytingoz/config.py` |
| EXIF yön düzeltme | Telefon fotoğraflarının yön bilgisi uygulanır, RGB'ye çevrilir. | Aksi hâlde bazı yapraklar yan dönük girer. | `scripts/extract_embeddings.py` |
| Yeniden boyutlandırma | 224×224, bicubic, **kırpmadan**. | Ağın beklediği giriş boyutu; kırpma yaprağın kenarındaki lekeleri kesebilir. | aynı |
| Normalizasyon | ImageNet ortalaması / standart sapmasıyla kanal bazlı. | Ön eğitimli ağ bu ölçekte eğitildi. | aynı |
| Öznitelik çıkarma | Dondurulmuş EfficientNet-B0'ın global havuzlama çıktısı (1280 boyut). | 3.306 görüntü bir CNN'i sıfırdan eğitmeye yetmez; transfer öğrenme. | aynı |
| Yakın kopya grupları | Kosinüs benzerliği > 0,95 olan embedding'ler aynı `group_id`'yi alır (240 grup, 511 görüntü). | Aynı yaprağın art arda çekilmiş fotoğrafları farklı bölmelere düşmemeli. | aynı |
| Bölme | `StratifiedGroupKFold` ile %70 / %15 / %15, `group_id`'ye göre. | Sınıf oranları korunur, gruplar bölünmez. | `scripts/make_splits.py` (Ömer) |

## 2. Her model içinde (Pipeline)

| Adım | Ne yapılıyor | Neden |
|---|---|---|
| `StandardScaler` | Her embedding boyutu ortalama 0, varyans 1 olur. | SVM, k-NN, LR ve MLP ölçeğe duyarlıdır. Ölçekleyici Pipeline içinde olduğu için her CV katında yalnızca eğitim kısmının istatistikleriyle fit edilir. |
| `PCA` (yalnızca HistGradientBoosting) | 32 / 64 / 128 / 256 bileşen; sayı bir hiperparametre. | 1280 boyutta ağaç kurmak yavaş (eğitim başına ~15 sn). 128 bileşen varyansın %74'ünü tutuyor; süre 8 kat düşüyor, skor düşmüyor. |

## 3. Sınıf dengesizliği

Tekil görüntülerde halkalı leke 1.458, sağlıklı 972, Aculus 876 (oran ≈ 1,66).
Hafif bir dengesizlik olduğu için:
- bölmeler ve CV katları stratified,
- ana metrik **macro-F1** (her sınıfa eşit ağırlık),
- Lojistik Regresyon'da `class_weight="balanced"` bir hiperparametre seçeneği.

Sentetik örnekleme (SMOTE vb.) kullanılmadı: dengesizlik hafif, ve embedding
uzayında sentetik nokta üretmek yakın kopya gruplarını bozabilir.

## 4. Görselleştirmeler

`python scripts/visualize_embeddings.py` → `results/figures/`

| Grafik | Ne gösteriyor |
|---|---|
| `pca_explained_variance.png` | 32 bileşen varyansın %53'ünü, 64 → %63, 128 → %74, 256 → %85'ini açıklıyor. Bilgi tek birkaç yöne yığılmamış; tam 1280 boyutu kullanmak mantıklı. |
| `embedding_pca_2d.png` | İlk iki bileşen toplam varyansın yalnızca %12,7'si; sınıflar burada iç içe. Doğrusal 2B izdüşüm yetmez. |
| `embedding_tsne_2d.png` | Doğrusal olmayan haritada üç sınıf belirgin bölgelere ayrılıyor; embedding'ler ayırt edici. Ana kütleden kopuk iki küçük küme var (aşağıya bakın). |

### Bulgu: arka plan kısayolu riski

t-SNE haritasındaki iki küçük kümeyi DBSCAN ile ayırıp görüntülerine baktık:

| Küme | Görüntü | Arka plan | Sınıf dağılımı |
|---|---|---|---|
| Ana kütle | 2.652 | beyaz / açık gri kâğıt | üç sınıf karışık |
| Küçük küme A | 206 | **ahşap masa** | **187 sağlıklı (%91)**, 13 halkalı leke, 6 Aculus |
| Küçük küme B | 196 | koyu kenarlı, gölgeli gri zemin | 134 halkalı leke, 35 sağlıklı, 27 Aculus |

Embedding'i en çok etkileyen şey yaprak değil **arka plan**. Ahşap zeminde
neredeyse yalnızca sağlıklı yaprak çekildiği için model "ahşap zemin = sağlıklı"
kısayolunu öğrenebilir. Sonuçları:
- Bu, arka plana göre gruplanmış bir **sızıntı değil**, ama genellemeyi zayıflatan bir **karıştırıcı (confounder)**.
- **Grad-CAM** ile modelin yaprağa mı zemine mi baktığı kontrol edilmeli.
- **Hata analizinde** arka plana göre ayrı başarı raporlanmalı.
- **Saha testinde** farklı zeminlerde çekilmiş fotoğraflar bu riski doğrudan ölçer.
- Uygulamada kullanıcıya "yaprağı düz, açık renkli bir zemine koyun" yönergesi verilmeli.
