# 3.2 Hiperparametre arama yöntemlerinin karşılaştırılması (B3)

Grid, Random ve Optuna TPE (Bayes) aramalarının 1.210 denemesi doğrulandı. Deterministik aramalarda beklenen parametre ve deneme kimlikleri, Bayes’te CSV ile SQLite kayıtları eşleşti. Üç yöntemin manifesti ve etkin train girdisi `de364cd7b05bd9662e107a825b022b2e4a35f3d3d353a91210d095b18113d330` bilimsel özetini verdi. Bütün skorlar resmî A9 train’in 2.313 görüntüsü, 2.125 grubu ve 1.280 boyutlu EfficientNet-B0 embedding’leri üzerinde hesaplanan beş gruplu kata dayanır. Arama seed’leri denenen noktaları değiştirir. Dış CV bölme seed’i ve model seed’i tüm denemelerde 42’dir. [Ortak HPO protokolü](../hpo_protocol.md) · [Doğrulama ve girdi özetleri](../../results/g10/analysis_provenance.json)

Model başına **bir arama koşusunun** bütçesi üç yöntemde ortaktır. Grid’in 42 seed’li tek koşusu kayıtlı deterministik deneme sırasını izler. Random ve Bayes için 42–46 arama seed’lerinin her biri aynı bütçeye sahiptir. Aşağıdaki Random ve Bayes hücreleri beş koşunun bütçe sonu en iyi skorunun ortalaması ve popülasyon standart sapmasını (SS, `ddof=0`) verir. Grid hücreleri tek koşunun sonucudur. Deney genelinde Grid 110, Random ve Bayes ayrı ayrı 550 deneme içerir.

| Model | Koşu başına bütçe | Grid | Random ort. ± SS | Bayes ort. ± SS |
| --- | ---: | ---: | ---: | ---: |
| Lojistik regresyon | 12 | 0,958232 | 0,958314 ± 0,000208 | 0,958544 ± 0,000339 |
| SVM (RBF) | 20 | 0,955886 | 0,957953 ± 0,000556 | 0,958193 ± 0,000348 |
| Random forest | 12 | 0,920657 | 0,919880 ± 0,001069 | 0,920658 ± 0,000780 |
| k-NN | 24 | 0,906483 | 0,906483 ± 0,000000 | 0,907931 ± 0,002898 |
| HistGradientBoosting | 24 | 0,929545 | 0,928016 ± 0,000678 | 0,929144 ± 0,000792 |
| MLP | 18 | 0,960295 | 0,958252 ± 0,000988 | 0,959123 ± 0,001981 |

![Altı model için eşit bütçede best-so-far macro-F1 eğrileri](../../results/figures/g10/hpo_best_so_far.png)

Her çizgi, deneme ilerledikçe erişilen en yüksek kat-ortalama macro-F1’i gösterir. Random ve Bayes çizgilerinin çevresindeki bant beş arama koşusunun ortalaması çevresinde ±1 SS’dir. Grafikte bantlar skorun [0, 1] aralığına kırpılmıştır. Grid çizgisinin başlangıcı sabit parametre sırasına duyarlıdır. Örneğin lojistik regresyonda Grid 0,729322 ile başladı ve 0,958232’ye ulaştı (+22,8910 yüzde puan). Aynı modelde Random ve Bayes için ilk denemeden bütçe sonu en iyi skora ortalama artış sırasıyla +1,2740 ve +1,3742 yüzde puan oldu. İyileşme, başlangıç noktasına ve sıraya bağlı bir arama özelliğidir. İlk ve son tekil deneme skorları, aralarındaki fark, ulaşılan en iyi skor, ilk ulaşıldığı deneme sırası, parametreler ve süreler seed CSV’sinde bulunur. [Eğri noktaları](../../results/g10/hpo_best_so_far.csv) · [Yöntem özeti](../../results/g10/hpo_method_summary.csv) · [Seed bazında sonuçlar](../../results/g10/hpo_seed_summary.csv)

## Yöntem başına tekil en iyi deneme

Aşağıda her yöntem ve model için bütün mevcut seed’ler arasındaki maksimum gösterilir. Bu istatistik, Random ve Bayes’in beş koşusu arasından en iyi sonucu alır. Parametre karşılaştırması tam hassasiyetli macro-F1 ile yapıldı. Eşitlikte küçük arama seed’i ve sonra küçük sıfır tabanlı deneme numarası kullanıldı. [En iyi 18 konfigürasyon ve kat metrikleri](../../results/g10/hpo_method_best.csv)

| Model | Grid | Random | Bayes |
| --- | ---: | ---: | ---: |
| Lojistik regresyon | 0,958232 | 0,958639 | 0,959022 |
| SVM (RBF) | 0,955886 | 0,958395 | 0,958876 |
| Random forest | 0,920657 | 0,921625 | 0,921689 |
| k-NN | 0,906483 | 0,906483 | 0,913727 |
| HistGradientBoosting | 0,929545 | 0,928790 | 0,929759 |
| MLP | 0,960295 | 0,959862 | 0,960935 |

- **k-NN.** Bayes seed 45, sıfır tabanlı deneme 1’de `n_neighbors=4`, `metric="cosine"`, `weights="distance"` ile 0,913727’ye ulaştı. En iyi Grid ve Random skorlarına fark +0,7244 yüzde puandır. Grid’in komşu seviyeleri 1, 2, 5, 10, 23 ve 50 olduğu için bu konfigürasyon 24 Grid noktasının dışındadır. Bayes’in diğer dört seed’i Random ile aynı bütçe sonu skorunu verdi. [Grid uzayı](../../src/zeytingoz/search_spaces.py) · [Eşleşmiş seed skorları](../../results/g10/wilcoxon_pairs.csv)
- **SVM.** Grid’e göre Random maksimumu +0,2509, Bayes maksimumu +0,2991 yüzde puan yüksektir. Bayes maksimumu Random maksimumunu +0,0481 yüzde puan aşarken beş seed’in ortalama farkı +0,0240 yüzde puandır. [Yöntem maksimumları](../../results/g10/hpo_method_best.csv) · [İstatistiksel karşılaştırma](06_istatistiksel_karsilastirmalar.md)
- **MLP ve lojistik regresyon.** Her iki modelin en yüksek skoru Bayes’ten geldi. MLP’nin maksimumu lojistik regresyondan +0,1913 yüzde puan yüksektir. Aynı Windows Bayes ortamında söz konusu iki denemenin toplam kat fit süreleri 170,656 sn ve 2,525 sn, deneme duvar süreleri 98,735 sn ve 1,637 sn idi. Bu gözlem iki konfigürasyonun pratik maliyet farkını gösterir. Skor farkının belirsizliği eşleşmiş ek CV’de ayrıca incelendi. [Model ve süre tablosu](05_model_karsilastirmasi.md) · [İstatistiksel karşılaştırma](06_istatistiksel_karsilastirmalar.md)

## Süre ve donanım

`fit_seconds` bir denemedeki kat fit sürelerinin toplamıdır. `wall_seconds` aynı denemenin uçtan uca CV süresidir. Oturum süreleri başlatıcı veya çalıştırma kaydından gelir. Paralel katlar nedeniyle toplanan fit süresi, oturumun geçen süresinden uzun olabilir.

| Yöntem | Deneme wall toplamı (sn) | Kat fit toplamı (sn) | Oturum kaydı |
| --- | ---: | ---: | --- |
| Grid | 2.940,923 | 5.001,736 | 1. oturum 214,360 sn, 2. oturumun bitiş kaydı eksik, 3. oturum 2.600,387 sn |
| Random | 14.325,769 | 24.260,421 | 7.910,068 + 6.449,549 = 14.359,617 sn |
| Bayes | 17.800,903 | 30.099,261 | `4d04749` commit kaydında yaklaşık 297,7 dk |

Grid’in ikinci oturumu 21 geçerli denemeyle başladı. Sonraki başlangıç kontrolünde 29 deneme bulundu. Oturumun toplam süresi için bir kapanış kaydı yoktur. Grid ve Random, Intel i7-9750H üzerinde WSL2/Linux ve Python 3.12.3 ile, Bayes ise 16 mantıksal çekirdekli AMD CPU üzerinde Windows 11 ve Python 3.12.0 ile çalıştı. Üçü de iki dış kat işi ve bir yerel iş parçacığı yapılandırması kullandı. WSL ortam hash’lerindeki farklar kayıtlı RAM ölçümü ve `git.dirty` alanından gelir. İlk Grid kaydı temiz, sonraki WSL kayıtları kirli olarak işaretlidir. Bilimsel hash tüm oturumlarda aynıdır. Farklı donanım, işletim sistemi, süreç kesintileri ve bulunan konfigürasyonlar süreleri etkileyebildiğinden, sürelerden algoritmik hız sıralaması çıkarılamaz. [Oturum kayıtları](../../results/g10/hpo_sessions.csv) · [Grid ortamları](../../results/hpo/grid/environment.json) · [Random ortamları](../../results/hpo/random/environment.json) · [Bayes ortamı](../../results/hpo/bayes/environment.json)
