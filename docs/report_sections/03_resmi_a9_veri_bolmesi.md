# 3. Model Seçimi ve Eğitim

## 3.3 Resmî eğitim, doğrulama ve test bölmesi (A9)

A9 bölmesi, 3.306 tekil görüntü ve manuel düzeltmeyi içeren 3.034 `group_id` üzerinden oluşturulmuştur. `StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=42)` görüntüleri grup bütünlüğünü koruyarak ve sınıf oranlarını gözeterek 20 kata ayırır. Sıfır tabanlı 0–2 numaralı katlar test, 3–5 numaralı katlar doğrulama ve 6–19 numaralı katlar eğitim bölmesine atanmıştır. Hedef oran %70 / %15 / %15’tir. [Bölme üreticisi](../../scripts/make_splits.py) · [Resmî bölme](../../data/processed/splits.csv)

| Bölme | Sağlıklı | *Aculus olearius* | Halkalı leke | Görüntü | Pay | Grup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 681 | 612 | 1.020 | 2.313 | %69,96 | 2.125 |
| Val | 145 | 132 | 219 | 496 | %15,00 | 454 |
| Test | 146 | 132 | 219 | 497 | %15,03 | 455 |
| **Toplam** | **972** | **876** | **1.458** | **3.306** | **%100** | **3.034** |

Paylar iki basamağa yuvarlanmıştır. Bölme dosyası `md5,split` sütunlarıyla embedding index’indeki 3.306 görüntünün her birini bir kez içerir. Birden fazla bölmeye düşen MD5 ve `group_id` sayıları sıfırdır. Manuel birleştirmeyle aynı gruba alınan iki görüntü train’de yer alır. Sürümdeki `splits.csv` SHA-256 özeti `bf89975d82fce100525cbfd99e7e783f8f36ffd777199a9538bfc551a5b4cec1`, embedding index’i özeti `24fd66be3fb11c062764851c209db68da7fdec4bd0d5c2b3efcb4a65fd5ad6ee` değeridir. [Onay ve önceki bütünlük denetimi](../data_review.md#a9-protokolü-ve-doğrulama)

Hiperparametre aramaları A9 train içinde beş katlı, sınıf oranlarını gözeten gruplu CV ile yürütülür. A9 val, aday karşılaştırması ve kalibrasyon ile çekimserlik eşiği seçimi için ayrılmıştır. Model ve karar kuralları sabitlendikten sonra resmî test bölmesi, nihai genelleme değerlendirmesinde bir kez kullanılır. [HPO protokolü](../hpo_protocol.md) · [Holdout değerlendirme betiği](../../scripts/evaluate_holdout.py)

Arayüz ve API geliştirme paketinin eğitim kapsamı A9 test üyelerini de içerir. Paket geçmişi ile HPO, OOD ve nihai değerlendirmenin veri akışları G09I denetiminde incelendi. Erişilebilen kayıtlarda resmî A9 holdout metriği bulunmadı. Ekipteki kayıt dışı kullanım belirsiz olduğundan nihai holdout’un karar sürecinden bağımsızlığı koşulludur. [Dev model ve holdout denetimi](../dev_model_holdout_audit.md)
