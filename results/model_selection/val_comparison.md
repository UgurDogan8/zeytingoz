# Val karşılaştırması

## Genel metrikler (val)

| Model | Model seed'i | Doğruluk | Kesinlik | Duyarlılık | Özgüllük | Macro-F1 | Ağırlıklı F1 | ROC-AUC |
|---|---|---|---|---|---|---|---|---|
| MLP (dondurulmuş) | 42 | 0.9577 | 0.9589 | 0.9579 | 0.9778 | 0.9582 | 0.9577 | 0.9953 |
| Lojistik Regresyon (dondurulmuş) | 42 | 0.9556 | 0.9559 | 0.9572 | 0.9770 | 0.9563 | 0.9556 | 0.9961 |
| SVM (RBF) (dondurulmuş) | 42 | 0.9536 | 0.9538 | 0.9556 | 0.9762 | 0.9543 | 0.9537 | 0.9936 |
| EfficientNet-B0 fine-tune effb0_u2 | 42 43 44 | 0.9274 ± 0.0029 | 0.9304 ± 0.0037 | 0.9245 ± 0.0031 | 0.9617 ± 0.0013 | 0.9267 ± 0.0034 | 0.9274 ± 0.0028 | 0.9908 ± 0.0018 |

## Sınıf bazlı duyarlılık ve özgüllük (val)

| Model | Sağlıklı duyarlılık | Sağlıklı özgüllük | Aculus olearius duyarlılık | Aculus olearius özgüllük | Halkalı leke duyarlılık | Halkalı leke özgüllük |
|---|---|---|---|---|---|---|
| MLP (dondurulmuş) | 0.9724 | 0.9715 | 0.9470 | 0.9945 | 0.9543 | 0.9675 |
| Lojistik Regresyon (dondurulmuş) | 0.9793 | 0.9744 | 0.9470 | 0.9890 | 0.9452 | 0.9675 |
| SVM (RBF) (dondurulmuş) | 0.9793 | 0.9658 | 0.9470 | 0.9918 | 0.9406 | 0.9711 |
| EfficientNet-B0 fine-tune effb0_u2 | 0.9494 ± 0.0142 | 0.9592 ± 0.0082 | 0.8864 ± 0.0107 | 0.9872 ± 0.0013 | 0.9376 ± 0.0043 | 0.9386 ± 0.0078 |

## Süreler ve kaynak

| Model | Eğitim (sn) | Eğitim donanımı | Çıkarım (ms/görüntü, CPU) | Train-CV macro-F1 | Kaynak | Parametreler |
|---|---|---|---|---|---|---|
| MLP (dondurulmuş) | 27.8 | CPU (bu bilgisayar) | 27.3 | 0.9609 ± 0.0086 | bayes seed 43 deneme 7 | `{"alpha": 0.08965886052007808, "batch_size": 128, "hidden_layer_sizes": "256", "learning_rate_init": 0.00034135350470595576}` |
| Lojistik Regresyon (dondurulmuş) | 0.7 | CPU (bu bilgisayar) | 27.0 | 0.9590 ± 0.0064 | bayes seed 43 deneme 5 | `{"C": 0.03815823389432584, "class_weight": null}` |
| SVM (RBF) (dondurulmuş) | 3.1 | CPU (bu bilgisayar) | 28.3 | 0.9589 ± 0.0100 | bayes seed 42 deneme 19 | `{"C": 6.273628095079959, "gamma": 0.0005341244105121033}` |
| EfficientNet-B0 fine-tune effb0_u2 | 212.7 ± 30.9 | cuda (epoch süreleri toplamı) | 24.9 ± 0.3 | — | finetune.py --run-name effb0_u2 | `{"batch_size": 32, "class_weight": "none", "epochs": 15, "lr_backbone": 0.0001, "lr_head": 0.001, "patience": 3, "pretrained": true, "subset": 0, "unfreeze_blocks": 2, "weight_decay": 0.0001}` |

Çıkarım: AMD64 Family 25 Model 68 Stepping 1, AuthenticAMD, 8 iş parçacığı, batch 1, uçtan uca (dosya açma + ön işleme + ağ), 5 ısınma sonrası 50 val görüntüsünün medyanı.
std: seed'ler üzerinden (ddof=0); tek ölçümlü satırlarda yok. Test bölmesi hiçbir adımda yüklenmedi.
