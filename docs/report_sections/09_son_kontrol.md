# Son Kontrol

Bu bölüm, sonuçların güvenilirliğini üç soruyla denetler: Test seti bir kez mi kullanıldı? Sızıntıya karşı hangi önlemler alındı? HPO sonuçları yeniden üretilebiliyor mu? Bu kontrol sırasında **test bölmesi yüklenmedi**. [Kontrol betiği](../../scripts/reproduce_trials.py) · [Sonuç JSON'u](../../results/final/reproducibility_check.json)

## Test seti bir kez mi kullanıldı?

Evet. Resmî holdout 16 Aralık 2026 18:40:44'te, `338f2d0` commit'inde bir kez çalıştı. Sonuçları `962b0c8` ile commit'lendi.

| Kanıt | Durum |
| --- | --- |
| `results/holdout_log.csv` | Tek satır. Modu "resmî", durumu "tamamlandı", macro-F1 0,967. Başka resmî ya da yarıda kalmış satır yok |
| Tek kullanım işaret dosyası | `.git/zeytingoz_holdout_used.json` var. Zaman damgası, commit, bölme özeti ve ön kayıt özeti log satırıyla aynı |
| İşaret dosyasının işlevi | Holdout betiği test yüklenmeden önce bu dosyayı atomik olarak (`O_CREAT \| O_EXCL`) oluşturur. Dosya varsa çalışma reddedilir. `--force` seçeneği yoktur. Git ortak dizininde olduğu için bu klonun bütün worktree'lerini kapsar |

Holdout'tan sonra test tahminleri yalnızca keşifsel hata analizinde **okundu**; model, eşik ve metrikler değişmedi. [Hata analizi](08_hata_analizi.md)

**Sınırlılık:** İşaret dosyası yalnızca bu klonu korur. Başka bir klonda betik yeniden çalıştırılabilir; buna karşı güvence ön kayıt ve commit geçmişidir. Arayüz için hazırlanan geliştirme paketi (`model-dev`), test dahil bütün görüntülerle eğitilmişti. Bu paketle hiçbir test metriği raporlanmadı ve uygulama artık onu varsayılan olarak yüklemiyor. [Dev model denetimi](../dev_model_holdout_audit.md)

## Sızıntı önlemleri

- **Kopyalar.** 3.400 dosya MD5 ile 3.306 tekil görüntüye indirildi. 94 birebir kopya çıkarıldı; bunların 24'ü özgün veri setinde train ile test arasındaydı.
- **Gruplu bölme.** Kosinüs benzerliği 0,95'in üstündeki yakın kopyalar aynı `group_id` altında toplandı. A9 bölmesi grupları bölmez: 3.034 grubun hiçbiri birden fazla bölmede yer almaz (bu kontrolde yeniden doğrulandı). Bütün CV'ler `StratifiedGroupKFold` ile `groups=group_id` kullanır. Holdout güven aralıkları da grup düzeyinde bootstrap ile hesaplandı.
- **`forbid_splits`.** Bölme yükleyicisi, yasaklanan bölmeyi istemeye kalkan her çağrıyı `PermissionError` ile durdurur. Bütün embedding'leri birden yükleyen fonksiyon da bu blokta kullanılamaz. HPO, öğrenme eğrileri ve bu kontrol `forbid_splits("val", "test")` içinde çalışır. Kalibrasyon, çekimserlik eşiği, OOD eşiği ve fine-tune karşılaştırması `forbid_splits("test")` içinde çalışır. Holdout betiği kuru çalıştırmada (`--dry-run`) test satırlarına hiç dokunmaz; testler bunu denetler.
- **Ön işlemenin fit'i.** `StandardScaler`, PCA ve SVM kalibrasyonu Pipeline içindedir ve her katta yalnızca o katın eğitim verisinde fit edilir.
- **Ön kayıt.** Final model, parametreleri, A9 bölmesi, 0,57 ve 0,3076 eşikleri ve raporlanacak metrikler test açılmadan `078b677` ile sabitlendi. Güvenlik düzeltmeleri, bunlardan hiçbirini değiştirmeyen bir ön kayıt değişikliğiyle (`02921bd`) eklendi. Holdout betiği veri ve kod dosyalarının SHA-256 özetlerini ön kayıtla karşılaştırır, uyuşmazlıkta çalışmaz. [Ön kayıt](../holdout_preregistration.md) · [Değişiklik 1](../holdout_preregistration_amendment.md)
- **Şeffaflık notu.** Ön kayıt incelemesi sırasında yapılan bir metin aramasında, test bölmesine ait bazı etiketli index satırları ekranda göründü. Bu bilgi hiçbir kararda kullanılmadı; bütün kararlar o incelemeden önce sabitlenmişti.

## Yeniden üretilebilirlik

Grid, Random ve Bayes sonuç CSV'lerinden 6 deneme seçildi: her yöntemden 2, altısının modeli birbirinden farklı. Seçim, seed 42 ile tohumlanmış rastgele sayı üretecinden yapıldı. Her deneme aynı parametrelerle, aramadakiyle aynı 5 gruplu katta ve aynı model seed'iyle (42) yeniden koşturuldu. Yalnızca train bölmesi (2.313 görüntü) yüklendi. Tolerans 1e-9'dur.

| Yöntem | Model | Arama seed'i | Deneme | Özgün ortam | CSV macro-F1 | Yeniden macro-F1 | \|Fark\| |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: |
| Grid | MLP | 42 | 1 | Linux (WSL), Intel | 0,960295271368 | 0,960295271368 | 0 |
| Grid | Lojistik regresyon | 42 | 8 | Linux (WSL), Intel | 0,955036753798 | 0,955036753798 | 0 |
| Random | SVM (RBF) | 43 | 0 | Linux (WSL), Intel | 0,951559652240 | 0,951559652240 | 0 |
| Random | Random forest | 42 | 5 | Linux (WSL), Intel | 0,915706396182 | 0,915706396182 | 0 |
| Bayes | k-NN | 44 | 15 | Windows, AMD | 0,906482620162 | 0,906482620162 | 0 |
| Bayes | HistGradientBoosting | 46 | 21 | Windows, AMD | 0,927559986299 | 0,927559986299 | 0 |

6 denemenin 6'sı tolerans içinde. Fark yalnızca macro-F1'de değil, CSV'deki 7 metriğin ortalamasının hepsinde ve kat bazında macro-F1 listesinde de sıfırdır. Yeniden koşum Windows / AMD / Python 3.12.0 ortamında yapıldı. Grid ve Random denemeleri başka bir işletim sistemi ve işlemcide (WSL Linux, Intel, Python 3.12.3) üretilmişti; bu ortam farkına rağmen sonuçlar birebir aynı çıktı. Bunu sağlayan, sabit katlar, sabit model seed'i ve yerel kütüphanelerin tek iş parçacığıyla (`threadpool_limits(1)`) çalıştırılmasıdır. [Satır bazında sonuçlar](../../results/final/reproducibility_check.csv)

```bash
python scripts/reproduce_trials.py
```

Betik, bütün denemeler tolerans içindeyse ve holdout tek kullanım kontrolü geçerse 0 ile çıkar.
