# Holdout ön kaydı — Değişiklik 1

**16 Aralık 2026, 18:27 (TSİ, UTC+3).** Bu belge, [`078b677`](holdout_preregistration.md) commit'indeki ön kayda yapılan ilk değişikliği (amendment) kayda geçirir. Özgün ön kayıt ([`docs/holdout_preregistration.md`](holdout_preregistration.md) ve `078b677`'deki `results/final/preregistration.json`) **tarihsel kayıt olarak olduğu gibi kalır**. Bu değişiklik onun yerine geçmez, ona eklenir.

Yeni makine okunur ön kayıt [`results/final/preregistration.json`](../results/final/preregistration.json) dosyasıdır. Bu dosya, `amendment.amends` alanında eski ön kayda commit'i ve sha256'sıyla atıf yapar. `scripts/write_preregistration.py --amend 078b677` ile, değerlendirme kodunu içeren `512dd28` commit'inin temiz çalışma ağacında üretildi.

**Holdout bu belgenin yazıldığı ana kadar çalıştırılmadı.** `results/holdout/` ve `results/holdout_log.csv` yok, tek kullanım işareti de yok.

## Gerekçe

Ömer, `078b677` üzerinde holdout güvenlik incelemesi yaptı. Bulgular doğrulandı ve düzeltmeler bu değişiklikle yapıldı. `078b677`'deki kodda:

1. **Test verisi belleğe giriyordu.** `forbid_splits("test")`, `load_split("test")` çağrısını engelliyordu. Ancak `load_split("train")` ve `load_split("val")`, `load_embeddings()` üzerinden embedding dosyasının **tamamını** (test satırları dahil) ve index CSV'sinin tamamını (test etiketleri ve sınıf klasörünü içeren yollar dahil) belleğe okuyor, sonra maskeliyordu. Bu akış hem dry-run'da hem train/val yüklemesinde çalışıyordu.
2. **`--force` vardı.** Resmî holdout ikinci kez çalıştırılabiliyordu.
3. **Tek kullanım atomik değildi ve worktree'ye özgüydü.** Denetim "log var mı / klasör var mı, yoksa yaz" biçimindeydi, yani iki eşzamanlı çalıştırma arasında yarış açığı vardı. Ayrıca `results/` her worktree'de ayrı olduğundan, başka bir worktree'den çalıştırma korumaya takılmıyordu.
4. **Bootstrap, tanımsız metrikleri 0 sayıyordu.** `zero_division=0` ve özgüllükteki `0.0` yüzünden, bir sınıfın örnekte olmadığı ya da hiç tahmin edilmediği tekrarlar 0 olarak giriyordu. Bu da güven aralığının alt sınırını yapay olarak düşürüyordu.

## Değişiklikler

| # | Değişiklik | `078b677`'ye göre fark |
|---|---|---|
| 1 | Test verisi belleğe hiç girmez | `data.load_split` artık iki geçişle çalışıyor. Önce yalnız index'in `md5` sütunu ve `splits.csv`'nin `md5`/`split` sütunları okunup satır numaraları bulunur. Embedding dosyası `np.load(..., mmap_mode="r")` ile açılır ve **yalnızca istenen satırlar** kopyalanır. Index'in etiketli sütunları (`path`, `label`, `label_id`) da **yalnızca istenen satırlar** için okunur. `forbid_splits` bloğunda `load_embeddings()` (tüm veri) `PermissionError` verir. Dosya özetleri (sha256) artık 1 MiB'lık parçalarla, akış halinde hesaplanır: değerler sayı ya da etiket olarak çözülmez, dosya bütün olarak bellekte tutulmaz. Test: `test_dry_run_never_touches_test_rows` (deneme ve resmî mod) dry-run sırasında embedding dosyasında erişilen satırları ve etiketli okunan satırları kaydeder. Hepsinin train/val olduğunu, dosyanın yalnızca `mmap_mode="r"` ile açıldığını doğrular. Kaydedicinin test yüklemesini yakaladığını da ayrıca gösterir. |
| 2 | `--force` kaldırıldı | `evaluate_holdout.py`'de `--force` yok (verilirse argparse hatası). Resmî olmayan **deneme modu** yalnızca `ZEYTINGOZ_SPLITS_PATH` ile verilen sentetik bölmede çalışır. Her çalıştırmada ayrı klasöre (`results/dev/holdout_trial/<zaman>/`, git dışı) ve ayrı log'a (`results/dev/holdout_trial_log.csv`) yazar. Sentetik bölmenin train/val/test satırlarında gerçek A9 test görüntüsü (md5) ya da grubu (`group_id`) varsa hiçbir bölme yüklenmeden reddedilir. Bu denetimde yalnız md5, split ve `group_id` okunur. `write_preregistration.py`'deki `--force` da kaldırıldı: var olan ön kayıt yalnızca `--amend <commit>` ile değiştirilebilir. Bu yol model, parametreler, eğitim planı, eşikler, veri özetleri, bootstrap ayarları ve raporlanacaklar listesinde fark görürse yazmayı reddeder. |
| 3 | Atomik, bütün worktree'leri kapsayan tek kullanım | Test yüklenmeden **önce** `<git rev-parse --git-common-dir>/zeytingoz_holdout_used.json` işareti `os.open(O_CREAT \| O_EXCL)` ile oluşturulur. Ortak git dizini ana ağaçta ve bütün bağlı worktree'lerde aynıdır. Dosya varsa çalışma reddedilir. Aynı anda başlayan iki çalıştırmadan yalnız biri dosyayı oluşturabilir, diğeri test yüklenmeden durur. Ardından, yine test yüklenmeden önce, `results/holdout_log.csv`'ye "başladı" satırı yazılır (korundu). İşaret, çıktı klasörü ya da log kaydından herhangi biri varsa resmî holdout çalışmaz. Git dizini bulunamazsa resmî holdout çalışmaz. Testler işareti her zaman geçici klasöre yönlendirir (autouse fixture), gerçek işarete dokunmaz. |
| 4 | Bootstrap'te tanımsız = NaN | Kesinlik (sınıf hiç tahmin edilmemiş), duyarlılık (sınıf örnekte yok), F1 (sınıf ne örnekte ne tahminde) ve özgüllük (örnekteki her görüntü o sınıftan) tanımsızsa **NaN** olur. Makro ortalama, herhangi bir sınıf tanımsızsa NaN'dır. Ağırlıklı ortalamada desteği 0 olan sınıfın ağırlığı 0'dır. Hepsi tanımlıyken değerler sklearn'ünkilerle aynıdır (testle doğrulandı). Güven aralığı yalnız tanımlı tekrarlardan hesaplanır. Her metrik için `n_valid` (geçerli tekrar) ve `n_boot` (toplam tekrar) `metrics.json`'a, `bootstrap_ci.csv`'ye ve konsol çıktısına yazılır. |

Bunlara ek olarak `tests/test_hpo_g06f.py` güncellendi: filelock, Windows'ta bırakılan kilidin dosyasını siliyor ve bu normal bir davranış. Test artık dosyanın varlığına değil, kilidin hemen yeniden alınabildiğine bakıyor. Bu dosya holdout kodu değildir ve ön kayıtta özeti tutulmaz.

## Değişmeyenler

`write_preregistration.py --amend` bu alanları `078b677`'deki ön kayıtla karşılaştırdı ve hepsi birebir aynı çıktı:

- Model ve tüm hiperparametreler: EfficientNet-B0 (dondurulmuş) + Lojistik Regresyon, `C = 0.03815823389432584`, `class_weight = None`. Kaynak: Bayes, seed 43, deneme 5.
- Eğitim planı: train + val = 2.313 + 496 = 2.809 görüntü. Test 497 görüntü, tek kullanım.
- A9 bölmesi ve veri dosyalarının sha256'ları (embedding'ler, index, `splits.csv`, iki eşik dosyası).
- Çekimser kalma eşiği **0,57**, OOD eşiği **0,30764** (`0.30764320492744446`).
- Raporlanacak metrik listesi ve çıktı dosyaları.
- Bootstrap ayarları: `group_id`, 1.000 tekrar, seed 42, %95, yüzdelik. ECE 15 kutu.

## Kod özetleri (sha256, satır sonları LF)

| Dosya | `078b677` | Değişiklik 1 (`512dd28`) |
|---|---|---|
| `scripts/evaluate_holdout.py` | `1758a1ae8eb22aa9c74db4db17474047d2dc6732438687fb35df8a20de7a6ff1` | `d4eb32f061199a174be7de679b241e6621306917155347133e0005c9ab4ddea8` |
| `src/zeytingoz/holdout.py` | `325176b64c488e13e6090d35d420583360c7f0fe3659156e18753c6e82d9341a` | `666b09ff5f8a052fda171204ce048a3289dd08436bac82a8ac25307f1fe95054` |
| `src/zeytingoz/data.py` | `dca6afab0930a5e9b1e37dffe85889b3db3eae2a62ded2b140229b14514fb57c` | `dff3680d3269a23dbd39156beb13f16cc806272e29342dab7c5928d203894c77` |
| `src/zeytingoz/{metrics, calibration, models, ood}.py` | değişmedi | değişmedi |

| Ön kayıt dosyası | sha256 |
|---|---|
| `078b677:results/final/preregistration.json` (eski) | `6a3824f7be58e48b8d55e402b889140af1d97f8f84ad6c98bded9ee22f71bfe5` |
| `results/final/preregistration.json` (değişiklik 1) | `05978fdbf59a6fa792b1a0ae652e46feb26ce6ecc06a84970dff04d9a738ad86` |

Doğrulama: `git show 512dd28:<dosya> | sha256sum`.

## Şeffaflık notu

Ömer'in incelemesi sırasında yapılan bir metin aramasında, test bölmesi üyelerine ait bazı **etiketli satırlar** (index CSV'sinden) ekranda görüldü. Bu bilgi **hiçbir model, hiperparametre ya da eşik kararında kullanılmadı**. Final model, 0,57 ve 0,30764 eşikleri bu incelemeden önce, `078b677`'de sabitlenmişti ve bu değişiklikle değişmedi. Görülen satırlar herhangi bir analizde, karşılaştırmada ya da seçimde kullanılmadı.

## Sınır

Tek kullanım işareti `.git` altındadır, commit'lenmez. Bu klonun bütün worktree'lerini kapsar. Başka bir klon (ör. Ömer'in bilgisayarı) için koruma, holdout'tan sonra commit'lenip push edilen `results/holdout_log.csv` ve `results/holdout/` dosyalarıdır. Bu yüzden resmî holdout yalnızca bir kez, bu klonda çalıştırılır ve çıktıları hemen push edilir.
