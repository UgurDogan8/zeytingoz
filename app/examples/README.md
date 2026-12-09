# Örnek görüntüler

Streamlit'teki "Örnek görüntüyle dene" butonu bu dosyaları kullanır.

| Dosya | Veri setindeki yolu | md5 |
|---|---|---|
| `healthy.jpg` | `Train1/Healthy/IMG_20190815_131632.jpg` | `72a78fe7964e90203040118b93e53e3d` |
| `aculus_olearius.jpg` | `Train2/aculus_olearius/75.jpg` | `dd5705e2349c43438ae8164bd12a155b` |
| `peacock_spot.jpg` | `train4/train4/IMG_20190806_153234.jpg` | `f12b103ba637f75c87c990e1cd1d0ac8` |

Seçim: her sınıftan seed 42 ile çekilen adaylar arasından beyaz zeminli ve belirtisi
görünür olanlar. Ahşap masa kümesinden seçilmedi (bkz. `docs/on_isleme.md`, arka
plan kısayolu).

**Geçici:** `splits.csv` gelince örnekler **test** bölmesinden yeniden seçilecek;
böylece demo sırasında son model bu görüntüleri eğitimde görmemiş olur:
```powershell
python scripts/select_app_examples.py      # app/examples/healthy.jpg, ... + selection.json
```
Belirtisi görünmeyen bir seçim olursa o görüntünün md5'ini (`selection.json`'da) `--exclude`
ile verip yeniden çalıştırın; atlananlar da JSON'a yazılır.
Kural: zemin, görüntünün kenar çerçevesinin renginden bulunur (beyaz / ahşap / diğer);
öncelik beyaz > diğer, ahşap hiç seçilmez; aynı öncelikteki adaylardan seed 42 ile biri.
Seçilen md5'ler ve kural `selection.json`'a yazılır. Script geçici bölmede buraya yazmayı
reddeder. Çalıştırdıktan sonra yukarıdaki tabloyu güncelleyin.

Kaynak: Uğuz, S., & Uysal, N. (2021). Classification of olive leaf diseases using
deep convolutional neural networks. *Neural Computing and Applications*, 33(9),
4133–4149. <https://github.com/sinanuguz/CNN_olive_dataset>
