# G09A analiz dosyaları

[A1 veri seti gerekçesi](../../docs/dataset_selection.md) · [A2–A5 EDA notebook'u](../../notebooks/01_eda.ipynb) · [A6–A7 aykırı değer notebook'u](../../notebooks/02_outliers.ipynb) · [A8 kopya raporu](../../docs/duplicate_report.md)

| Dosya | Kaynak ve kapsam |
| --- | --- |
| [raw_data_audit.json](raw_data_audit.json) | G02 ham dosya, manifest, embedding, A6 ve A7 denetimleri. Taşınabilirlik için yalnızca yerel `raw_root` alanı kaldırıldı. JSON'daki aday bilgileri G01'e ait. |
| [image_statistics.csv](image_statistics.csv) | G02 genişlik, yükseklik, piksel sayısı, gri ton ortalaması ve standart sapması, `FIND_EDGES` varyansı, IQR bayrakları ve uç galeri üyeliği. 3.306 satır. |
| [embedding_outliers.csv](embedding_outliers.csv) | G02 Isolation Forest ve LOF skorları ve bayrakları. Ortak 12 örneğin galeri sırası `contact_sheet_number` alanında. 3.306 satır. |
| [outlier_review.csv](outlier_review.csv) | G02'nin 73 açık inceleme kaydı. |
| [outlier_review_decisions.csv](outlier_review_decisions.csv) | G03'ün 3.306 satırlık güncellemesi. `visual_review_status` 40 görsel incelemeyi belirtir. `retention_recommendation`, `decision_reason`, `automatic_exclusion_applied` ve `policy_approval` karar kapsamını gösterir. |
| [mixed_label_groups.csv](mixed_label_groups.csv) | G02'deki 1402/1405 çiftlerinin dört kaydı. |
| [background_audit.json](background_audit.json) | G02'deki iki küçük DBSCAN kümesinin yeniden üretim ayarları, 402 üyesi ve galeride incelenen 12 örnek. |
| [class_distribution.csv](class_distribution.csv) | G09A ham ve tekil sınıf adetleri ile tekil yüzdeler. |
| [duplicate_group_summary.csv](duplicate_group_summary.csv) | G01 otomatik grupları, G09A'nın 0,92 eşiği kontrolü ve G04 adayı. |
| [exact_duplicate_examples.csv](exact_duplicate_examples.csv) · [near_duplicate_examples.csv](near_duplicate_examples.csv) | G09A'daki dört birebir train/test çakışması ve üç otomatik yakın kopya çifti. |

G02 ve G03 CSV'lerindeki `group_id` alanları denetim zamanındaki otomatik gruplamaya aittir. G04 adayındaki manuel düzeltme grup özeti ve kopya raporunda belgelenir. Görsel inceleme CSV'sindeki `policy_approval` alanı tarihsel durumu kaydeder. Uğur'un G05 onayı ve güncel veri politikası veri inceleme raporunda yer alır. [G05 veri politikası](../../docs/data_review.md)

Grafik dizini `results/figures/data_review/` altında [sınıf dağılımı](../figures/data_review/class_distribution.png), [A6 sınıf kutu grafikleri](../figures/data_review/image_statistics_by_class.png), [A6 uç örnekleri](../figures/data_review/extreme_images_contact_sheet.png), [A7 kesişimi](../figures/data_review/embedding_outliers_contact_sheet.png), [karışık etiketli çiftler](../figures/data_review/mixed_label_groups_contact_sheet.png), [arka plan galerisi](../figures/data_review/background_contact_sheet.png), [birebir kopyalar](../figures/data_review/exact_duplicates.png), [otomatik yakın kopyalar](../figures/data_review/near_duplicates.png) ve [1744/1745 çifti](../figures/data_review/near_duplicate_1744_1745.png) bulunur. A6 uç galerisinde, G02'nin seçtiği dosyalar ve ölçümler korunarak düşük keskinlik skoru başlığı kullanıldı. Galerilerdeki görüntülerin kaynağı özgün veri arşivleridir. [Kaynak arşivler](https://github.com/sinanuguz/CNN_olive_dataset)

## Çalıştırma

Proje Python ortamında `numpy`, `pandas`, `pillow`, `matplotlib` ve bir Jupyter ortamı gerekir. Gerekirse `python -m pip install jupyterlab` ile JupyterLab kurulabilir. Notebook'lar depo kökünden veya `notebooks/` dizininden çalıştırılabilir. EDA, hazır manifest, index ve embedding matrisini `data/processed/` altından okur. Aykırı değer notebook'u `results/data_review/` altındaki CSV ve JSON'ları, ayrıca `results/figures/data_review/` altındaki grafikleri kullanır.

EDA notebook'u [resmî A9 train örnek ızgarasını](../figures/sample_grid.png) ve [örnek kimliklerini](../figures/sample_grid.csv) kullanır. Ham dosya yollarını isteğe bağlı denetlemek için `ZEYTINGOZ_RAW_DIR` ortam değişkenini Jupyter çalışmadan önce tanımlayın veya notebook'un ilk hücresindeki `RAW_DIR` değerini ayarlayın. Örnekteki yolu ham arşivlerin açıldığı dizinle değiştirin.

```bash
ZEYTINGOZ_RAW_DIR=/path/to/data/raw python -m jupyter lab
```

G09A grafiklerini ve örnek CSV'lerini yeniden üretmek için depo kökünde aşağıdaki komut kullanılabilir. Manifest, mevcut embedding'ler, G02 görüntü istatistikleri ve G02 denetim JSON'u okunur.

```bash
python scripts/render_data_review.py --raw-dir /path/to/data/raw
```
