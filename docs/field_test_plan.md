# Kampüs saha testi planı

**Durum.** Çekim ve değerlendirme protokolü ile kayıt şablonu hazır. Fotoğraf toplama, uzman incelemesi ve nihai modelle ölçüm bekleniyor.

## Örnekleme ve kayıt (A12)

Kampüsteki farklı zeytin ağaçlarından 30–50 gerçek yaprak fotoğrafı toplanır. Hedef, her koşulda 15–25 görüntüdür. Ana analizde yaprak başına bir fotoğraf kullanılır. Ek çekimler aynı `leaf_id` ile bağlanır ve ana örnek sayısına ikinci kez katılmaz. Ağaç kodu, çekim tarihi ve koşulu kaydedilerek örneklerin tek ağaç veya konumda yoğunlaşıp yoğunlaşmadığı izlenir.

| Çekim koşulu | Uygulama |
| --- | --- |
| `duz_zemin` | Tek yaprak, açık renkli düz zemin, doğal ışık, yaprak kadrajın büyük bölümünde. |
| `saha_zemini` | Yaprak dalda veya elde. Değişken açı, gölge ya da karışık zemin gibi sahada karşılaşılabilecek koşullar kaydedilir. |

Saha ekibi fotoğrafın gerçek bir zeytin yaprağına ait olduğunu çekim sırasında kaydeder. Görsel gözlem, model sonucu görülmeden önce `saglikli_gorunumlu`, `lekeli`, `diger_belirti` veya `belirsiz` olarak yazılır. Hastalık sınıfı ancak uzman tarafından doğrulanırsa `expert_label` alanına referans olarak girilir. Uzman kararı belirsiz veya beklemedeyse bu alan boş bırakılır. Uzmanın üç sınıf dışında değerlendirdiği örnekler `diger` olarak kaydedilir. Bu örnekler gerçek yaprak kümesinde kalır ve üç sınıflı performans hesabı dışında tutulur.

[Boş CSV şablonunu](field_test_template.csv) `data/field/` altına kopyalayın. Fotoğrafları ve doldurulan tabloyu bu Git dışı dizinde tutun. Göreli dosya yolları ve takma ağaç kodları kullanın. Testten önce okunabilirlik, yaprak kimliği, çekim koşulu ve ana örnek seçimini tamamlayın. Dosya açılamaması veya çalışma zamanı hatası ayrı kaydedilir. Analiz dışında bırakılan satırlar için gerekçe bulunmalıdır.

## Kayıt alanları

| Alanlar | Kullanım |
| --- | --- |
| `photo_id`, `relative_path`, `leaf_id`, `tree_id`, `captured_at` | Benzersiz fotoğraf kodu, `data/field/` köküne göre yol, yaprak ve ağaç kodu, ISO 8601 çekim zamanı. |
| `capture_condition`, `lighting`, `capture_notes` | Protokoldeki iki koşuldan biri, ışık durumu ve açı/zemin/kalite notu. |
| `primary_photo`, `olive_leaf_confirmed`, `input_status` | İlk iki alan için `yes` veya `no`. `input_status` için `readable` veya `unreadable`. |
| `visual_observation`, `expert_status`, `expert_label`, `expert_ref` | Gözlemsel not ile uzman kaydı ayrı tutulur. Uzman durumu `pending`, `confirmed`, `uncertain` veya `not_reviewed`. Doğrulandığında sınıf anahtarı ya da `diger` girilir. `expert_ref` anonim inceleme kodudur. |
| `run_id`, `model_version`, `app_revision`, `ood_threshold`, `confidence_threshold` | Sabit test çalıştırması ve artefakt kimlikleri. Eşikler ve skorlama tanımı çalıştırma kaydında da saklanır. |
| `ood_score`, `is_ood`, `predicted_label`, `confidence`, `outcome` | OOD bayrağı `true` veya `false`. Sonuç `accepted`, `ood_reject`, `low_confidence`, `error` veya `pending`. Sürüm veya OOD kısa devresi nedeniyle bulunmayan değerler boş bırakılır. |
| `error_or_exclusion_reason` | Okuma, çıkarım veya veri uygunluğu ile ilgili açıklama. |

## Nihai modelle değerlendirme (C3)

1. Fotoğraf listesi sabitlendikten sonra model paketini, OOD referans kümesini, uzaklık tanımını, `k` ve OOD eşiğini, güven eşiğini ve uygulama kodu sürümünü kaydet. Aynı sürümle her ana örneği bir kez değerlendir. Kampüs örnekleri eşiği ayarlamak için kullanılmaz.
2. OOD kararı güven eşiğinden önce uygulanır. `is_ood=True` durumunda sonuca `ood_reject` yazılır. Uygulamada Grad-CAM ve bakım önerisinin görünmediği doğrulanır. OOD tarafından kabul edilen fakat güveni düşük olan örnekler `low_confidence`, diğer kabul edilenler `accepted` olarak kaydedilir. OOD kararı elde edilemeyen hatalar ayrıca sayılır.
3. **Gerçek zeytin yapraklarında operasyonel OOD yanlış ret oranını** `is_ood=True` sayısının OOD kararı alınabilen, okunabilir, çekimde gerçek zeytin yaprağı olarak doğrulanmış ana fotoğraf sayısına oranı olarak hesapla. Paydada güven eşiğinin altında kalan gerçek yapraklar da bulunur. Hastalık sınıfının uzman tarafından bilinmesi bu ölçüt için gerekmez. Bu ölçüt uygulamanın gerçek yaprağı reddetme sıklığını ölçer. Hastalık bakımından dağılım içinde olma durumunu incelemek için yeterli örnek varsa uzmanın üç hedef sınıftan birine atadığı alt kümede OOD ret oranını ek olarak ver. Sıfır paydada oranı `hesaplanamadı` olarak belirt.
4. Toplamda ve her çekim koşulu için `ret / değerlendirilen`, OOD yanlış ret yüzdesi, düşük güven sayısı, hata sayısı ve kapsama (`accepted / değerlendirilen`) ver. Olasılık skoru mevcut olan örneklerde güven medyanı, çeyrekler arası aralık ve skor gözlem sayısını aynı koşullara göre karşılaştır. Sonuçları kampüs örneklemiyle sınırlı betimsel bulgular olarak yorumla.
5. Sınıflandırma başarısını yalnızca uzmanın üç hedef sınıftan birini doğruladığı örneklerde değerlendir. Bu alt kümede kaç fotoğrafın reddedildiğini veya çekimser kaldığını ve kabul edilenlerin sayısını birlikte ver. Sınıf desteği yeterliyse kabul edilen örneklerin doğruluğunu ve karmaşıklık matrisini raporla. Uzman doğrulaması olmayan satırlarda gözlem ile tahmini yan yana sun. Gerçek yapraklardan oluşan bu örneklem OOD’nin ilgisiz görüntüleri kabul etme oranını ölçmek için yeterli değildir.
