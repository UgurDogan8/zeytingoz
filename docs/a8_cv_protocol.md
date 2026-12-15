# A8 · Gruplu ve grupsuz çapraz doğrulama protokolü

**Durum.** Sabit parametreli G09I karşılaştırması tamamlandı. Upstream’in Bayes sonuçlarından seçilen lojistik regresyon ayarlarıyla yaptığı önceki deney de kendi sonuç dosyasında yer alıyor. [G09I bulguları](report_sections/02_veri_analizi_ve_on_isleme.md#sabit-parametreli-çapraz-doğrulama-sonuçları) · [G09I deney kaydı](../results/leakage/a8/summary.json) · [Upstream deney betiği](../scripts/leakage_cv.py) · [Upstream sonuçları](../results/leakage/cv_grouped_vs_ungrouped.csv)

## Deney tasarımı

| Bileşen | Sabitlenen ayar |
| --- | --- |
| Girdi | Resmî A9 train bölmesinin 2.313 satırı, hazır 1.280 boyutlu EfficientNet-B0 embedding’leri, 2.125 grup. A9 val ve test değerlendirme kapsamı dışındadır. |
| Model | Ortak `build_model("logreg", ...)`, `C=1.0`, `class_weight=None`, model seed’i 42. Her katta yeni `StandardScaler → LogisticRegression` pipeline’ı fit edilir. |
| Gruplu kol | `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)`. Resmî `group_id` aktarılır. Her eğitim/doğrulama çifti için ortak grup sayısı sıfır olmalıdır. |
| Grupsuz kol | `StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)`. `group_id` bölmeyi etkilemez. Katta eğitim tarafında da bulunan doğrulama grupları ve bu gruplardaki doğrulama görüntüleri sayılır. |
| Tekrar | Aynı beş bölme seed’i (42–46), seed başına 5 kat ve iki kol. Toplam 50 fit. Hiperparametre araması yapılmaz. |
| Ana ölçüt | Üç sınıfın kat bazında macro-F1’i. Her seed ve protokol için 5 katın aritmetik ortalaması. |

Bu deneyde grup kısıtı iki stratejinin kat üyeliklerini de değiştirir. Fark, iki bölümleme stratejisinin bu veri setindeki betimsel skor farkı olarak yorumlanır. Aynı seed, kat numaralarını eşleştirilebilir örneklemler hâline getirmez. Grup kesişimi ölçülen sızıntı fırsatını, macro-F1 farkı ise performans üzerindeki olası etkisini gösterir.

## Çalıştırma

Repo kökünde proje Python ortamını etkinleştirin. Bash komutları resmî A9 bölmesi ve düzeltilmiş embedding index’inin SHA-256 özetlerini doğrular. Çıktılar Git çalışma ağacı dışındaki çalıştırmaya özel bir geçici dizine yazılır. [Deney betiği](../scripts/compare_cv_grouping.py)

```bash
set -euo pipefail
unset ZEYTINGOZ_SPLITS_PATH
printf '%s  %s\n' \
  bf89975d82fce100525cbfd99e7e783f8f36ffd777199a9538bfc551a5b4cec1 data/processed/splits.csv \
  24fd66be3fb11c062764851c209db68da7fdec4bd0d5c2b3efcb4a65fd5ad6ee data/processed/embeddings_efficientnet_b0_index.csv \
  | sha256sum --check --strict
run_dir=$(mktemp -d "${TMPDIR:-/tmp}/zeytingoz-a8.XXXXXX")
printf '%s\n' "$run_dir"
{
  git rev-parse HEAD
  git status --short --untracked-files=no
  sha256sum data/processed/{splits.csv,embeddings_efficientnet_b0_index.csv,embeddings_efficientnet_b0.npy}
  python --version
  python -c 'from importlib.metadata import version; print({p: version(p) for p in ("numpy", "pandas", "scikit-learn", "threadpoolctl")})'
} > "$run_dir/provenance.txt"
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1 \
  python scripts/compare_cv_grouping.py > "$run_dir/folds.csv.tmp"
mv "$run_dir/folds.csv.tmp" "$run_dir/folds.csv"

python - "$run_dir" <<'PY'
import sys
from pathlib import Path

import pandas as pd

run_dir = Path(sys.argv[1])
folds = pd.read_csv(run_dir / "folds.csv")
by_protocol = folds.groupby(["cv_seed", "protocol"])
summary = by_protocol["f1_macro"].mean().unstack("protocol")
summary["delta_ungrouped_minus_grouped"] = summary["ungrouped"] - summary["grouped"]
exposure = by_protocol[["n_eval_with_group_in_fit", "n_eval"]].sum()
summary["ungrouped_exposed_fraction"] = (
    exposure["n_eval_with_group_in_fit"] / exposure["n_eval"]
).xs("ungrouped", level="protocol")
summary.to_csv(run_dir / "seed_summary.csv")
print(summary.to_string())
print(summary.agg(["mean", "std"]).to_string())
PY
```

Raporda her protokol için beş seed ortalaması ve seed ortalamalarının örneklem standart sapması, her seed için grupsuz eksi gruplu macro-F1 farkı ve grupsuz kolda eğitim grubuyla kesişen doğrulama görüntülerinin oranı verilir. Gruplu koldaki kesişim sayıları da birlikte sunulur. Katlar ortak eğitim örnekleri içerdiği için 25 kat skoru bağımsız gözlem kabul edilmez.

## G09I çalıştırma kaydı

G09I çalışma ağacındaki `src/` dizini `PYTHONPATH` başına alındı, çünkü venv’in editable kurulumu ana çalışma ağacını gösteriyordu. Etkin kaynak yolunun G09I çalışma ağacına ait olduğu doğrulandı. `ZEYTINGOZ_SPLITS_PATH` kaldırılarak, yerel iş parçacığı sınırı 1 ile ve Python 3.12.3 / scikit-learn 1.9.1 ortamında çalıştırıldı. Resmî bölme, embedding index’i ve matrisin üç SHA-256 değeri mevcut onaylı kayıtla eşleşti. Hazır matris her üç bölmeyi tek dosyada saklar. Yükleyici fit ve skorlamaya yalnızca train’den seçilen 2.313 satırı iletti. [Onaylı veri özetleri](hpo_protocol.md#veri-ve-çapraz-doğrulama) · [Yükleyici](../src/zeytingoz/data.py) · [Deney kaydı](../results/leakage/a8/summary.json)

Ana betiğin standart çıktısı `folds.csv` olarak saklandı. Ölçümlü tekrarda aynı betiğin çağrıları dışarıdan gözlemlendi. Her kat için `fit` ve `predict` çağrıları ayrı zamanlandı, scaler’ın `n_samples_seen_` değeri katın fit satırı sayısıyla doğrulandı ve aynı doğrulama tahminleriyle ortak `compute_metrics` hesaplandı. ROC-AUC için aynı katın `predict_proba` çıktısı kullanıldı. Tekrarın ham CSV’si ana çıktıyla bayt düzeyinde eşleşti. Seed ve deney genelindeki tekil kesişimler aynı kat bölücülerinin üyeliklerinden sayıldı. [Ham kat çıktısı](../results/leakage/a8/folds.csv) · [Metrik ve süre CSV’si](../results/leakage/a8/fold_metrics.csv) · [Seed özeti](../results/leakage/a8/seed_summary.csv) · [Grafik](../results/figures/a8_cv_grouping.png)
