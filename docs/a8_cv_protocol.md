# A8 · Gruplu ve grupsuz çapraz doğrulama protokolü

**Durum.** Deney protokolü ve komutlar hazır. Resmî A9 üzerindeki karşılaştırma yürütülmeyi bekliyor. Görev rehberindeki grupsuz 0,964 ve gruplu 0,958 macro-F1 önceki lojistik regresyon gözlemidir. Aşağıdaki deney için skor veya beklenen fark olarak kullanılmaz. [Kopya ve sızıntı bulguları](report_sections/02_veri_analizi_ve_on_isleme.md#kopyalar-ve-veri-sızıntısı-a8)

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

## Random Search sonrasında çalıştırılacak komutlar

Komutlar, Random Search tamamlandıktan sonra G09D dosyalarını içeren çalışma alanının kökünde Bash ile çalıştırılır. Resmî A9 bölmesinin ve düzeltilmiş embedding index’inin SHA-256 özetleri doğrulanır. Çıktılar çalıştırmaya özel bir `results/a8_cv/` dizinine yazılır. [Deney betiği](../scripts/compare_cv_grouping.py)

```bash
set -euo pipefail
unset ZEYTINGOZ_SPLITS_PATH
python_bin="$HOME/zeytingoz/.venv/bin/python"
printf '%s  %s\n' \
  bf89975d82fce100525cbfd99e7e783f8f36ffd777199a9538bfc551a5b4cec1 data/processed/splits.csv \
  24fd66be3fb11c062764851c209db68da7fdec4bd0d5c2b3efcb4a65fd5ad6ee data/processed/embeddings_efficientnet_b0_index.csv \
  | sha256sum --check --strict
mkdir -p results/a8_cv
run_dir=$(mktemp -d results/a8_cv/run.XXXXXX)
{
  git rev-parse HEAD
  git status --short --untracked-files=no
  sha256sum data/processed/{splits.csv,embeddings_efficientnet_b0_index.csv,embeddings_efficientnet_b0.npy}
  "$python_bin" --version
  "$python_bin" -c 'from importlib.metadata import version; print({p: version(p) for p in ("numpy", "pandas", "scikit-learn", "threadpoolctl")})'
} > "$run_dir/provenance.txt"
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1 \
  "$python_bin" scripts/compare_cv_grouping.py > "$run_dir/folds.csv.tmp"
mv "$run_dir/folds.csv.tmp" "$run_dir/folds.csv"

"$python_bin" - "$run_dir" <<'PY'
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

Raporda her protokol için beş seed ortalaması ve seed ortalamalarının örneklem standart sapması, her seed için grupsuz eksi gruplu macro-F1 farkı ve grupsuz kolda eğitim grubuyla kesişen doğrulama görüntülerinin oranı verilir. Yönetilen sızıntıyı görünür kılmak için gruplu koldaki kesişim sayıları da birlikte sunulur. Katlar ortak eğitim örnekleri içerdiği için 25 kat skoru bağımsız gözlem kabul edilmez. A8, bu tablo ve yorum eklendiğinde tamamlanır.
