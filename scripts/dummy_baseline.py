"""Dummy baseline: her modelin aşması gereken alt sınır. Yalnızca TRAIN bölmesi.

- most_frequent : hep en sık sınıf (deterministik, tek satır).
- stratified    : sınıf oranlarına göre rastgele tahmin, config.SEEDS (42-46) ile 5 tekrar.
Değerlendirme HPO ile birebir aynı yoldan: objective.evaluate + objective.cv_folds
(seed 42, 5 katlı StratifiedGroupKFold, groups=group_id), tüm metrikler ortalama ± std.

stratified için ayrıca 5 seed'in özeti yazılır: ortalama = seed ortalamalarının ortalaması,
std = 25 katın (5 seed x 5 kat) birlikte std'si (toplam varyans: kat içi + seed'ler arası).

Val ve test bölmeleri yüklenmez (forbid_splits("val", "test")). HPO protokolüne ve
results/hpo/'ya dokunulmaz; sonuç results/baseline/dummy_results.csv.

Kullanım:
    python scripts/dummy_baseline.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from zeytingoz import config  # noqa: E402
from zeytingoz.data import forbid_splits, load_split  # noqa: E402
from zeytingoz.metrics import METRIC_NAMES  # noqa: E402
from zeytingoz.objective import N_SPLITS, cv_folds, evaluate  # noqa: E402
from zeytingoz.utils import get_logger  # noqa: E402

log = get_logger()
STRATEGIES = {"most_frequent": [config.SEED], "stratified": list(config.SEEDS)}
SUMMARY_SEED = "özet"


def summarize_seeds(rows: list[dict]) -> dict:
    """Seed satırlarını tek satırda toplar: ortalamaların ortalaması, havuzlanmış kat std'si."""
    out = {}
    for name in METRIC_NAMES:
        means = np.array([r[f"{name}_mean"] for r in rows])
        stds = np.array([r[f"{name}_std"] for r in rows])
        out[f"{name}_mean"] = float(means.mean())
        # Eşit kat sayısında havuzlanmış (popülasyon) std: sqrt(kat içi varyans ortalaması + seed'ler arası varyans)
        out[f"{name}_std"] = float(np.sqrt(np.mean(stds ** 2) + np.var(means)))
    out["fit_seconds"] = float(sum(r["fit_seconds"] for r in rows))
    out["wall_seconds"] = float(sum(r["wall_seconds"] for r in rows))
    return out


def main(argv: list[str] | None = None) -> pd.DataFrame:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=None, help="Varsayılan: results/baseline/dummy_results.csv")
    args = parser.parse_args(argv)

    with forbid_splits("val", "test"):
        X, y, idx = load_split("train")
    groups = idx["group_id"].to_numpy()
    folds = cv_folds(y, groups)  # HPO ile aynı katlar (config.SEED)
    log.info(f"Train {len(y)} görüntü, {len(set(groups))} grup, {N_SPLITS} gruplu kat"
             + (" [GEÇİCİ bölme]" if config.using_dev_split() else ""))

    rows = []
    for strategy, seeds in STRATEGIES.items():
        seed_rows = []
        for seed in seeds:
            scores = evaluate("dummy", {"strategy": strategy}, X, y, groups, model_seed=seed, folds=folds)
            seed_rows.append({"strategy": strategy, "seed": seed, **scores})
        rows += seed_rows
        if len(seed_rows) > 1:
            rows.append({"strategy": strategy, "seed": SUMMARY_SEED, **summarize_seeds(seed_rows)})

    metric_cols = [f"{m}_{s}" for m in METRIC_NAMES for s in ("mean", "std")]
    table = pd.DataFrame(rows)[["strategy", "seed", *metric_cols, "fold_f1_macro", "fit_seconds", "wall_seconds"]]
    table = table.assign(n_train=len(y), n_splits=N_SPLITS, cv_seed=config.SEED,
                         dev_split=config.using_dev_split())
    out = args.out or config.output_dir("baseline") / "dummy_results.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)

    view = table[(table["seed"] == SUMMARY_SEED) | (table["strategy"] == "most_frequent")]
    for _, r in view.iterrows():
        cells = " | ".join(f"{m} {r[f'{m}_mean']:.4f} ± {r[f'{m}_std']:.4f}" for m in METRIC_NAMES)
        log.info(f"{r['strategy']:13s} ({r['seed']}): {cells}")
    log.info(f"Yazıldı: {out}")
    return table


if __name__ == "__main__":
    main()
