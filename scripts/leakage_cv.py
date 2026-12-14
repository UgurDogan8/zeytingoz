"""Sızıntı deneyi: gruplu CV ile grupları yok sayan CV'nin karşılaştırması. Yalnızca TRAIN bölmesi.

Model sabit: Bayes aramasında en yüksek CV macro-F1'li logreg konfigürasyonu
(results/hpo/bayes/bayes_results.csv'den okunur; arama yeniden yapılmaz).
Her seed (config.SEEDS, 42-46) için aynı modeli iki farklı 5 katlı CV ile değerlendirir:
  (a) grouped   : StratifiedGroupKFold(groups=group_id) — mevcut protokol (objective.cv_folds)
  (b) ungrouped : StratifiedKFold — group_id yok sayılır, aynı yaprağın yakın kopyaları
                  train ve test katlarına dağılabilir
Seed hem kat bölmesinin hem modelin seed'idir. (b)'de her kattaki test görüntülerinden kaçının
train katında aynı group_id'li bir kardeşi olduğu sayılır (sızan görüntü). (a)'da bu 0 olmalı.

Not: konfigürasyon seed 42 katlarında seçildi; (a)'nın seed 42 satırı bu yüzden hafif iyimser olabilir.
Karşılaştırma eşleştirilmiştir (aynı seed'de iki şema), fark sızıntının etkisini verir.

Val ve test yüklenmez (forbid_splits("val", "test")). HPO'ya ve results/hpo/'ya yazılmaz.
Çıktılar: results/leakage/cv_grouped_vs_ungrouped.csv, results/figures/leakage_cv.png

Kullanım:
    python scripts/leakage_cv.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from zeytingoz import config  # noqa: E402
from zeytingoz.data import forbid_splits, load_split  # noqa: E402
from zeytingoz.metrics import METRIC_NAMES  # noqa: E402
from zeytingoz.objective import N_SPLITS, OPTIMIZATION_METRIC, cv_folds, evaluate, summarize_runs  # noqa: E402
from zeytingoz.plotting import SERIES_COLORS, TEXT, TEXT_2, legend, save, style_axes  # noqa: E402
from zeytingoz.utils import get_logger  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402

log = get_logger()
MODEL = "logreg"
BAYES_CSV = config.RESULTS_DIR / "hpo" / "bayes" / "bayes_results.csv"
SCHEMES = {"grouped": "Gruplu (StratifiedGroupKFold)", "ungrouped": "Grupsuz (StratifiedKFold)"}
PLOT_METRICS = {"accuracy": "Doğruluk", "f1_macro": "Macro-F1", "precision_macro": "Kesinlik",
                "recall_macro": "Duyarlılık", "specificity_macro": "Özgüllük", "roc_auc_ovr": "ROC-AUC"}


def best_bayes_config(path: Path = BAYES_CSV, model: str = MODEL) -> dict:
    """Bayes sonuçlarında modelin en yüksek CV macro-F1'li denemesi (eşitlikte ilk satır)."""
    df = pd.read_csv(path)
    rows = df[df["model"] == model]
    if rows.empty:
        raise ValueError(f"{path} içinde {model} denemesi yok.")
    best = rows.loc[rows[OPTIMIZATION_METRIC].idxmax()]
    return {"params": json.loads(best["params"]), "seed": int(best["seed"]), "trial": int(best["trial"]),
            "hpo_f1_macro": float(best[OPTIMIZATION_METRIC])}


def ungrouped_folds(y, seed: int, n_splits: int = N_SPLITS):
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(skf.split(np.zeros(len(y)), y))


def leaked_per_fold(folds, groups) -> list[int]:
    """Her katta, train katında aynı group_id'li kardeşi olan test görüntüsü sayısı."""
    groups = np.asarray(groups)
    return [int(np.isin(groups[te], np.unique(groups[tr])).sum()) for tr, te in folds]


def plot_gap(table: pd.DataFrame, leaked_mean: float, n: int, path: Path) -> Path:
    """Eşleştirilmiş fark (grupsuz - gruplu), yüzde puan; hata çubuğu = seed'ler arası std."""
    seeds = table[table["seed"] != "özet"]
    g = seeds[seeds["scheme"] == "grouped"].set_index("seed")
    u = seeds[seeds["scheme"] == "ungrouped"].set_index("seed")
    names = list(PLOT_METRICS)
    diffs = np.array([(u[f"{m}_mean"] - g[f"{m}_mean"]).to_numpy() * 100 for m in names])  # (metrik, seed)
    fig, ax = plt.subplots(figsize=(7, 3.8))
    x = np.arange(len(names))
    ax.bar(x, diffs.mean(axis=1), width=0.55, color=SERIES_COLORS[1], label="Ortalama fark (5 seed)")
    ax.errorbar(x, diffs.mean(axis=1), yerr=diffs.std(axis=1), fmt="none", ecolor=TEXT_2, capsize=4,
                linewidth=1, label="± seed'ler arası std")
    for xi, d in zip(x, diffs):
        ax.scatter(np.full(len(d), xi), d, s=12, color=TEXT, zorder=3, linewidths=0)
        ax.annotate(f"{d.mean():+.2f}".replace(".", ","), (xi, max(d.max(), d.mean() + d.std())),
                    xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8, color=TEXT)
    ax.axhline(0, color=TEXT_2, linewidth=0.8)
    ax.set_xticks(x, [PLOT_METRICS[m] for m in names])
    share = f"%{leaked_mean / n * 100:.1f}".replace(".", ",")
    style_axes(ax, "", "", "Grupsuz − gruplu (yüzde puan)")
    ax.set_title("Grupları yok saymanın etkisi (logreg, 5 seed): grupsuz CV'de test görüntülerinin\n"
                 f"{share}'inin train katında aynı yaprağın kopyası var", loc="left", fontsize=10, color=TEXT, pad=8)
    ax.scatter([], [], s=12, color=TEXT, label="Tek seed")
    legend(ax, loc="upper right")
    return save(fig, path)


def main(argv: list[str] | None = None) -> pd.DataFrame:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bayes-csv", type=Path, default=BAYES_CSV)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    best = best_bayes_config(args.bayes_csv)
    with forbid_splits("val", "test"):
        X, y, idx = load_split("train")
    groups = idx["group_id"].to_numpy()
    multi = idx["group_id"].map(idx["group_id"].value_counts()) > 1
    log.info(f"{MODEL} {best['params']} (Bayes seed {best['seed']} deneme {best['trial']}, "
             f"CV macro-F1 {best['hpo_f1_macro']:.4f}) | train {len(y)}, {int(multi.sum())} görüntü çok üyeli grupta")

    rows = []
    for scheme in SCHEMES:
        seed_rows = []
        for seed in config.SEEDS:
            folds = cv_folds(y, groups, cv_seed=seed) if scheme == "grouped" else ungrouped_folds(y, seed)
            leaked = leaked_per_fold(folds, groups)
            # Grupsuz şemada evaluate'in grup kesişimi korumasını, her görüntüye ayrı kimlik vererek
            # bilerek devre dışı bırakıyoruz: deneyin amacı tam da bu kesişimin etkisini ölçmek.
            eval_groups = groups if scheme == "grouped" else np.arange(len(y))
            scores = evaluate(MODEL, dict(best["params"]), X, y, eval_groups, model_seed=seed, folds=folds)
            seed_rows.append({"scheme": scheme, "seed": seed, **scores, "leaked_test_images": sum(leaked),
                              "leaked_per_fold": json.dumps(leaked)})
        summary = summarize_runs(seed_rows)
        leaked_all = [r["leaked_test_images"] for r in seed_rows]
        rows += seed_rows + [{"scheme": scheme, "seed": "özet", **summary,
                              "leaked_test_images": float(np.mean(leaked_all))}]

    metric_cols = [f"{m}_{s}" for m in METRIC_NAMES for s in ("mean", "std")]
    table = pd.DataFrame(rows)[["scheme", "seed", *metric_cols, "leaked_test_images", "leaked_per_fold",
                                "fold_f1_macro", "fit_seconds", "wall_seconds"]]
    table = table.assign(model=MODEL, params=json.dumps(best["params"], sort_keys=True),
                         params_source=f"bayes seed {best['seed']} trial {best['trial']}",
                         n_train=len(y), n_in_multi_groups=int(multi.sum()), n_splits=N_SPLITS,
                         dev_split=config.using_dev_split())
    out = args.out or config.output_dir("leakage") / "cv_grouped_vs_ungrouped.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)

    ungrouped_leak = table.query("scheme == 'ungrouped' and seed == 'özet'")["leaked_test_images"].iloc[0]
    fig = plot_gap(table, ungrouped_leak, len(y), config.output_dir("figures") / "leakage_cv.png")
    for scheme in SCHEMES:
        r = table.query("scheme == @scheme and seed == 'özet'").iloc[0]
        cells = " | ".join(f"{m} {r[f'{m}_mean']:.4f} ± {r[f'{m}_std']:.4f}" for m in METRIC_NAMES)
        log.info(f"{scheme:9s}: sızan test görüntüsü (seed ort.) {r['leaked_test_images']:.1f} | {cells}")
    log.info(f"Yazıldı: {out}, {fig}")
    return table


if __name__ == "__main__":
    main()
