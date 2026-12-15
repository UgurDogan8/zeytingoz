"""G10 B3–B5 tablolarını ve grafiklerini doğrulanmış kayıtlarla üretir."""
from __future__ import annotations

import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from scripts.post_search import check_results
from zeytingoz import config
from zeytingoz.analysis import best_params, best_so_far, inspect_search_results, method_directories, summary_table
from zeytingoz.comparison_stats import corrected_cv_t, holm_adjust, signed_rank
from zeytingoz.metrics import METRIC_NAMES
from zeytingoz.models import MODEL_LABELS, MODEL_NAMES
from zeytingoz.protocol import METHODS, SCIENTIFIC_HASH, canonical_json, data_provenance
from zeytingoz.search_spaces import grid_points

SCORE = "f1_macro_mean"
OUTPUT = ROOT / "results/g10"
FIGURES = ROOT / "results/figures/g10"
HPO = ROOT / "results/hpo"
METHOD_LABELS = {"grid": "Grid", "random": "Random", "bayes": "Bayes"}
COLORS = {"grid": "#465F6D", "random": "#15665C", "bayes": "#B2452B"}
STYLES = {"grid": "-", "random": "--", "bayes": "-."}
MODEL_TITLES = {**MODEL_LABELS, "dummy_most_frequent": "Dummy · çoğunluk", "dummy_stratified": "Dummy · tabakalı"}
SCORES = [f"{metric}_{stat}" for metric in METRIC_NAMES for stat in ("mean", "std")]
TIE_ORDER = ["method_order", "seed", "trial"]


def write_table(frame, name):
    frame.to_csv(OUTPUT / f"{name}.csv", index=False, lineterminator="\n")


def records_for_hpo(frame):
    ordered = frame.assign(method_order=frame["method"].map({m: i for i, m in enumerate(METHODS)}))
    ordered = ordered.sort_values([SCORE, *TIE_ORDER], ascending=[False, True, True, True])
    selected = ordered.drop_duplicates("model")
    method_rows = []
    for model in MODEL_NAMES:
        method_best = best_params(ordered, model)
        method_best["model"] = model
        method_rows.append(method_best)
    method_keys = pd.concat(method_rows)[["model", "method", "seed", "trial"]]
    methods = method_keys.merge(
        ordered.drop(columns="method_order"), on=["model", "method", "seed", "trial"], validate="one_to_one",
    )
    seed_rows = []
    for (model, method, seed), rows in ordered.groupby(["model", "method", "seed"], sort=False):
        sequence = rows.sort_values("trial")
        first, best = sequence.iloc[0], rows.iloc[0]
        seed_rows.append({
            "model": model, "method": method, "search_seed": seed, "n_trials": len(rows),
            "first_macro_f1": first[SCORE], "best_macro_f1": best[SCORE],
            "last_trial_macro_f1": sequence.iloc[-1][SCORE],
            "improvement_best_minus_first": best[SCORE] - first[SCORE],
            "delta_last_trial_minus_first": sequence.iloc[-1][SCORE] - first[SCORE],
            "best_trial_ordinal": int((sequence["trial"] <= best["trial"]).sum()),
            "best_trial_zero_based": best["trial"],
            "best_params": best["params"], "fit_seconds_sum": rows["fit_seconds"].sum(),
            "trial_wall_seconds_sum": rows["wall_seconds"].sum(), "n_resumed": int(rows["resumed"].sum()),
        })
    seeds = pd.DataFrame(seed_rows).sort_values(["model", "method", "search_seed"])
    curves = []
    for model in MODEL_NAMES:
        curve = best_so_far(ordered, model, grid_permutations=0).assign(model=model)
        curve.loc[curve["n_runs"].eq(1), "std"] = np.nan
        curves.append(curve)
    summary = summary_table(ordered, grid_permutations=0).rename(columns={
        "fit_seconds": "seed_mean_fit_seconds_sum", "wall_seconds": "seed_mean_trial_wall_seconds_sum",
        "best_mean": "seed_mean_best_macro_f1", "best_std": "seed_population_std_best_macro_f1",
        "trials_to_best": "seed_mean_trials_to_best",
    })
    summary.loc[summary["n_runs"].eq(1), "seed_population_std_best_macro_f1"] = np.nan
    seed_sums = seeds.groupby(["model", "method"], as_index=False).agg(
        first_macro_f1_mean=("first_macro_f1", "mean"),
        last_trial_macro_f1_mean=("last_trial_macro_f1", "mean"),
        improvement_best_minus_first_mean=("improvement_best_minus_first", "mean"),
        delta_last_trial_minus_first_mean=("delta_last_trial_minus_first", "mean"),
        all_seeds_fit_seconds_sum=("fit_seconds_sum", "sum"),
        all_seeds_trial_wall_seconds_sum=("trial_wall_seconds_sum", "sum"),
    )
    return selected, methods, seeds, pd.concat(curves, ignore_index=True), summary.merge(
        seed_sums, on=["model", "method"], validate="one_to_one",
    )


def wilcoxon_tables(seeds):
    paired = (seeds[seeds["method"].isin(["random", "bayes"])]
              .pivot(index=["model", "search_seed"], columns="method", values="best_macro_f1")
              .reset_index().rename_axis(None, axis=1))
    paired = paired.rename(columns={"random": "random_best_macro_f1", "bayes": "bayes_best_macro_f1"})
    paired["delta_bayes_minus_random"] = paired["bayes_best_macro_f1"] - paired["random_best_macro_f1"]
    paired["delta_percentage_points"] = 100 * paired["delta_bayes_minus_random"]
    if len(paired) != 30 or paired.isna().any().any():
        raise ValueError("Altı model için beş Random–Bayes eşleşmesi gerekli.")
    tests = [
        {"model": model, **signed_rank(paired.loc[paired["model"].eq(model), "delta_bayes_minus_random"])}
        for model in MODEL_NAMES
    ]
    tests = pd.DataFrame(tests)
    tests["p_holm"] = holm_adjust(tests["p_raw"])
    return paired, tests


def compare_models(best, folds, plan):
    timing = folds[folds["cv_seed"].eq(plan["cv"]["timing_repeat_seed"])]
    baseline = pd.read_csv(ROOT / "results/baseline/dummy_results.csv", dtype={"seed": str})
    if not ((baseline["cv_seed"] == config.SEED) & (baseline["n_train"] == plan["n_train"])
            & (baseline["n_splits"] == plan["cv"]["n_splits"]) & ~baseline["dev_split"]).all():
        raise ValueError("Dummy metadata resmî HPO katlarıyla uyuşmuyor.")
    dummy = baseline[baseline["seed"].eq("özet") | baseline["strategy"].eq("most_frequent")].copy()
    dummy["model"] = "dummy_" + dummy["strategy"]
    dummy["params"] = dummy["strategy"].map(lambda strategy: canonical_json({"strategy": strategy}))
    dummy["method"] = "dummy_baseline"
    history = pd.concat([
        best[["model", "method", "seed", "trial", "params", *SCORES, "fit_seconds", "wall_seconds", "environment_hash"]],
        dummy[["model", "method", "seed", "params", *SCORES, "fit_seconds", "wall_seconds"]],
    ], ignore_index=True).rename(columns={
        "seed": "source_seed", "trial": "source_trial_zero_based", "method": "source_method",
        "fit_seconds": "historical_fit_seconds_sum", "wall_seconds": "historical_trial_wall_seconds_sum",
    })
    history["historical_cv_scope"] = history["model"].map(
        lambda model: "five_seeds_same_folds_pooled" if model == "dummy_stratified" else "five_fixed_folds",
    )
    history["historical_inference_seconds"] = np.nan
    timing_summary = timing.groupby("model", as_index=False).agg(
        g10_seconds_fit_sum=("fit_seconds", "sum"),
        g10_seconds_fit_per_fold_mean=("fit_seconds", "mean"),
        g10_embedding_only_predict_ms_per_image=("embedding_only_predict_ms_per_image_median", "median"),
        g10_timed_images=("timed_images", "sum"),
        g10_timing_n_folds=("fold", "size"),
    )
    if len(timing_summary) != len(history) or not timing_summary["g10_timing_n_folds"].eq(5).all():
        raise ValueError("Altı aday ve iki Dummy için beş ölçümlü train katı gerekli.")
    history = history.merge(timing_summary, on="model", validate="one_to_one")
    # Val kaydından yalnızca aynı konfigürasyon ve HPO kaynağıyla ölçülen çevrimdışı süreyi aktar.
    published = pd.read_csv(ROOT / "results/model_selection/val_comparison.csv")
    matching = []
    for row in history.itertuples():
        if row.source_method == "dummy_baseline":
            continue
        source = f"{row.source_method} seed {int(row.source_seed)} deneme {int(row.source_trial_zero_based)}"
        params = canonical_json(json.loads(row.params))
        matches = published[(published["approach"] == "Dondurulmuş") & (published["source"] == source)]
        matches = matches[matches["params"].map(lambda value: canonical_json(json.loads(value))).eq(params)]
        if len(matches) == 1:
            matching.append({"model": row.model,
                             "upstream_val_raw_to_probability_cpu_ms_per_image": float(
                                 matches.iloc[0]["infer_ms_per_image_mean"],
                             )})
    return history.merge(pd.DataFrame(matching, columns=[
        "model", "upstream_val_raw_to_probability_cpu_ms_per_image",
    ]), on="model", how="left", validate="one_to_one")


def nadeau_bengio(folds, plan):
    first, second = [row["model"] for row in plan["b5_pair"]]
    keys = ["cv_seed", "fold", "n_fit", "n_eval", "eval_index_sha256"]
    subset = folds[folds["model"].isin([first, second])]
    paired = subset.pivot(index=keys, columns="model", values="f1_macro").reset_index().rename_axis(None, axis=1)
    if len(paired) != len(plan["cv"]["cv_seeds"]) * plan["cv"]["n_splits"] or paired.isna().any().any():
        raise ValueError("B5 için iki modelin doğrulama katları ve üyelikleri birebir eşleşmeli.")
    paired["delta"] = paired[first] - paired[second]
    paired["delta_percentage_points"] = 100 * paired["delta"]
    paired["n_eval_over_n_fit"] = paired["n_eval"] / paired["n_fit"]
    result = {
        "model_a": first, "model_b": second, "n_repeats": len(plan["cv"]["cv_seeds"]),
        "n_folds_per_repeat": plan["cv"]["n_splits"],
        "mean_a": float(paired[first].mean()), "mean_b": float(paired[second].mean()),
        **corrected_cv_t(paired["delta"], paired["n_eval_over_n_fit"], plan["b5_analysis"]["confidence_level"]),
    }
    result["p_holm"] = result["p_raw"]
    return paired, pd.DataFrame([result])


def plot_curves(curves):
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.5), layout="constrained")
    for model, axis in zip(MODEL_NAMES, axes.flat, strict=True):
        for method in METHODS:
            view = curves[(curves["model"] == model) & (curves["method"] == method)]
            x, avg, sd = [view[key].to_numpy() for key in ("trial", "mean", "std")]
            axis.step(x, avg, where="post", label=METHOD_LABELS[method], color=COLORS[method],
                      linestyle=STYLES[method], linewidth=1.8)
            if method != "grid":
                axis.fill_between(x, np.maximum(0, avg - sd), np.minimum(1, avg + sd), step="post",
                                  color=COLORS[method], alpha=0.13, linewidth=0)
        axis.set_title(MODEL_TITLES[model], loc="left", fontweight="bold")
        budget = int(curves.loc[curves["model"].eq(model), "trial"].max())
        axis.set(xlim=(1, budget), xticks=[1, round(budget / 3), round(2 * budget / 3), budget])
        axis.grid(axis="y", alpha=0.22)
    fig.suptitle("HPO yöntemleri | Eşit deneme bütçesinde ilerleme", fontweight="bold", x=0.06, ha="left")
    fig.supxlabel("Tamamlanan deneme sayısı")
    fig.supylabel("O ana kadarki en iyi macro-F1")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper right", ncol=3, frameon=False)
    fig.savefig(FIGURES / "hpo_best_so_far.png", dpi=180)
    plt.close(fig)


def plot_models(table):
    ordered = table.sort_values(SCORE)
    y = np.arange(len(ordered))
    labels = [MODEL_TITLES[m] for m in ordered["model"]]
    colors = ["#74838A" if model.startswith("dummy") else "#15665C" for model in ordered["model"]]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.7), sharey=True, layout="constrained")
    axes[0].barh(y, ordered[SCORE], xerr=ordered["f1_macro_std"], color=colors, capsize=3)
    axes[0].set(yticks=y, yticklabels=labels, xlim=(0, 1.11), xticks=np.linspace(0, 1, 6),
                xlabel="Macro-F1 (tarihsel CV ortalaması ± SS)")
    for pos, score, spread in zip(y, ordered[SCORE], ordered["f1_macro_std"], strict=True):
        axes[0].text(score + spread + 0.014, pos, f"{score:.4f}".replace(".", ","), va="center", fontsize=9)
    axes[1].scatter(ordered["g10_embedding_only_predict_ms_per_image"], y, c=colors, s=42, zorder=3)
    axes[1].set(xscale="log", xlabel="Hazır embedding’den olasılığa (ms/görüntü, log ölçek)",
                xticks=[0.3, 1, 3, 10, 30], xticklabels=["0,3", "1", "3", "10", "30"])
    for axis in axes:
        axis.grid(axis="x", alpha=0.22)
        axis.set_axisbelow(True)
    fig.suptitle("Model karşılaştırması | CV skoru ve tek örnek çıkarım süresi", fontweight="bold")
    fig.savefig(FIGURES / "model_comparison.png", dpi=180)
    plt.close(fig)


def plot_paired(paired, result):
    fig, axis = plt.subplots(figsize=(9, 4), layout="constrained")
    y = np.arange(1, len(paired) + 1)
    for _, group in paired.assign(pair=y).groupby("cv_seed"):
        axis.scatter(group["pair"], group["delta_percentage_points"], color="#15665C", zorder=3)
    axis.axhline(0, color="#415661", linewidth=1, linestyle=":")
    axis.axhline(100 * result.iloc[0]["delta_mean"], color="#B2452B", linewidth=1.5, label="Eşleşmiş ortalama fark")
    middle = paired.assign(pair=y).groupby("cv_seed")["pair"].mean()
    axis.set(xticks=middle, xticklabels=middle.index, xlabel="CV bölme seed’i",
             ylabel="Macro-F1 farkı (yüzde puan)")
    axis.set_title("MLP − Lojistik regresyon | Eşleşmiş 25 doğrulama katı", loc="left", fontweight="bold")
    axis.grid(axis="y", alpha=0.22)
    axis.legend(loc="upper left", frameon=False)
    fig.savefig(FIGURES / "b5_paired_differences.png", dpi=180)
    plt.close(fig)


def main(cv_dir):
    if config.using_dev_split():
        raise SystemExit("G10 yalnızca resmî A9 train sonuçlarını kabul eder.")
    plan_path = OUTPUT / "cv_plan.json"
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    issues, _ = check_results(HPO, MODEL_NAMES)
    if issues:
        raise SystemExit("\n".join(issues))
    archive = inspect_search_results(method_directories(HPO))
    if archive.scientific_hash != plan[SCIENTIFIC_HASH]:
        raise SystemExit("G10 bilimsel protokol özeti uyuşmuyor.")
    folds = pd.read_csv(cv_dir / "fixed_cv_folds.csv", dtype={"eval_index_sha256": str})
    run = json.loads((cv_dir / "fixed_cv_run.json").read_text(encoding="utf-8"))
    if run["plan_sha256"] != hashlib.sha256(plan_path.read_bytes()).hexdigest() or run["n_top_level_fits"] != len(folds):
        raise SystemExit("CV çıktısı ve G10 planı uyuşmuyor.")

    frame = archive.frame()
    best, methods, seeds, curves, summary = records_for_hpo(frame)
    pair_check = [
        (row.model, row.method, row.seed, row.trial, json.loads(row.params))
        for row in best.head(2).itertuples()
    ]
    if pair_check != [(r["model"], r["method"], r["search_seed"], r["zero_based_trial"], r["params"])
                     for r in plan["b5_pair"]]:
        raise SystemExit("B5 modeli veya kaynağı değişti.")
    matches, wilcoxon = wilcoxon_tables(seeds)
    model_table = compare_models(best, folds, plan)
    b5_pairs, b5 = nadeau_bengio(folds, plan)
    for name, table in [
        ("hpo_method_best", methods), ("hpo_seed_summary", seeds), ("hpo_best_so_far", curves),
        ("hpo_method_summary", summary), ("wilcoxon_pairs", matches), ("wilcoxon", wilcoxon),
        ("b5_paired_folds", b5_pairs), ("nadeau_bengio", b5),
    ]:
        write_table(table, name)
    model_table.to_csv(ROOT / "results/model_comparison.csv", index=False, lineterminator="\n")

    knn = methods[(methods["model"] == "knn") & (methods["method"] == "bayes")].iloc[0]
    params = json.loads(knn["params"])
    provenance = {
        SCIENTIFIC_HASH: archive.scientific_hash,
        "counts": frame["method"].value_counts().to_dict(),
        "a9_raw_sha256": data_provenance(),
        "knn_best_bayes_params": params,
        "knn_best_bayes_in_exact_grid": canonical_json(params) in {canonical_json(p) for p in grid_points("knn")},
        "relevant_hpo_sha256": {
            p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(HPO.glob("*/*")) if p.suffix in {".csv", ".json", ".db"}
        },
        "library_versions": {name: version(name) for name in ("numpy", "scipy", "pandas", "matplotlib", "scikit-learn")},
        "wilcoxon": {"method": "exhaustive_sign_permutation", "alternative": "two-sided", "zero_method": "wilcox",
                     "difference_decimals": 12, "adjustment": "Holm", "hypotheses": 6},
    }
    (OUTPUT / "analysis_provenance.json").write_text(json.dumps(provenance, indent=2, allow_nan=False) + "\n")
    FIGURES.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False})
    plot_curves(curves)
    plot_models(model_table)
    plot_paired(b5_pairs, b5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cv-dir", type=Path, default=OUTPUT, help="Sabit CV CSV ve JSON dizini.")
    main(parser.parse_args().cv_dir)
