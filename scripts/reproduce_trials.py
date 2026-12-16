"""Son kontrol: HPO denemelerinin yeniden üretilebilirliği ve holdout'un tek kullanımı.

1. Grid, Random ve Bayes sonuç CSV'lerinden 6 deneme seçilir: her yöntemden 2, altısı farklı model.
   Seçim config.SEED ile tohumlanmış rastgele sayı üretecindendir (betik her çalıştığında aynı 6 deneme).
   Her deneme aynı parametreler, aynı 5 gruplu kat (cv_folds, seed 42) ve aynı model seed'iyle
   (config.SEED) yeniden değerlendirilir. Tüm `*_mean` metrikleri ve kat bazında macro-F1 CSV'yle
   karşılaştırılır; tolerans 1e-9 (mutlak).
2. results/holdout_log.csv'de tek "resmî" satırın durumunun "tamamlandı" olduğu ve git ortak
   dizinindeki tek kullanım işaret dosyasının var olup log'la uyuştuğu denetlenir.

Yalnızca train bölmesi yüklenir; val ve test `forbid_splits` ile yasaktır.

Çıktı: results/final/reproducibility_check.csv ve .json

Kullanım:
    python scripts/reproduce_trials.py
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from zeytingoz import config  # noqa: E402
from zeytingoz.data import forbid_splits, load_split  # noqa: E402
from zeytingoz.holdout import single_use_marker  # noqa: E402
from zeytingoz.metrics import METRIC_NAMES  # noqa: E402
from zeytingoz.objective import cv_folds, evaluate  # noqa: E402

METHODS = ("grid", "random", "bayes")
TOLERANCE = 1e-9
HPO_DIR = config.RESULTS_DIR / "hpo"
HOLDOUT_LOG = config.RESULTS_DIR / "holdout_log.csv"
OUT_CSV = config.RESULTS_DIR / "final" / "reproducibility_check.csv"
OUT_JSON = OUT_CSV.with_suffix(".json")


def select_trials(results: dict[str, pd.DataFrame], seed: int = config.SEED) -> pd.DataFrame:
    """Her yöntemden 2 deneme; 6 denemenin modelleri birbirinden farklı."""
    rng = np.random.default_rng(seed)
    models = sorted(set.intersection(*(set(df["model"]) for df in results.values())))
    if len(models) < 2 * len(results):
        raise ValueError("Her denemeye ayrı model için yeterli model yok.")
    models = list(rng.permutation(models))
    picked = []
    for i, (method, df) in enumerate(results.items()):
        for model in models[2 * i: 2 * i + 2]:
            rows = df[df["model"] == model].sort_values(["seed", "trial"]).reset_index(drop=True)
            picked.append(rows.iloc[int(rng.integers(len(rows)))])
    return pd.DataFrame(picked).reset_index(drop=True)


def reproduce(trials: pd.DataFrame, X, y, groups) -> pd.DataFrame:
    folds = cv_folds(y, groups)  # aramalardaki gibi: seed 42, her denemede aynı katlar
    out = []
    for row in trials.itertuples():
        params = json.loads(row.params)
        scores = evaluate(row.model, params, X, y, groups, folds=folds)
        diffs = {name: abs(scores[f"{name}_mean"] - getattr(row, f"{name}_mean")) for name in METRIC_NAMES}
        # Kat skorları CSV'de 6 haneye yuvarlanmış JSON olarak saklanır.
        fold_new = json.loads(scores["fold_f1_macro"])
        fold_old = json.loads(row.fold_f1_macro)
        out.append({
            "method": row.method, "model": row.model, "seed": row.seed, "trial": row.trial, "params": row.params,
            "f1_macro_csv": row.f1_macro_mean, "f1_macro_rerun": scores["f1_macro_mean"],
            "abs_diff_f1_macro": diffs["f1_macro"], "max_abs_diff_all_metrics": max(diffs.values()),
            "fold_f1_macro_equal": fold_new == fold_old,
            "within_tolerance": max(diffs.values()) <= TOLERANCE and fold_new == fold_old,
            "csv_environment_hash": row.environment_hash,
        })
        r = out[-1]
        print(f"{r['method']:6s} {r['model']:6s} seed={r['seed']} trial={r['trial']:>2}  "
              f"CSV={r['f1_macro_csv']:.12f}  yeniden={r['f1_macro_rerun']:.12f}  "
              f"|fark|={r['abs_diff_f1_macro']:.1e}  tüm metrikler max={r['max_abs_diff_all_metrics']:.1e}  "
              f"{'OK' if r['within_tolerance'] else 'TOLERANS DIŞI'}")
    return pd.DataFrame(out)


def _relative(path: Path) -> str:
    """Repo köküne göreli yol (yerel kullanıcı dizini kayda girmesin)."""
    try:
        return path.resolve().relative_to(config.ROOT.resolve()).as_posix()
    except ValueError:
        return path.name


def check_holdout_single_use() -> dict:
    """Test bölmesini yüklemeden: log satırları ve işaret dosyası."""
    log = pd.read_csv(HOLDOUT_LOG, dtype=str)
    official = log[log["mode"] == "resmî"]
    marker = single_use_marker()
    record = json.loads(marker.read_text(encoding="utf-8")) if marker.is_file() else None
    result = {
        "log_rows": len(log),
        "official_rows": len(official),
        "official_statuses": official["status"].tolist(),
        "completed_rows": int((log["status"] == "tamamlandı").sum()),
        "marker_path": _relative(marker),
        "marker_exists": record is not None,
        "marker_matches_log": bool(record) and len(official) == 1 and all(
            str(record[k]) == str(official.iloc[0][k]) for k in ("timestamp", "git_commit", "split_md5",
                                                                  "preregistration_sha256")),
    }
    result["ok"] = (result["official_rows"] == 1 and result["completed_rows"] == 1
                    and result["official_statuses"] == ["tamamlandı"] and result["marker_matches_log"])
    return result


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.parse_args(argv)
    results = {m: pd.read_csv(HPO_DIR / m / f"{m}_results.csv") for m in METHODS}
    trials = select_trials(results)
    with forbid_splits("val", "test"):
        X, y, idx = load_split("train")
        groups = idx["group_id"].to_numpy()
        table = reproduce(trials, X, y, groups)
    holdout = check_holdout_single_use()
    environments = {m: sorted(json.loads((HPO_DIR / m / "environment.json").read_text(encoding="utf-8")))
                    for m in METHODS}
    summary = {
        "tolerance": TOLERANCE, "n_trials": len(table), "all_within_tolerance": bool(table["within_tolerance"].all()),
        "max_abs_diff_f1_macro": float(table["abs_diff_f1_macro"].max()),
        "max_abs_diff_all_metrics": float(table["max_abs_diff_all_metrics"].max()),
        "rerun_platform": f"{platform.system()} {platform.release()} / Python {platform.python_version()}",
        "search_environment_hashes": environments,
        "n_train": int(len(y)), "loaded_splits": ["train"],
        "holdout_single_use": holdout,
    }
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT_CSV, index=False)
    OUT_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Yeniden üretim: {int(table['within_tolerance'].sum())}/{len(table)} tolerans içinde "
          f"(en büyük |fark| macro-F1 {summary['max_abs_diff_f1_macro']:.1e}, tüm metrikler "
          f"{summary['max_abs_diff_all_metrics']:.1e})")
    print(f"Holdout: {holdout['official_rows']} resmî satır, durum {holdout['official_statuses']}, "
          f"işaret dosyası {'var' if holdout['marker_exists'] else 'YOK'}, log'la uyumlu: {holdout['marker_matches_log']}")
    return summary


if __name__ == "__main__":
    sys.exit(0 if (s := main()) and s["all_within_tolerance"] and s["holdout_single_use"]["ok"] else 1)
