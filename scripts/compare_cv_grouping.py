"""A8 için resmî A9 train bölmesindeki gruplu ve grupsuz CV katlarını karşılaştırır."""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from zeytingoz import config  # noqa: E402
from zeytingoz.data import forbid_splits, load_split  # noqa: E402
from zeytingoz.metrics import LABELS  # noqa: E402
from zeytingoz.models import build_model  # noqa: E402
from zeytingoz.objective import N_SPLITS, cv_folds  # noqa: E402

PARAMS = {"C": 1.0, "class_weight": None}


def main() -> None:
    if config.using_dev_split():
        raise SystemExit("A8 yalnızca resmî data/processed/splits.csv ile çalışır.")

    with forbid_splits("val", "test"):
        X, y, index = load_split("train")
    groups = index["group_id"].to_numpy()
    rows = []
    with threadpool_limits(limits=1):
        for seed in config.SEEDS:
            stratified = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
            protocols = {
                "grouped": cv_folds(y, groups, cv_seed=seed),
                "ungrouped": stratified.split(X, y),
            }
            for protocol, folds in protocols.items():
                for fold, (fit_idx, eval_idx) in enumerate(folds, start=1):
                    shared_groups = np.intersect1d(groups[fit_idx], groups[eval_idx])
                    overlap_rows = np.isin(groups[eval_idx], shared_groups).sum()
                    if protocol == "grouped" and shared_groups.size:
                        raise RuntimeError(f"Gruplu CV'de sızıntı: seed={seed}, kat={fold}.")

                    model = build_model("logreg", PARAMS, seed=config.SEED, n_jobs=1)
                    model.fit(X[fit_idx], y[fit_idx])
                    score = f1_score(y[eval_idx], model.predict(X[eval_idx]), labels=LABELS,
                                     average="macro", zero_division=0)
                    rows.append({
                        "cv_seed": seed,
                        "protocol": protocol,
                        "fold": fold,
                        "n_fit": len(fit_idx),
                        "n_eval": len(eval_idx),
                        "n_shared_groups": shared_groups.size,
                        "n_eval_with_group_in_fit": overlap_rows,
                        "f1_macro": score,
                    })

    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
