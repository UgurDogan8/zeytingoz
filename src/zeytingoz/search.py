"""Grid, Random ve Bayes (Optuna TPE) aramalarını çalıştıran ortak kod.

Üçü de aynı amaç fonksiyonunu (objective.evaluate), aynı CV katlarını ve aynı
bütçeyi (search_spaces.budget) kullanır. Sonuçlar her denemeden hemen sonra
CSV'ye eklenir; arama yarıda kesilirse aynı komut kaldığı yerden devam eder.
"""
from __future__ import annotations

import csv
import json
import logging
from pathlib import Path

import numpy as np
import optuna
import pandas as pd

from . import config
from .objective import RESULT_COLUMNS, cv_folds, evaluate, make_row
from .search_spaces import budget, grid_points, sample_random, suggest_optuna

log = logging.getLogger("zeytingoz")
METHODS = ["grid", "random", "bayes"]


def results_path(method: str, out_dir: Path | None = None) -> Path:
    return Path(out_dir or config.RESULTS_DIR) / f"{method}_results.csv"


def _done_trials(out_csv: Path, method: str, model: str, seed: int) -> set[int]:
    if not out_csv.exists():
        return set()
    df = pd.read_csv(out_csv, usecols=["method", "model", "seed", "trial"])
    mask = (df["method"] == method) & (df["model"] == model) & (df["seed"] == seed)
    return set(df.loc[mask, "trial"].astype(int))


def _append(out_csv: Path, row: dict) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    new = not out_csv.exists()
    with open(out_csv, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=RESULT_COLUMNS)
        if new:
            writer.writeheader()
        writer.writerow(row)


def _log_trial(method, model, seed, trial, n, scores):
    log.info(
        f"[{method}/{model}/seed={seed}] {trial + 1}/{n}  "
        f"f1={scores['f1_macro_mean']:.4f} ± {scores['f1_macro_std']:.4f}  ({scores['wall_seconds']:.1f} sn)"
    )


def _n_startup(n_trials: int) -> int:
    """TPE'nin başta rastgele denediği nokta sayısı.

    Optuna'nın varsayılanı 10; bütçesi 12 olan bir modelde bu, Bayes'e yalnızca
    2 akıllı deneme bırakır. Bütçenin üçte biri (3 ile 10 arası) kullanılır.
    """
    return int(min(10, max(3, n_trials // 3)))


def run(
    method: str,
    model: str,
    seed: int,
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    out_csv: Path | None = None,
    n_jobs: int = 1,
    max_trials: int | None = None,
    out_dir: Path | None = None,
) -> None:
    """Bir yöntem, bir model ve bir seed için aramayı (kaldığı yerden) çalıştırır.

    out_dir: CSV'lerin ve optuna.db'nin klasörü (varsayılan config.RESULTS_DIR; smoke için results/smoke).
    """
    out_dir = Path(out_dir or config.RESULTS_DIR)
    if method not in METHODS:
        raise ValueError(f"method {METHODS} içinden olmalı")
    out_csv = out_csv or results_path(method, out_dir)
    n = budget(model) if max_trials is None else min(budget(model), max_trials)
    folds = cv_folds(y, groups)  # her denemede aynı katlar
    done = _done_trials(out_csv, method, model, seed)

    def score(params: dict, trial: int) -> dict:
        s = evaluate(model, params, X, y, groups, n_jobs=n_jobs, folds=folds)
        _append(out_csv, make_row(method, model, seed, trial, params, s))
        _log_trial(method, model, seed, trial, n, s)
        return s

    if method == "grid":
        for trial, params in enumerate(grid_points(model)[:n]):
            if trial not in done:
                score(params, trial)

    elif method == "random":
        rng = np.random.default_rng(seed)
        points = [sample_random(model, rng) for _ in range(n)]  # devam ederken de aynı noktalar
        for trial, params in enumerate(points):
            if trial not in done:
                score(params, trial)

    else:  # bayes
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        storage = f"sqlite:///{(out_dir / 'optuna.db').as_posix()}"
        out_dir.mkdir(parents=True, exist_ok=True)
        study = optuna.create_study(
            study_name=f"{model}_seed{seed}",
            storage=storage,
            load_if_exists=True,
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=seed, n_startup_trials=_n_startup(n), multivariate=True),
        )
        completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
        remaining = n - len(completed)

        def objective(trial: optuna.Trial) -> float:
            params = suggest_optuna(model, trial)
            return score(params, trial.number)["f1_macro_mean"]

        if remaining > 0:
            study.optimize(objective, n_trials=remaining)


def best_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Her (yöntem, model, seed) için en iyi denemeyi döndürür."""
    idx = df.groupby(["method", "model", "seed"])["f1_macro_mean"].idxmax()
    out = df.loc[idx].copy()
    out["params"] = out["params"].map(json.loads)
    return out.reset_index(drop=True)
