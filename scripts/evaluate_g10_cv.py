"""Önceden kaydedilen G10 planıyla yalnızca A9 train üzerinde sabit CV."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from scripts.compare_on_val import best_configs
from zeytingoz import config
from zeytingoz.data import forbid_splits, load_split
from zeytingoz.environment import collect_environment
from zeytingoz.metrics import compute_metrics
from zeytingoz.models import MODEL_NAMES, build_model, group_fit_params
from zeytingoz.objective import cv_folds
from zeytingoz.protocol import SCIENTIFIC_HASH, make_manifest


def fold_metrics(candidate, X, y, groups, fit_idx, eval_idx, model_seed, timing_indices, warmup):
    pipeline = build_model(candidate["model"], json.loads(candidate["params"]), seed=model_seed, n_jobs=1)
    X_fit, y_fit = X[fit_idx], y[fit_idx]
    X_eval = X[eval_idx]
    fit_params = group_fit_params(pipeline, groups[fit_idx])
    start = time.perf_counter()
    pipeline.fit(X_fit, y_fit, **fit_params)
    fit_seconds = time.perf_counter() - start
    probabilities = pipeline.predict_proba(X_eval)
    scores = compute_metrics(y[eval_idx], pipeline.classes_[probabilities.argmax(axis=1)], probabilities)
    timing = []
    for idx in timing_indices:
        batch = X_eval[idx:idx + 1]
        start = time.perf_counter_ns()
        pipeline.predict_proba(batch)
        timing.append((time.perf_counter_ns() - start) / 1e6)
    return {
        "model": candidate["label"],
        **scores,
        "fit_seconds": fit_seconds,
        "embedding_only_predict_ms_per_image_median": float(np.median(timing[warmup:])) if timing else None,
        "timed_images": len(timing[warmup:]),
    }


def run(plan_path: Path, output: Path) -> None:
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    design = plan["cv"]
    if config.using_dev_split():
        raise ValueError("G10 yalnızca resmî A9 train bölmesinde çalışır.")
    start = time.perf_counter()
    with forbid_splits("val", "test"):
        X, y, index = load_split("train")
        groups = index["group_id"].to_numpy()
        if X.shape != (plan["n_train"], plan["n_features"]) or len(np.unique(groups)) != plan["n_groups"]:
            raise ValueError("G10 train boyutları önceden kaydedilen planla uyuşmuyor.")
        if make_manifest(X, y, groups)[SCIENTIFIC_HASH] != plan[SCIENTIFIC_HASH]:
            raise ValueError("G10 bilimsel protokolü doğrulanamadı.")
        best = best_configs(MODEL_NAMES).sort_values(["f1_macro_mean", "model"], ascending=[False, True])
    candidates = best.assign(label=best["model"]).to_dict("records")
    pair = [
        {"model": row["model"], "method": row["method"], "search_seed": row["seed"],
         "zero_based_trial": row["trial"], "params": json.loads(row["params"])}
        for row in candidates[:2]
    ]
    if pair != plan["b5_pair"]:
        raise ValueError("G10 en iyi iki aday kaydedilmiş B5 planıyla uyuşmuyor.")
    dummy = [
        {"model": "dummy", "label": f"dummy_{strategy}", "params": json.dumps({"strategy": strategy})}
        for strategy in ("most_frequent", "stratified")
    ]

    output.mkdir(parents=True, exist_ok=False)
    env = collect_environment(n_jobs=design["other_repeats_n_jobs"])
    checkpoint_paths = []
    for seed in design["cv_seeds"]:
        repeat_start = time.perf_counter()
        timing_repeat = seed == design["timing_repeat_seed"]
        selected = candidates + dummy if timing_repeat else candidates[:2]
        jobs = design["timing_repeat_n_jobs"] if timing_repeat else design["other_repeats_n_jobs"]
        folds = cv_folds(y, groups, cv_seed=seed, n_splits=design["n_splits"])
        if not np.array_equal(np.sort(np.concatenate([eval_idx for _, eval_idx in folds])), np.arange(len(y))):
            raise ValueError("Her train görüntüsü tekrarda bir kez doğrulama örneği olmalı.")
        tasks = []
        identifiers = []
        for number, (fit_idx, eval_idx) in enumerate(folds, start=1):
            if np.intersect1d(groups[fit_idx], groups[eval_idx]).size or np.intersect1d(fit_idx, eval_idx).size:
                raise ValueError(f"Dış kat çakışması: {seed}/{number}.")
            fold_hash = hashlib.sha256(eval_idx.astype("<i8").tobytes()).hexdigest()
            warmup = design["timing_warmup_rows_per_fold"]
            sample_size = warmup + design["timing_rows_per_fold"]
            sample = np.random.default_rng(seed * 100 + number).choice(len(eval_idx), sample_size, replace=False)
            for candidate in selected:
                tasks.append(delayed(fold_metrics)(
                    candidate, X, y, groups, fit_idx, eval_idx, design["model_seed"],
                    sample if timing_repeat else [], warmup,
                ))
                identifiers.append({
                    "cv_seed": seed, "fold": number, "n_fit": len(fit_idx), "n_eval": len(eval_idx),
                    "eval_index_sha256": fold_hash, "n_jobs": jobs,
                })
        print(f"CV seed {seed} | {len(tasks)} fit | n_jobs={jobs}", flush=True)
        with (
            forbid_splits("val", "test"),
            threadpool_limits(limits=design["native_threads"]),
            parallel_config(backend="loky", inner_max_num_threads=design["native_threads"]),
        ):
            measured = Parallel(n_jobs=jobs)(tasks)
        repeat = pd.DataFrame([key | score for key, score in zip(identifiers, measured, strict=True)])
        path = output / f"repeat_{seed}.csv"
        repeat.to_csv(path, index=False)
        checkpoint_paths.append(path)
        print(f"CV seed {seed} tamamlandı | {time.perf_counter() - repeat_start:.2f} s", flush=True)
    pd.concat([pd.read_csv(path) for path in checkpoint_paths], ignore_index=True).to_csv(
        output / "fixed_cv_folds.csv", index=False,
    )
    record = {
        "plan_sha256": hashlib.sha256(plan_path.read_bytes()).hexdigest(),
        "elapsed_seconds": time.perf_counter() - start,
        "n_top_level_fits": sum(len(pd.read_csv(path)) for path in checkpoint_paths),
        "environment": env,
    }
    (output / "fixed_cv_run.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=Path("results/g10/cv_plan.json"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.plan, args.out)
