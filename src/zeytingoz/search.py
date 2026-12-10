"""Grid, Random ve Optuna TPE aramaları ve kesintiye dayanıklı sonuç kaydı."""
from __future__ import annotations

import csv
import json
import logging
import math
import os
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import optuna
import pandas as pd
from filelock import FileLock, Timeout
from optuna.trial import TrialState

from . import config
from .metrics import METRIC_NAMES
from .models import MODEL_NAMES
from .objective import N_SPLITS, OPTIMIZATION_METRIC, RESULT_COLUMNS, cv_folds, evaluate, make_row
from .protocol import DIRECTION, MANIFEST_NAME, TPE_MULTIVARIATE, make_manifest, method_seeds, n_startup, read_manifest
from .search_spaces import budget, grid_points, params_in_space, sample_random, suggest_optuna

log = logging.getLogger("zeytingoz")
METHODS = ["grid", "random", "bayes"]


def results_path(method: str, out_dir: Path | None = None) -> Path:
    return Path(out_dir or config.RESULTS_DIR) / f"{method}_results.csv"


def _atomic_write(path: Path, write) -> None:
    """Okuyucu bir önceki veya yeni tam dosyayı görür. Yarım satır yazılmaz."""
    handle = NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False)
    tmp = Path(handle.name)
    try:
        with handle:
            write(handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
        if os.name == "posix":
            fd = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
    finally:
        tmp.unlink(missing_ok=True)


@contextmanager
def _run_lock(out_dir: Path):
    try:
        with FileLock(out_dir / ".hpo.lock", timeout=0):
            yield
    except Timeout as exc:
        raise ValueError(f"{out_dir}: aynı çıktı dizininde başka bir HPO yazarı çalışıyor.") from exc


def valid_scores(row: dict) -> bool:
    try:
        metrics = [float(row[f"{metric}_{part}"]) for metric in METRIC_NAMES for part in ("mean", "std")]
        folds = json.loads(row["fold_f1_macro"])
        times = [float(row[field]) for field in ("fit_seconds", "wall_seconds")]
        return (isinstance(folds, list) and len(folds) == N_SPLITS
                and all(type(score) in (int, float) for score in folds)
                and all(math.isfinite(score) and 0 <= score <= 1 for score in [*metrics, *folds])
                and all(math.isfinite(t) and t >= 0 for t in times)
                and math.isclose(float(row[OPTIMIZATION_METRIC]), float(np.mean(folds)), abs_tol=1e-6)
                and math.isclose(float(row["f1_macro_std"]), float(np.std(folds)), abs_tol=1e-6)
                and bool(row["timestamp"]))
    except (KeyError, OverflowError, TypeError, ValueError):
        return False


def _row_key(row: dict, method: str, identity: str) -> tuple[str, int, int]:
    if row.get("protocol_hash") != identity:
        raise ValueError("CSV/Optuna satırının protocol_hash değeri yok veya uyuşmuyor")
    model, seed, trial = row["model"], int(row["seed"]), int(row["trial"])
    if (row["method"] != method or model not in MODEL_NAMES or seed not in method_seeds(method)
            or trial < 0 or (method != "bayes" and trial >= budget(model))
            or not params_in_space(model, json.loads(row["params"]))):
        raise ValueError("Geçersiz yöntem, model, seed, trial veya parametreler")
    return model, seed, trial


def read_result_rows(path: Path, method: str, identity: str) -> dict:
    if not path.exists():
        return {}
    rows = {}
    try:
        with path.open(encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle, strict=True)
            if not reader.fieldnames or set(reader.fieldnames) != set(RESULT_COLUMNS) or len(reader.fieldnames) != len(RESULT_COLUMNS):
                raise ValueError("Beklenen protokol CSV şeması/protocol_hash sütunu eksik")
            for row in reader:
                if None in row:
                    raise ValueError("CSV sütun sayısı geçersiz")
                key = _row_key(row, method, identity)
                if key in rows:
                    raise ValueError(f"Yinelenen trial {key}")
                rows[key] = row
    except (csv.Error, KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{path}: {exc}. Mevcut dosya korundu.") from exc
    return rows


def _write_results(path: Path, rows: dict) -> None:
    def write(handle):
        writer = csv.DictWriter(handle, fieldnames=RESULT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows.values())

    _atomic_write(path, write)


def deterministic_points(method: str, model: str, seed: int) -> list[dict]:
    if method == "grid":
        return grid_points(model)
    rng = np.random.default_rng(seed)
    return [sample_random(model, rng) for _ in range(budget(model))]


def check_deterministic_rows(rows: dict, method: str) -> None:
    sequences = {}
    for (model, seed, trial), row in rows.items():
        if (model, seed) not in sequences:
            sequences[model, seed] = deterministic_points(method, model, seed)
        if json.loads(row["params"]) != sequences[model, seed][trial]:
            raise ValueError(f"{method}/{model}/seed={seed}/trial={trial}: kayıtlı parametreler beklenen sırayla uyuşmuyor.")


def storage_url(db: Path) -> str:
    return f"sqlite:///{db.resolve().as_posix()}"


def _study_trial_counts(db: Path, identity: str) -> dict[str, int]:
    if not db.exists():
        return {}
    summaries = optuna.get_all_study_summaries(storage_url(db), include_best_trial=False)
    for summary in summaries:
        if summary.user_attrs.get("protocol_hash") != identity:
            raise ValueError(f"Optuna '{summary.study_name}' protocol_hash değeri yok veya uyuşmuyor.")
    return {summary.study_name: summary.n_trials for summary in summaries}


def stored_bayes_row(trial, model: str, seed: int, identity: str) -> dict:
    row = trial.user_attrs.get("result_row")
    if (not isinstance(row, dict) or set(row) != set(RESULT_COLUMNS) or not valid_scores(row)
            or _row_key(row, "bayes", identity) != (model, seed, trial.number)
            or json.loads(row["params"]) != trial.params
            or (trial.state == TrialState.COMPLETE and trial.value != float(row[OPTIMIZATION_METRIC]))):
        raise ValueError(f"Optuna {model}/seed={seed}/trial={trial.number}: geçersiz veya eksik sonuç kaydı.")
    return row


def same_result_row(csv_row: dict, db_row: dict) -> bool:
    return all(str(csv_row[key]) == str(db_row[key]) for key in RESULT_COLUMNS)


def _run_bayes(model, seed, n, score, rows, out_csv, db, trial_counts, identity):
    name = f"{model}_seed{seed}"
    previous_trials = trial_counts.get(name, 0)
    # Kaydedilmeyen RNG akışını baştan başlatıp başlangıç noktalarını tekrarlama.
    sampler_seed = seed if not previous_trials else int(np.random.SeedSequence([seed, previous_trials]).generate_state(1)[0])
    sampler = optuna.samplers.TPESampler(seed=sampler_seed, n_startup_trials=n_startup(budget(model)),
                                        multivariate=TPE_MULTIVARIATE)
    storage = storage_url(db)
    if name in trial_counts:
        study = optuna.load_study(study_name=name, storage=storage, sampler=sampler)
        if study.direction.name.lower() != DIRECTION:
            raise ValueError(f"Optuna '{name}' optimizasyon yönü uyuşmuyor.")
    else:
        study = optuna.create_study(study_name=name, storage=storage, direction=DIRECTION, sampler=sampler)
        study.set_user_attr("protocol_hash", identity)

    # Önce her iki depoyu salt okunur doğrula. Tam sonuç varsa RUNNING trial'ı bitirilebilir.
    saved = {}
    running = []
    for trial in study.get_trials(deepcopy=False):
        if trial.state == TrialState.RUNNING:
            running.append(trial.number)
            if "result_row" not in trial.user_attrs:
                continue
        elif trial.state != TrialState.COMPLETE:
            continue
        saved[model, seed, trial.number] = stored_bayes_row(trial, model, seed, identity)

    current = {k: row for k, row in rows.items() if k[:2] == (model, seed)}
    if current.keys() - saved.keys():
        raise ValueError(f"{name}: CSV'de Optuna karşılığı olmayan trial var.")
    for key, row in current.items():
        if valid_scores(row) and not same_result_row(row, saved[key]):
            raise ValueError(f"{name}: CSV ve Optuna trial {key[2]} sonuçları uyuşmuyor.")
    if len(saved) > budget(model):
        raise ValueError(f"{name}: tamamlanmış Optuna denemeleri tam bütçeyi aşıyor.")
    for number in running:
        row = saved.get((model, seed, number))
        if row is None:
            study.tell(number, state=TrialState.FAIL)
        else:
            study.tell(number, row[OPTIMIZATION_METRIC])
    if current.keys() != saved.keys() or any(not valid_scores(row) for row in current.values()):
        rows.update(saved)
        _write_results(out_csv, rows)

    for _ in range(len(saved), n):
        trial = study.ask()
        params = suggest_optuna(model, trial)
        row = score(params, trial.number)
        trial.set_user_attr("result_row", row)
        study.tell(trial, row[OPTIMIZATION_METRIC])
        rows[model, seed, trial.number] = row
        _write_results(out_csv, rows)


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
    """Tek yöntem/model/seed için aynı bilimsel protokol altında güvenli devam eder."""
    if method not in METHODS or model not in MODEL_NAMES or seed not in method_seeds(method):
        raise ValueError(f"Geçersiz yöntem/model/seed: {method}/{model}/{seed}.")
    if max_trials is not None and max_trials < 1:
        raise ValueError("max_trials pozitif olmalı.")
    n = budget(model) if max_trials is None else min(budget(model), max_trials)
    out_dir = Path(out_dir or (Path(out_csv).parent if out_csv is not None else config.RESULTS_DIR)).resolve()
    out_csv = Path(out_csv or results_path(method, out_dir)).resolve()
    if out_csv.parent != out_dir or out_csv.suffix != ".csv" or any(
        out_csv == results_path(other, out_dir) for other in METHODS if other != method
    ):
        raise ValueError("out_csv aynı çıktı dizininde ve yönteme ait bir CSV olmalı.")
    manifest = make_manifest(X, y, groups)
    identity = manifest["protocol_hash"]
    manifest_path = out_dir / MANIFEST_NAME
    db = out_dir / "optuna.db"
    out_dir.mkdir(parents=True, exist_ok=True)

    with _run_lock(out_dir):
        paths = {results_path(m, out_dir): m for m in METHODS}
        paths[out_csv] = method
        previous_runs = []
        if manifest_path.exists():
            previous = read_manifest(manifest_path)
            if previous["protocol_hash"] != identity:
                changed = [k for k in sorted(previous["protocol"].keys() | manifest["protocol"].keys())
                           if previous["protocol"].get(k) != manifest["protocol"].get(k)]
                raise ValueError(f"HPO protokolü uyuşmuyor ({', '.join(changed)}). Yeni çıktı dizini kullanın. "
                                 f"Mevcut={previous['protocol_hash']}, beklenen={identity}")
            previous_runs = previous.get("runs", [])
        elif any(path.exists() for path in (*paths, db)):
            raise ValueError("Protokol manifesti bulunamadı. Eski sonuçlar korundu. Yeni çıktı dizini kullanın.")

        all_rows = {path: read_result_rows(path, m, identity) for path, m in paths.items()}
        for path, m in paths.items():
            if m != "bayes":
                check_deterministic_rows(all_rows[path], m)
        trial_counts = _study_trial_counts(db, identity)
        for path, m in paths.items():
            if m == "bayes" and any(f"{mo}_seed{s}" not in trial_counts for mo, s, _ in all_rows[path]):
                raise ValueError(f"{path}: CSV'de protokolü doğrulanmış Optuna çalışması olmayan trial var.")
        request = {"method": method, "model": model, "seed": seed, "n_jobs": n_jobs,
                   "max_trials": max_trials, "target_trials": n, "csv": out_csv.name,
                   "requested_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        manifest["runs"] = [*previous_runs, request]
        _atomic_write(manifest_path, lambda handle: json.dump(manifest, handle, ensure_ascii=False, indent=2, sort_keys=True))
        log.info(f"HPO protokolü {identity} | {out_dir}")
        rows = all_rows[out_csv]
        folds = cv_folds(y, groups)

        def score(params: dict, trial: int) -> dict:
            scores = evaluate(model, params, X, y, groups, n_jobs=n_jobs, folds=folds)
            row = make_row(method, model, seed, trial, params, scores, identity)
            if set(row) != set(RESULT_COLUMNS) or not valid_scores(row):
                raise ValueError(f"{method}/{model}/seed={seed}/trial={trial}: amaç fonksiyonu geçersiz skor üretti.")
            log.info(f"[{method}/{model}/seed={seed}] trial={trial} | bütçe={n} | "
                     f"f1={scores[OPTIMIZATION_METRIC]:.4f} ± {scores['f1_macro_std']:.4f} "
                     f"({scores['wall_seconds']:.1f} sn)")
            return row

        if method == "bayes":
            optuna.logging.set_verbosity(optuna.logging.WARNING)
            _run_bayes(model, seed, n, score, rows, out_csv, db, trial_counts, identity)
        else:
            for trial, params in enumerate(deterministic_points(method, model, seed)[:n]):
                key = model, seed, trial
                if key not in rows or not valid_scores(rows[key]):
                    rows[key] = score(params, trial)
                    _write_results(out_csv, rows)


def best_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Her (yöntem, model, seed) için en iyi denemeyi döndürür."""
    idx = df.groupby(["method", "model", "seed"])[OPTIMIZATION_METRIC].idxmax()
    out = df.loc[idx].copy()
    out["params"] = out["params"].map(json.loads)
    return out.reset_index(drop=True)
