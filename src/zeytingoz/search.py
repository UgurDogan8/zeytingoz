"""Grid, Random ve Optuna TPE aramaları ve kesintiye dayanıklı sonuç kaydı."""
from __future__ import annotations

import csv
import json
import logging
import math
import os
import re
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
from .environment import ENVIRONMENT_NAME, collect_environment, environment_differences, read_environments
from .metrics import METRIC_NAMES
from .models import MODEL_NAMES
from .objective import N_SPLITS, OPTIMIZATION_METRIC, RESULT_COLUMNS, cv_folds, evaluate, make_row
from .protocol import (
    DIRECTION, MANIFEST_NAME, METHODS, SCIENTIFIC_HASH, TPE_OPTIONS, data_provenance, make_manifest,
    method_seeds, n_startup, protocol_hash, read_manifest,
)
from .search_spaces import budget, grid_points, params_in_space, sample_random, suggest_optuna

log = logging.getLogger("zeytingoz")


def results_root() -> Path:
    return config.RESULTS_DIR / ("smoke" if config.using_dev_split() else "hpo")


def results_path(method: str, out_dir: Path | None = None) -> Path:
    directory = Path(out_dir) if out_dir is not None else results_root() / method
    return directory / f"{method}_results.csv"


def read_method_manifest(out_dir: Path, method: str) -> dict:
    manifest = read_manifest(out_dir / MANIFEST_NAME)
    if manifest.get("method") != method:
        raise ValueError(f"{out_dir}: dizin {manifest.get('method')!r} yöntemine ait; istenen {method}.")
    runs = manifest.get("runs")
    if (not isinstance(runs, list) or any(
        not isinstance(run, dict) or not isinstance(run.get("environment_hash"), str) for run in runs
    )):
        raise ValueError(f"{out_dir}: koşu provenance kayıtları geçersiz.")
    return manifest


def _atomic_write(path: Path, write) -> None:
    """Okuyucu bir önceki veya yeni tam dosyayı görür. Yarım satır yazılmaz."""
    handle = NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=path.parent,
                                prefix=".hpo-tmp-", delete=False)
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
        datetime.fromisoformat(row["timestamp"])
        metrics = [float(row[f"{metric}_{part}"]) for metric in METRIC_NAMES for part in ("mean", "std")]
        folds = json.loads(row["fold_f1_macro"])
        times = [float(row[field]) for field in ("fit_seconds", "wall_seconds")]
        return (isinstance(folds, list) and len(folds) == N_SPLITS
                and all(type(score) in (int, float) for score in folds)
                and all(math.isfinite(score) and 0 <= score <= 1 for score in [*metrics, *folds])
                and all(math.isfinite(t) and t >= 0 for t in times)
                and math.isclose(float(row[OPTIMIZATION_METRIC]), float(np.mean(folds)), abs_tol=1e-6)
                and math.isclose(float(row["f1_macro_std"]), float(np.std(folds)), abs_tol=1e-6))
    except (KeyError, OverflowError, TypeError, ValueError):
        return False


def _row_key(row: dict, method: str, identity: str) -> tuple[str, int, int]:
    if row.get(SCIENTIFIC_HASH) != identity:
        raise ValueError(f"CSV/Optuna satırının {SCIENTIFIC_HASH} değeri yok veya uyuşmuyor")
    if not re.fullmatch(r"[0-9a-f]{64}", row.get("environment_hash") or ""):
        raise ValueError("CSV/Optuna satırının environment_hash değeri geçersiz")
    resumed = str(row.get("resumed"))
    if resumed not in ("True", "False") or (method != "bayes" and resumed != "False"):
        raise ValueError("CSV/Optuna satırının resumed değeri geçersiz")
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
                raise ValueError(f"Beklenen protokol CSV şeması/{SCIENTIFIC_HASH} sütunu eksik")
            for row in reader:
                if None in row:
                    raise ValueError("CSV sütun sayısı geçersiz")
                key = _row_key(row, method, identity)
                if key in rows:
                    raise ValueError(f"Yinelenen trial {key}")
                rows[key] = row
    except (csv.Error, KeyError, OSError, TypeError, ValueError) as exc:
        raise ValueError(f"{path}: {exc}. Mevcut dosya korundu.") from exc
    return rows


def _write_results(path: Path, rows: dict) -> None:
    def write(handle):
        writer = csv.DictWriter(handle, fieldnames=RESULT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows.values())

    _atomic_write(path, write)


def _write_json(path: Path, content: dict) -> None:
    _atomic_write(path, lambda handle: json.dump(content, handle, ensure_ascii=False, indent=2, sort_keys=True))


def deterministic_points(method: str, model: str, seed: int) -> list[dict]:
    if method == "grid":
        return grid_points(model)
    rng = np.random.Generator(np.random.PCG64(seed))
    return [sample_random(model, rng) for _ in range(budget(model))]


def check_deterministic_rows(rows: dict, method: str) -> None:
    sequences = {}
    for (model, seed, trial), row in rows.items():
        if (model, seed) not in sequences:
            sequences[model, seed] = deterministic_points(method, model, seed)
        params = json.loads(row["params"])
        expected = sequences[model, seed][trial]
        # Farklı platformlardaki libm/NumPy yuvarlamasını tolere et. Kategoriler ve tamsayılar tam eşleşir.
        if any(
            not math.isclose(params[name], value, rel_tol=1e-12) if isinstance(value, float) and method == "random"
            else params[name] != value for name, value in expected.items()
        ):
            raise ValueError(f"{method}/{model}/seed={seed}/trial={trial}: kayıtlı parametreler beklenen sırayla uyuşmuyor.")


def storage_url(db: Path) -> str:
    return f"sqlite:///{db.resolve().as_posix()}"


@contextmanager
def readonly_storage(db: Path):
    storage = optuna.storages.RDBStorage(f"sqlite:///{db.resolve().as_uri()}?mode=ro&uri=true",
                                        skip_table_creation=True)
    try:
        yield storage
    finally:
        storage.remove_session()
        storage.engine.dispose()


def study_summaries(storage, identity: str) -> dict:
    summaries = optuna.get_all_study_summaries(storage, include_best_trial=False)
    expected_names = {f"{model}_seed{seed}" for model in MODEL_NAMES for seed in method_seeds("bayes")}
    for summary in summaries:
        if (summary.study_name not in expected_names or summary.user_attrs.get(SCIENTIFIC_HASH) != identity
                or summary.direction.name.lower() != DIRECTION):
            raise ValueError(f"Optuna '{summary.study_name}' çalışma adı, yönü veya {SCIENTIFIC_HASH} geçersiz.")
    return {summary.study_name: summary for summary in summaries}


def stored_bayes_row(trial, model: str, seed: int, identity: str) -> dict:
    row = trial.user_attrs.get("result_row")
    if (not isinstance(row, dict) or set(row) != set(RESULT_COLUMNS) or not valid_scores(row)
            or _row_key(row, "bayes", identity) != (model, seed, trial.number)
            or json.loads(row["params"]) != trial.params
            or type(row["resumed"]) is not bool or row["resumed"] is not trial.user_attrs.get("resumed")
            or (trial.state == TrialState.COMPLETE and trial.value != float(row[OPTIMIZATION_METRIC]))):
        raise ValueError(f"Optuna {model}/seed={seed}/trial={trial.number}: geçersiz veya eksik sonuç kaydı.")
    return row


def same_result_row(csv_row: dict, db_row: dict) -> bool:
    return all(str(csv_row[key]) == str(db_row[key]) for key in RESULT_COLUMNS)


def _run_bayes(model, seed, n, score, rows, out_csv, db, trial_counts, identity, environments):
    name = f"{model}_seed{seed}"
    previous_trials = trial_counts.get(name, 0)
    # Kaydedilmeyen RNG akışını baştan başlatıp başlangıç noktalarını tekrarlama.
    sampler_seed = seed if not previous_trials else int(np.random.SeedSequence([seed, previous_trials]).generate_state(1)[0])
    sampler = optuna.samplers.TPESampler(seed=sampler_seed, n_startup_trials=n_startup(budget(model)), **TPE_OPTIONS)
    storage = storage_url(db)
    if name in trial_counts:
        study = optuna.load_study(study_name=name, storage=storage, sampler=sampler)
        if study.direction.name.lower() != DIRECTION:
            raise ValueError(f"Optuna '{name}' optimizasyon yönü uyuşmuyor.")
    else:
        study = optuna.create_study(study_name=name, storage=storage, direction=DIRECTION, sampler=sampler)
        study.set_user_attr(SCIENTIFIC_HASH, identity)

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
    check_row_environments(saved, environments)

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
        resumed = bool(previous_trials)
        trial.set_user_attr("resumed", resumed)
        trial.set_user_attr("sampler_seed", sampler_seed)
        params = suggest_optuna(model, trial)
        row = score(params, trial.number, resumed)
        trial.set_user_attr("result_row", row)
        study.tell(trial, row[OPTIMIZATION_METRIC])
        rows[model, seed, trial.number] = row
        _write_results(out_csv, rows)


def check_row_environments(rows: dict, environments: dict) -> None:
    unknown = {row["environment_hash"] for row in rows.values()} - environments.keys()
    if unknown:
        raise ValueError(f"Sonuçların ortam kaydı eksik: {', '.join(sorted(unknown))}.")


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
    run_batch(method, [model], [seed], X, y, groups, out_csv=out_csv, n_jobs=n_jobs,
              max_trials=max_trials, out_dir=out_dir)


def run_batch(method, models, seeds, X, y, groups, *, out_csv: Path | None = None,
              n_jobs: int = 1, max_trials: int | None = None, out_dir: Path | None = None) -> None:
    """Bir yöntem için komut bitene kadar çıktı dizinini tek yazara ayırır."""
    if (method not in METHODS or not models or len(models) != len(set(models))
            or not set(models).issubset(MODEL_NAMES) or not seeds or len(seeds) != len(set(seeds))
            or not set(seeds).issubset(method_seeds(method))):
        raise ValueError(f"Geçersiz yöntem/model/seed: {method}/{models}/{seeds}.")
    if max_trials is not None and max_trials < 1:
        raise ValueError("max_trials pozitif olmalı.")

    if out_dir is None:
        out_dir = Path(out_csv).parent if out_csv is not None else results_root() / method
    out_dir = Path(out_dir).resolve()
    out_csv = Path(out_csv or results_path(method, out_dir)).resolve()
    if out_csv.parent != out_dir or out_csv.suffix != ".csv" or any(
        out_csv == results_path(other, out_dir) for other in METHODS if other != method
    ):
        raise ValueError("out_csv aynı çıktı dizininde ve yönteme ait bir CSV olmalı.")

    manifest = make_manifest(X, y, groups)
    identity = manifest[SCIENTIFIC_HASH]
    provenance = data_provenance()
    environment = collect_environment(n_jobs)
    environment_hash = protocol_hash(environment)
    manifest_path = out_dir / MANIFEST_NAME
    environment_path = out_dir / ENVIRONMENT_NAME
    db = out_dir / "optuna.db"
    out_dir.mkdir(parents=True, exist_ok=True)

    with _run_lock(out_dir):
        if manifest_path.exists():
            previous = read_method_manifest(out_dir, method)
            if previous[SCIENTIFIC_HASH] != identity:
                changed = [key for key in sorted(previous["protocol"].keys() | manifest["protocol"].keys())
                           if previous["protocol"].get(key) != manifest["protocol"].get(key)]
                raise ValueError(f"HPO protokolü uyuşmuyor ({', '.join(changed)}). Yeni çıktı dizini kullanın. "
                                 f"Mevcut={previous[SCIENTIFIC_HASH]}, beklenen={identity}")
            if previous.get("csv") != out_csv.name:
                raise ValueError(f"{out_dir}: sonuç CSV adı uyuşmuyor.")
            previous_runs = previous["runs"]
            environments = read_environments(environment_path)
        else:
            if (out_csv.exists() or any(out_dir.glob("*_results.csv")) or db.exists()):
                raise ValueError("Protokol manifesti bulunamadı. Eski sonuçlar korundu. Yeni çıktı dizini kullanın.")
            # İlk manifest yazılmadan kesilen koşunun ortam dosyası varsa koru.
            previous_runs = []
            environments = read_environments(environment_path) if environment_path.exists() else {}

        if any(request["environment_hash"] not in environments for request in previous_runs):
            raise ValueError(f"{out_dir}: geçmiş koşunun ortam kaydı eksik.")
        rows = read_result_rows(out_csv, method, identity)
        check_row_environments(rows, environments)
        if method != "bayes":
            check_deterministic_rows(rows, method)
        elif db.exists():
            optuna.logging.set_verbosity(optuna.logging.WARNING)
            trial_counts = {name: summary.n_trials for name, summary in
                            study_summaries(storage_url(db), identity).items()}
        else:
            trial_counts = {}
        if method == "bayes" and any(f"{model}_seed{seed}" not in trial_counts for model, seed, _ in rows):
            raise ValueError(f"{out_csv}: CSV'de protokolü doğrulanmış Optuna çalışması olmayan trial var.")

        if previous_runs and previous_runs[-1]["environment_hash"] != environment_hash:
            old_hash = previous_runs[-1]["environment_hash"]
            differences = environment_differences(environments[old_hash], environment)
            log.warning("HPO devam ortamı değişti (%s → %s): %s", old_hash[:12], environment_hash[:12],
                        ", ".join(differences))
        if environment_hash not in environments:
            environments[environment_hash] = environment
            _write_json(environment_path, environments)
        manifest.update(method=method, csv=out_csv.name, runs=previous_runs)
        folds = cv_folds(y, groups)
        log.info("HPO bilimsel protokolü %s | %s", identity, out_dir)

        for seed in seeds:
            for model in models:
                n = budget(model) if max_trials is None else min(budget(model), max_trials)
                manifest["runs"].append({
                    "model": model, "seed": seed, "max_trials": max_trials, "target_trials": n,
                    "requested_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "environment_hash": environment_hash, "data_provenance": provenance,
                })
                _write_json(manifest_path, manifest)

                def score(params: dict, trial: int, resumed: bool = False) -> dict:
                    scores = evaluate(model, params, X, y, groups, n_jobs=n_jobs, folds=folds)
                    row = make_row(method, model, seed, trial, params, scores, identity, environment_hash, resumed)
                    if set(row) != set(RESULT_COLUMNS) or not valid_scores(row):
                        raise ValueError(f"{method}/{model}/seed={seed}/trial={trial}: amaç fonksiyonu geçersiz skor üretti.")
                    log.info(
                        "[%s/%s/seed=%s] trial=%s | bütçe=%s | f1=%.4f ± %.4f (%.1f sn)",
                        method, model, seed, trial, n, scores[OPTIMIZATION_METRIC],
                        scores["f1_macro_std"], scores["wall_seconds"],
                    )
                    return row

                if method == "bayes":
                    optuna.logging.set_verbosity(optuna.logging.WARNING)
                    _run_bayes(model, seed, n, score, rows, out_csv, db, trial_counts, identity, environments)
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
