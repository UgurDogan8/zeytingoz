"""Arama sonuçlarının (results/hpo/<yöntem>/) ortak analizi.

Streamlit'teki "Model Karşılaştırma ve HPO Laboratuvarı" sekmesi ve Ömer'in arama
stratejisi karşılaştırması (B3) aynı fonksiyonları kullanır. İstatistiksel testler burada yok.

Grid'in adil gösterimi: Grid noktalarının deneme sırası sabit (parametre sırası), bu yüzden
"o ana kadarki en iyi skor" eğrisi o sıraya bağlıdır. grid_permutations=k verildiğinde mevcut
grid sonuçları config.SEEDS'in ilk k seed'iyle k rastgele sıraya sokulur; her sıranın eğrisi
çıkarılıp Random/Bayes'teki seed'ler gibi ortalama ± std alınır. Yeni deneme yapılmaz.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import optuna
from sqlalchemy.exc import SQLAlchemyError

from . import config

from .environment import ENVIRONMENT_NAME, environment_differences, read_environments
from .models import MODEL_NAMES
from .objective import RESULT_COLUMNS
from .protocol import MANIFEST_NAME, METHODS, SCIENTIFIC_HASH, method_seeds
from .search import (
    check_deterministic_rows, check_row_environments, read_method_manifest, read_result_rows,
    readonly_storage, results_path, results_root, same_result_row, stored_bayes_row,
    study_summaries, valid_scores,
)
from .search_spaces import budget

log = logging.getLogger("zeytingoz")
METHOD_ORDER = METHODS
METRIC = "f1_macro_mean"


def grid_note(grid_permutations: int) -> str:
    if grid_permutations:
        return f"Grid eğrisi, grid noktalarının {grid_permutations} rastgele sırasının ortalamasıdır."
    return "Grid eğrisi, grid noktalarının sabit (parametre) sırasına bağlıdır."


@dataclass
class SearchResults:
    scientific_hash: str | None = None
    rows: dict = field(default_factory=dict)
    bayes_counts: dict = field(default_factory=dict)
    issues: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def frame(self) -> pd.DataFrame:
        frame = pd.DataFrame(
            [row for rows in self.rows.values() for row in rows.values()], columns=RESULT_COLUMNS
        )
        for key in ("seed", "trial", "fit_seconds", "wall_seconds", *(
            col for col in RESULT_COLUMNS if col.endswith(("_mean", "_std"))
        )):
            frame[key] = pd.to_numeric(frame[key])
        frame["resumed"] = frame["resumed"].eq("True")
        return frame


def method_directories(base: Path) -> dict[str, Path]:
    if any(base.glob("*_results.csv")) or (base / MANIFEST_NAME).exists() or (base / "optuna.db").exists():
        raise ValueError(f"{base}: eski veya düz sonuç yapısı. Üç yöntem alt dizinini içeren HPO kökünü verin.")
    return {method: base / method for method in METHODS}


def _bayes_complete(db, identity, csv_rows, environments, results):
    if not db.exists():
        results.issues.append(f"bayes: {db} yok")
        return {}
    verified = {}
    with readonly_storage(db) as storage:
        for name in study_summaries(storage, identity):
            model, seed_text = name.split("_seed")
            seed = int(seed_text)
            study = optuna.load_study(study_name=name, storage=storage)
            complete = {}
            for trial in study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.COMPLETE,)):
                key = model, seed, trial.number
                complete[key] = stored_bayes_row(trial, model, seed, identity)
            check_row_environments(complete, environments)
            if len(complete) > budget(model):
                raise ValueError(f"{name}: tamamlanmış Optuna denemeleri tam bütçeyi aşıyor.")
            results.bayes_counts[model, seed] = len(complete)
            current = {key: row for key, row in csv_rows.items() if key[:2] == (model, seed)}
            matched = {key: row for key, row in current.items()
                       if key in complete and same_result_row(row, complete[key])}
            if complete.keys() != matched.keys() or current.keys() != matched.keys():
                results.issues.append(f"bayes/{model}/seed={seed}: Optuna ve CSV kayıtları uyuşmuyor.")
            verified.update(matched)
        for model, seed in sorted({key[:2] for key in csv_rows} - results.bayes_counts.keys()):
            results.issues.append(f"bayes/{model}/seed={seed}: CSV denemelerinin Optuna çalışması yok.")
    return verified


def inspect_search_results(directories: dict[str, Path], *, bayes_db: Path | None = None) -> SearchResults:
    """Yalnızca uyumlu manifestlerden geçmiş, tamamlanmış satırları bir araya getirir."""
    results = SearchResults()
    used_environments = {}
    for method, directory in directories.items():
        path = results_path(method, directory)
        manifest_path = directory / MANIFEST_NAME
        db = bayes_db if method == "bayes" and bayes_db is not None else directory / "optuna.db"
        if not manifest_path.exists():
            if any(directory.glob("*_results.csv")) or db.exists():
                raise ValueError(f"{directory}: {MANIFEST_NAME} yok. Eski veya hash'siz sonuçlar kullanılamaz.")
            results.issues.append(f"{method}: {path} yok")
            continue
        manifest = read_method_manifest(directory, method)
        identity = manifest[SCIENTIFIC_HASH]
        if results.scientific_hash is not None and results.scientific_hash != identity:
            raise ValueError(f"{directory}: farklı {SCIENTIFIC_HASH} ({identity} ≠ {results.scientific_hash}).")
        results.scientific_hash = identity
        name = manifest.get("csv")
        if not isinstance(name, str) or Path(name).name != name or Path(name).suffix != ".csv":
            raise ValueError(f"{manifest_path}: sonuç CSV adı geçersiz.")
        path = directory / name
        rows = read_result_rows(path, method, identity)
        environments = read_environments(directory / ENVIRONMENT_NAME)
        check_row_environments(rows, environments)
        if any(run["environment_hash"] not in environments for run in manifest["runs"]):
            raise ValueError(f"{manifest_path}: koşu ortam kaydı eksik.")
        for row in rows.values():
            key = row["environment_hash"]
            _, methods = used_environments.setdefault(key, (environments[key], set()))
            methods.add(method)
        has_csv = path.exists()
        if not has_csv:
            results.issues.append(f"{method}: {path} yok")
        valid = {key: row for key, row in rows.items() if valid_scores(row)}
        for model, seed, trial in sorted(rows.keys() - valid.keys()):
            results.issues.append(f"{method}/{model}/seed={seed}/trial={trial}: bozuk veya eksik skor.")
        if method == "bayes":
            try:
                valid = _bayes_complete(db, identity, valid, environments, results)
            except (OSError, RuntimeError, SQLAlchemyError) as exc:
                raise ValueError(f"{db}: Optuna sonuçları okunamadı. {exc}") from exc
        else:
            check_deterministic_rows(rows, method)
        if has_csv:
            results.rows[method] = valid

    if len(used_environments) > 1:
        (reference_hash, (reference, reference_methods)), *others = sorted(used_environments.items())
        for new_hash, (environment, methods) in others:
            differences = ", ".join(environment_differences(reference, environment))
            results.warnings.append(
                f"HPO ortamları farklı ({'/'.join(sorted(reference_methods))} {reference_hash[:12]} → "
                f"{'/'.join(sorted(methods))} {new_hash[:12]}): {differences}"
            )
    return results


def expected_trials(models: list[str], max_trials: int | None = None) -> dict[tuple[str, str, int], int]:
    return {(method, model, seed): budget(model) if max_trials is None else min(budget(model), max_trials)
            for method in METHODS for model in models for seed in method_seeds(method)}


def budget_issues(results: SearchResults, models: list[str], max_trials: int | None = None) -> list[str]:
    issues = []
    for (method, model, seed), n in expected_trials(models, max_trials).items():
        if method not in results.rows:
            continue
        got = {trial for mo, s, trial in results.rows[method] if (mo, s) == (model, seed)}
        key = f"{method}/{model}/seed={seed}"
        if method == "bayes":
            count = results.bayes_counts.get((model, seed))
            if count is None:
                issues.append(f"{key}: optuna.db'de '{model}_seed{seed}' çalışması yok")
            elif count < n:
                issues.append(f"{key}: optuna.db'de {count}/{n} tamamlanmış deneme")
            if len(got) != n:
                issues.append(f"{key}: {len(got)}/{n} doğrulanmış deneme")
        else:
            lacking = set(range(n)) - got
            if lacking:
                listed = ", ".join(map(str, sorted(lacking)[:10]))
                if len(lacking) > 10:
                    listed += f" ... (+{len(lacking) - 10})"
                issues.append(f"{key}: {n - len(lacking)}/{n} deneme; eksik trial: {listed}")
            if len(got) > n:
                issues.append(f"{key}: beklenen {n}, bulunan {len(got)} deneme (fazla)")
    return issues


def load_search_results(results_dir: str | Path | None = None) -> pd.DataFrame:
    """Grafik ve özetler için doğrulanmış satırlar ve görünür uyarılar."""
    base = Path(results_dir) if results_dir is not None else results_root()
    results = inspect_search_results(method_directories(base))
    warnings = results.issues + budget_issues(results, MODEL_NAMES) + results.warnings
    for warning in warnings:
        log.warning(warning)
    frame = results.frame()
    frame.attrs["warnings"] = warnings
    frame.attrs[SCIENTIFIC_HASH] = results.scientific_hash
    return frame


def _ordered(methods) -> list[str]:
    return [m for m in METHOD_ORDER if m in set(methods)] + sorted(set(methods) - set(METHOD_ORDER))


def run_sequences(df: pd.DataFrame, model: str, metric: str = METRIC, grid_permutations: int = 5) -> list[dict]:
    """Her "koşu" için deneme sırasıyla skorlar: [{method, run, scores (np.ndarray)}].

    Random / Bayes: her seed bir koşu (deneme numarasına göre sıralı).
    Grid: grid_permutations > 0 ise sonuçların config.SEEDS[:k] ile k rastgele sırası, yoksa sabit sıra.
    """
    if grid_permutations > len(config.SEEDS):
        raise ValueError(f"grid_permutations en fazla {len(config.SEEDS)} (config.SEEDS) olabilir.")
    runs = []
    sub = df[df["model"] == model]
    for (method, seed), g in sub.groupby(["method", "seed"], sort=False):
        scores = g.sort_values("trial")[metric].to_numpy(dtype=float)
        if method == "grid" and grid_permutations:
            for s in config.SEEDS[:grid_permutations]:
                perm = np.random.default_rng(s).permutation(len(scores))
                runs.append({"method": method, "run": f"perm{s}", "scores": scores[perm]})
        else:
            runs.append({"method": method, "run": f"seed{seed}", "scores": scores})
    return runs


def best_so_far(df: pd.DataFrame, model: str, metric: str = METRIC, grid_permutations: int = 5) -> pd.DataFrame:
    """"O ana kadarki en iyi skor - deneme sayısı" eğrisi, uzun biçimde.

    Sütunlar: method, trial (1'den), mean, std, n_runs. Koşuların ortalaması ve std'si
    (std: ddof=0; tek koşuda 0). Eksik koşular (yarıda kalmış arama) o denemede sayılmaz.
    """
    rows = []
    for r in run_sequences(df, model, metric, grid_permutations):
        for i, best in enumerate(np.maximum.accumulate(r["scores"]), start=1):
            rows.append({"method": r["method"], "run": r["run"], "trial": i, "best": best})
    if not rows:
        return pd.DataFrame(columns=["method", "trial", "mean", "std", "n_runs"])
    long = pd.DataFrame(rows)
    out = (long.groupby(["method", "trial"])["best"].agg(mean="mean", std=lambda s: float(np.std(s)), n_runs="size")
           .reset_index())
    out["method"] = pd.Categorical(out["method"], _ordered(out["method"]), ordered=True)
    return out.sort_values(["method", "trial"]).reset_index(drop=True).assign(method=lambda d: d["method"].astype(str))


def summary_table(df: pd.DataFrame, metric: str = METRIC, grid_permutations: int = 5) -> pd.DataFrame:
    """Yöntem x model özeti. Her satır bir (model, yöntem):

    best_mean / best_std  : koşuların en iyi skorunun ortalaması / std'si
    trials_to_best        : en iyi skora ilk ulaşılan deneme (1'den), koşu ortalaması
                            (grid'de rastgele sıralar üzerinden)
    n_trials              : koşu başına deneme sayısı (bütçe kontrolü)
    fit_seconds / wall_seconds : koşu başına toplam süre, koşu (seed) ortalaması
    n_runs                : seed (grid'de 1) sayısı
    """
    rows = []
    for model in df["model"].unique():
        seqs = run_sequences(df, model, metric, grid_permutations)
        for method in _ordered(df.loc[df["model"] == model, "method"]):
            mseqs = [r["scores"] for r in seqs if r["method"] == method]
            sub = df[(df["model"] == model) & (df["method"] == method)]
            per_seed = sub.groupby("seed").agg(best=(metric, "max"), n=(metric, "size"),
                                               fit=("fit_seconds", "sum"), wall=("wall_seconds", "sum"))
            rows.append({
                "model": model, "method": method,
                "best_mean": float(per_seed["best"].mean()), "best_std": float(np.std(per_seed["best"])),
                "trials_to_best": float(np.mean([int(np.argmax(s)) + 1 for s in mseqs])),
                "n_trials": float(per_seed["n"].mean()),
                "fit_seconds": float(per_seed["fit"].mean()), "wall_seconds": float(per_seed["wall"].mean()),
                "n_runs": int(len(per_seed)),
            })
    table = pd.DataFrame(rows)
    if not table.empty and "resumed" in df:
        counts = df.groupby(["model", "method"])["resumed"].sum().rename("n_resumed")
        table = table.join(counts, on=["model", "method"])
    return table


def best_params(df: pd.DataFrame, model: str, metric: str = METRIC) -> pd.DataFrame:
    """Seçili model için her yöntemin bulduğu en iyi konfigürasyon (tüm seed'ler içinde)."""
    sub = df[df["model"] == model]
    if sub.empty:
        return pd.DataFrame(columns=["method", metric, "seed", "trial", "params"])
    best = sub.loc[sub.groupby("method")[metric].idxmax(), ["method", metric, "seed", "trial", "params"]]
    best["params"] = best["params"].map(lambda p: json.dumps(json.loads(p), ensure_ascii=False, sort_keys=True))
    best["method"] = pd.Categorical(best["method"], _ordered(best["method"]), ordered=True)
    return best.sort_values("method").reset_index(drop=True).assign(method=lambda d: d["method"].astype(str))
