"""Ortak amaç fonksiyonu: Grid, Random ve Bayes aramalarının üçü de bunu çağırır.

Adil karşılaştırma için sabit tutulanlar:
- CV katları: `cv_seed` (varsayılan config.SEED) ile her denemede AYNI 5 gruplu kat.
  Böylece iki deneme arasındaki fark CV gürültüsünden değil hiperparametreden gelir.
- Modelin kendi rastgeleliği (RF, MLP vb.): `model_seed` (varsayılan config.SEED).
- Arama yönteminin seed'i (hangi noktaların deneneceği) bu fonksiyonun dışındadır.
"""
from __future__ import annotations

import json
import time
from datetime import datetime

import numpy as np
from joblib import Parallel, delayed, parallel_config
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits

from . import config
from .metrics import METRIC_NAMES, compute_metrics
from .models import build_model, group_fit_params

N_SPLITS = 5
MODEL_N_JOBS = 1
NATIVE_THREADS = 1
OPTIMIZATION_METRIC = "f1_macro_mean"


def cv_folds(y, groups, cv_seed: int = config.SEED, n_splits: int = N_SPLITS):
    """Gruplu ve sınıf oranlarını koruyan CV katları (liste olarak, tekrar kullanılabilir)."""
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=cv_seed)
    return list(sgkf.split(np.zeros(len(y)), y, groups))


def _fit_one_fold(model_name, params, X, y, groups, train_idx, test_idx, model_seed, model_n_jobs):
    model = build_model(model_name, params, seed=model_seed, n_jobs=model_n_jobs)
    start = time.perf_counter()
    model.fit(X[train_idx], y[train_idx], **group_fit_params(model, groups[train_idx]))
    fit_s = time.perf_counter() - start
    proba = model.predict_proba(X[test_idx])
    pred = model.classes_[proba.argmax(axis=1)]
    return compute_metrics(y[test_idx], pred, proba), fit_s


def evaluate(
    model_name: str,
    params: dict,
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    cv_seed: int = config.SEED,
    model_seed: int = config.SEED,
    n_jobs: int = 1,
    folds=None,
) -> dict:
    """Bir hiperparametre noktasını 5 katlı gruplu CV ile değerlendirir.

    Dönen sözlük: her metrik için `<metrik>_mean` ve `<metrik>_std`, katların
    macro-F1 listesi (`fold_f1_macro`, istatistiksel testler için), toplam eğitim
    süresi (`fit_seconds`) ve duvar saati süresi (`wall_seconds`).
    n_jobs > 1 ise katlar paralel koşar.
    """
    groups = np.asarray(groups)
    if groups.shape != (len(y),):
        raise ValueError("Dış CV için her örneğe bir group_id verilmeli.")
    folds = list(folds) if folds is not None else cv_folds(y, groups, cv_seed)
    if any(set(groups[tr]) & set(groups[te]) for tr, te in folds):
        raise ValueError("Dış CV eğitim ve doğrulama grupları kesişiyor.")
    start = time.perf_counter()
    with threadpool_limits(limits=NATIVE_THREADS), parallel_config(backend="loky", inner_max_num_threads=NATIVE_THREADS):
        results = Parallel(n_jobs=n_jobs)(
            delayed(_fit_one_fold)(model_name, params, X, y, groups, tr, te, model_seed, MODEL_N_JOBS)
            for tr, te in folds
        )
    wall = time.perf_counter() - start

    per_fold = [m for m, _ in results]
    out: dict = {}
    for name in METRIC_NAMES:
        values = np.array([m[name] for m in per_fold], dtype=float)
        out[f"{name}_mean"] = float(np.mean(values))
        out[f"{name}_std"] = float(np.std(values))
    out["fold_f1_macro"] = json.dumps([round(m["f1_macro"], 6) for m in per_fold])
    out["fit_seconds"] = float(sum(s for _, s in results))
    out["wall_seconds"] = float(wall)
    return out


def summarize_runs(rows: list[dict]) -> dict:
    """Aynı yapılandırmanın birkaç seed'li koşusunu tek satırda toplar.

    Ortalama = seed ortalamalarının ortalaması. Std = tüm katların havuzlanmış (popülasyon) std'si:
    sqrt(kat içi varyans ortalaması + seed'ler arası varyans); her seed'de kat sayısı eşit olmalı.
    """
    out = {}
    for name in METRIC_NAMES:
        means = np.array([r[f"{name}_mean"] for r in rows])
        stds = np.array([r[f"{name}_std"] for r in rows])
        out[f"{name}_mean"] = float(means.mean())
        out[f"{name}_std"] = float(np.sqrt(np.mean(stds ** 2) + np.var(means)))
    out["fit_seconds"] = float(sum(r["fit_seconds"] for r in rows))
    out["wall_seconds"] = float(sum(r["wall_seconds"] for r in rows))
    return out


def make_row(method: str, model_name: str, seed: int, trial: int, params: dict, scores: dict,
             scientific_protocol_hash: str, environment_hash: str, resumed: bool = False) -> dict:
    """Arama sonuç CSV'lerinin ortak satır formatı."""
    return {
        "method": method,
        "model": model_name,
        "seed": seed,
        "trial": trial,
        "params": json.dumps(params, sort_keys=True),
        "scientific_protocol_hash": scientific_protocol_hash,
        "environment_hash": environment_hash,
        "resumed": resumed,
        **scores,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    }


RESULT_COLUMNS = (
    ["method", "model", "seed", "trial", "params", "scientific_protocol_hash", "environment_hash", "resumed"]
    + [f"{m}_{s}" for m in METRIC_NAMES for s in ("mean", "std")]
    + ["fold_f1_macro", "fit_seconds", "wall_seconds", "timestamp"]
)
