"""Hiperparametre arama uzayları: üç yöntem için TEK kaynak.

Her model için:
- SPACE[model]: parametre -> dağılım. Random Search buradan örnekler, Optuna
  (Bayes) aynı aralıkları `suggest_*` ile kullanır. Böylece iki yöntem birebir
  aynı uzayda arar.
- GRID[model]: ortak uzayın ayrık seviyeleri. Az boyutlu modellerde Kartezyen
  çarpım, RF/HGB/MLP'de dengeli bir kısmi faktöriyel tarama kullanılır.

EŞİT BÜTÇE KURALI: Bir model için Grid kaç nokta deniyorsa (budget(model)),
Random ve Bayes de o model için her seed'de tam o kadar deneme yapar.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Float:
    low: float
    high: float
    log: bool = False


@dataclass(frozen=True)
class Int:
    low: int
    high: int
    log: bool = False


@dataclass(frozen=True)
class Cat:
    choices: tuple


SPACE: dict[str, dict[str, Any]] = {
    "logreg": {
        "C": Float(1e-5, 1e2, log=True),
        "class_weight": Cat((None, "balanced")),
    },
    "svm": {
        "C": Float(0.1, 100.0, log=True),
        "gamma": Float(3e-5, 1e-2, log=True),  # standardize 1280 boyutta 'scale' ≈ 7.8e-4
    },
    "rf": {
        "n_estimators": Int(100, 600),
        "max_features": Float(0.01, 0.2, log=True),  # sqrt(1280)/1280 ≈ 0.028
        "max_depth": Cat((None, 10, 20, 40)),
        "min_samples_leaf": Int(1, 10),
    },
    "knn": {
        "n_neighbors": Int(1, 50, log=True),
        "weights": Cat(("uniform", "distance")),
        "metric": Cat(("euclidean", "cosine")),
    },
    "hgb": {
        "learning_rate": Float(0.01, 0.3, log=True),
        "max_leaf_nodes": Int(8, 64, log=True),
        "l2_regularization": Float(0.0, 5.0),
        "min_samples_leaf": Int(5, 50, log=True),
        "pca_components": Cat((32, 64, 128, 256)),
    },
    "mlp": {
        "hidden_layer_sizes": Cat(("128", "256", "512", "256-128", "512-256")),
        "alpha": Float(1e-6, 1e-1, log=True),
        "learning_rate_init": Float(1e-4, 1e-2, log=True),
        "batch_size": Cat((32, 64, 128)),
    },
}

GRID: dict[str, dict[str, list]] = {
    "logreg": {
        "C": [1e-5, 2.5e-4, 0.0063, 0.16, 4.0, 100.0],
        "class_weight": [None, "balanced"],
    },  # 12
    "svm": {
        "C": [0.1, 0.56, 3.16, 17.8, 100.0],
        "gamma": [3e-5, 0.000208, 0.00144, 0.01],
    },  # 20
    "rf": {
        "n_estimators": [100, 350, 600],
        "max_features": [0.01, 0.045, 0.2],
        "max_depth": [None, 10, 20, 40],
        "min_samples_leaf": [1, 5, 10],
    },  # 12
    "knn": {
        "n_neighbors": [1, 2, 5, 10, 23, 50],
        "weights": ["uniform", "distance"],
        "metric": ["euclidean", "cosine"],
    },  # 24
    "hgb": {
        "learning_rate": [0.01, 0.031, 0.097, 0.3],
        "max_leaf_nodes": [8, 16, 32, 64],
        "l2_regularization": [0.0, 2.5, 5.0],
        "min_samples_leaf": [5, 11, 23, 50],
        "pca_components": [32, 64, 128, 256],
    },  # 24
    "mlp": {
        "hidden_layer_sizes": ["128", "256", "512", "256-128", "512-256"],
        "alpha": [1e-6, 4.6e-5, 0.00215, 0.1],
        "learning_rate_init": [1e-4, 0.00046, 0.00215, 0.01],
        "batch_size": [32, 64, 128],
    },  # 18
}
FRACTIONAL_GRID_COUNTS = {"rf": 12, "hgb": 24, "mlp": 18}
GRID_DESIGN_SEED = 42


def grid_points(model: str) -> list[dict]:
    """Grid'in tüm noktaları, sabit (deterministik) sırada."""
    grid = GRID[model]
    if model not in FRACTIONAL_GRID_COUNTS:
        return [dict(zip(grid, values)) for values in product(*grid.values())]

    # Her seviyeyi eşit (veya en fazla bir farkla) kullan, sütunları bağımsız eşleştir.
    # İndekslerle çalış: kalıp kategorilerin Python tiplerini korur (None, int, str).
    rng = np.random.Generator(np.random.PCG64(GRID_DESIGN_SEED))
    size = FRACTIONAL_GRID_COUNTS[model]
    columns = [rng.permutation(np.resize(np.arange(len(levels), dtype=np.int64), size)) for levels in grid.values()]
    combinations = list(zip(*columns))
    if len(set(combinations)) != size:
        raise ValueError(f"{model}: kısmi Grid tasarımında tekrar eden nokta var.")
    return [{name: levels[i] for (name, levels), i in zip(grid.items(), point)} for point in combinations]


def budget(model: str) -> int:
    """Eşit bütçe: modelin grid nokta sayısı."""
    return len(grid_points(model))


def params_in_space(model: str, params: dict) -> bool:
    """Parametre isimlerini, tiplerini ve ortak arama desteğini denetler."""
    if not isinstance(params, dict) or params.keys() != SPACE[model].keys():
        return False
    for name, dist in SPACE[model].items():
        value = params[name]
        if isinstance(dist, Cat):
            if not any(type(value) is type(choice) and value == choice for choice in dist.choices):
                return False
        elif not ((type(value) is int or isinstance(dist, Float) and type(value) is float)
                  and dist.low <= value <= dist.high):
            return False
    return True


def sample_random(model: str, rng: np.random.Generator) -> dict:
    """Random Search için SPACE'ten tek bir nokta örnekler."""
    params = {}
    for name, dist in SPACE[model].items():
        if isinstance(dist, Float):
            if dist.log:
                v = float(np.exp(rng.uniform(np.log(dist.low), np.log(dist.high))))
                v = min(max(v, dist.low), np.nextafter(dist.high, dist.low).item())
            else:
                v = float(rng.uniform(dist.low, dist.high))
        elif isinstance(dist, Int):
            if dist.log:
                # Optuna RandomSampler: tamsayı merkezlerinin etrafındaki yarım adım sınırları.
                v = round(float(np.exp(rng.uniform(np.log(dist.low - 0.5), np.log(dist.high + 0.5)))))
                v = min(max(v, dist.low), dist.high)
            else:
                v = int(rng.integers(dist.low, dist.high + 1))
        elif isinstance(dist, Cat):
            v = dist.choices[int(rng.integers(len(dist.choices)))]
        else:
            raise TypeError(dist)
        params[name] = v
    return params


def suggest_optuna(model: str, trial) -> dict:
    """Bayes (Optuna TPE) için aynı uzaydan öneri."""
    params = {}
    for name, dist in SPACE[model].items():
        if isinstance(dist, Float):
            params[name] = trial.suggest_float(name, dist.low, dist.high, log=dist.log)
        elif isinstance(dist, Int):
            params[name] = trial.suggest_int(name, dist.low, dist.high, log=dist.log)
        elif isinstance(dist, Cat):
            params[name] = trial.suggest_categorical(name, list(dist.choices))
        else:
            raise TypeError(dist)
    return params
