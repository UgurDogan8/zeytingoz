"""Hiperparametre arama uzayları: üç yöntem için TEK kaynak.

Her model için:
- SPACE[model]: parametre -> dağılım. Random Search buradan örnekler, Optuna
  (Bayes) aynı aralıkları `suggest_*` ile kullanır. Böylece iki yöntem birebir
  aynı uzayda arar.
- GRID[model]: Grid Search'ün sabit noktaları. Her nokta SPACE içindedir
  (testlerle doğrulanır). Grid'de olmayan parametreler modelin varsayılanında kalır.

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
        "C": [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0],
        "class_weight": [None, "balanced"],
    },  # 12
    "svm": {
        "C": [0.3, 1.0, 3.0, 10.0, 30.0],
        "gamma": [1e-4, 3e-4, 1e-3, 3e-3],
    },  # 20
    "rf": {
        "n_estimators": [300],
        "max_features": [0.02, 0.05, 0.1],
        "max_depth": [None, 20],
        "min_samples_leaf": [1, 3],
    },  # 12
    "knn": {
        "n_neighbors": [3, 5, 7, 11, 15, 21],
        "weights": ["uniform", "distance"],
        "metric": ["euclidean", "cosine"],
    },  # 24
    "hgb": {
        "learning_rate": [0.05, 0.1, 0.2],
        "max_leaf_nodes": [15, 31],
        "l2_regularization": [0.0, 1.0],
        "pca_components": [64, 128],
    },  # 24
    "mlp": {
        "hidden_layer_sizes": ["256", "512", "256-128"],
        "alpha": [1e-4, 1e-3, 1e-2],
        "learning_rate_init": [1e-3, 3e-3],
        "batch_size": [64],
    },  # 18
}


def grid_points(model: str) -> list[dict]:
    """Grid'in tüm noktaları, sabit (deterministik) sırada."""
    grid = GRID[model]
    keys = list(grid)
    return [dict(zip(keys, values)) for values in product(*(grid[k] for k in keys))]


def budget(model: str) -> int:
    """Eşit bütçe: modelin grid nokta sayısı."""
    return len(grid_points(model))


def _to_python(value):
    """NumPy skalerlerini JSON'a yazılabilir sade Python tiplerine çevirir."""
    return value.item() if isinstance(value, np.generic) else value


def sample_random(model: str, rng: np.random.Generator) -> dict:
    """Random Search için SPACE'ten tek bir nokta örnekler."""
    params = {}
    for name, dist in SPACE[model].items():
        if isinstance(dist, Float):
            if dist.log:
                v = float(np.exp(rng.uniform(np.log(dist.low), np.log(dist.high))))
            else:
                v = float(rng.uniform(dist.low, dist.high))
        elif isinstance(dist, Int):
            if dist.log:
                v = int(np.floor(np.exp(rng.uniform(np.log(dist.low), np.log(dist.high + 1)))))
                v = min(max(v, dist.low), dist.high)
            else:
                v = int(rng.integers(dist.low, dist.high + 1))
        elif isinstance(dist, Cat):
            v = dist.choices[int(rng.integers(len(dist.choices)))]
        else:
            raise TypeError(dist)
        params[name] = _to_python(v)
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
