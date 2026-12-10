"""Bilimsel HPO protokolünün taşınabilir, kanonik kimliği."""
from __future__ import annotations

import hashlib
import json
import platform
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import numpy as np
from sklearn.base import BaseEstimator

from . import config
from .models import MODEL_NAMES, SVM_CALIBRATION_SEED, SVM_CALIBRATION_SPLITS, build_model
from .objective import MODEL_N_JOBS, N_SPLITS, NATIVE_THREADS, OPTIMIZATION_METRIC
from .search_spaces import GRID, SPACE, budget, grid_points

MANIFEST_NAME = "protocol_manifest.json"
SOURCE_FILES = ("data.py", "metrics.py", "models.py", "objective.py", "protocol.py", "search.py", "search_spaces.py")
DEPENDENCIES = ("numpy", "scipy", "pandas", "scikit-learn", "joblib", "threadpoolctl", "optuna")
DIRECTION = "maximize"
TPE_MULTIVARIATE = True


def canonical_json(value) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def protocol_hash(payload) -> str:
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def _file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def data_hashes() -> dict[str, str]:
    return {
        "split_sha256": _file_hash(Path(config.SPLITS_PATH)),
        "embedding_index_sha256": _file_hash(config.embeddings_index_path()),
        "embedding_matrix_sha256": _file_hash(config.embeddings_path()),
    }


def _array_spec(values) -> dict:
    array = np.asarray(values)
    if array.dtype.kind in "OUS":
        return {"shape": list(array.shape), "sha256": protocol_hash(array.tolist())}
    array = np.ascontiguousarray(array, dtype=array.dtype.newbyteorder("<"))
    return {"shape": list(array.shape), "dtype": array.dtype.str, "sha256": hashlib.sha256(array).hexdigest()}


def _estimator_spec(value):
    if isinstance(value, BaseEstimator):
        return {
            "class": f"{type(value).__module__}.{type(value).__qualname__}",
            "params": {name: _estimator_spec(param) for name, param in value.get_params(deep=False).items()},
        }
    if isinstance(value, (list, tuple)):
        return [_estimator_spec(item) for item in value]
    return value


def method_seeds(method: str) -> list[int]:
    return [config.SEED] if method == "grid" else list(config.SEEDS)


def n_startup(n_trials: int) -> int:
    return min(10, max(3, n_trials // 3))


def make_manifest(X, y, groups) -> dict:
    """Dosya içerikleriyle birlikte run()'a verilen sıralı train girdisini de bağlar."""
    source = Path(__file__).resolve().parent
    payload = {
        "schema_version": 1,
        "data": {"backbone": config.BACKBONE, "search_split": "train", **data_hashes()},
        "fit_input": {"X": _array_spec(X), "y": _array_spec(y), "groups": _array_spec(groups)},
        "classes": {"order": config.CLASSES, "label_ids": config.CLASS_TO_ID},
        "seed_policy": {
            "model": config.SEED,
            "search": {method: method_seeds(method) for method in ("grid", "random", "bayes")},
        },
        "cv": {
            "outer": {"splitter": "StratifiedGroupKFold", "n_splits": N_SPLITS, "shuffle": True,
                      "seed": config.SEED, "groups": "group_id"},
            "svm_inner": {"splitter": "StratifiedGroupKFold", "n_splits": SVM_CALIBRATION_SPLITS,
                          "shuffle": True, "seed": SVM_CALIBRATION_SEED, "groups": "group_id",
                          "scope": "outer_train", "method": "sigmoid", "ensemble": False},
        },
        "optimization": {
            "metric": OPTIMIZATION_METRIC, "direction": DIRECTION,
            "random_sampler": "numpy.default_rng",
            "bayes_sampler": {"name": "Optuna.TPESampler", "multivariate": TPE_MULTIVARIATE,
                              "resume_seed": "SeedSequence([search_seed, previous_trial_count]).uint32[0]",
                              "n_startup_trials": {m: n_startup(budget(m)) for m in MODEL_NAMES}},
        },
        "threads": {"estimator_jobs": MODEL_N_JOBS, "native": NATIVE_THREADS},
        "models": {
            name: {
                "defaults": _estimator_spec(build_model(name, n_jobs=MODEL_N_JOBS)),
                "space": {param: {"type": type(dist).__name__, **asdict(dist)} for param, dist in SPACE[name].items()},
                "grid_levels": GRID[name], "grid_points": grid_points(name), "trials_per_seed": budget(name),
            }
            for name in MODEL_NAMES
        },
        "code_sha256": {name: hashlib.sha256((source / name).read_text(encoding="utf-8").encode("utf-8")).hexdigest()
                        for name in SOURCE_FILES},
        "dependencies": {"python": platform.python_version(), "implementation": platform.python_implementation(),
                         **{name: version(name) for name in DEPENDENCIES}},
    }
    # Normalize tuples and other JSON-compatible sequence representations before comparison.
    payload = json.loads(canonical_json(payload))
    return {"protocol_hash": protocol_hash(payload), "protocol": payload}


def read_manifest(path: Path) -> dict:
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(manifest["protocol"], dict) or manifest["protocol_hash"] != protocol_hash(manifest["protocol"]):
            raise ValueError("SHA256 uyuşmuyor")
        if not isinstance(manifest.get("runs", []), list):
            raise ValueError("Koşu istekleri listesi geçersiz")
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{path}: protokol manifesti okunamadı veya geçersiz. {exc}") from exc
    return manifest
