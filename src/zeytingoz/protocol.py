"""Bilimsel HPO protokolünün taşınabilir, kanonik kimliği."""
from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from . import config, models
from .metrics import METRIC_NAMES
from .models import MODEL_NAMES
from .objective import N_SPLITS, OPTIMIZATION_METRIC
from .search_spaces import FRACTIONAL_GRID_COUNTS, GRID, GRID_DESIGN_SEED, SPACE, grid_points

MANIFEST_NAME = "protocol_manifest.json"
SCIENTIFIC_HASH = "scientific_protocol_hash"
SCHEMA_VERSION = 2
METHODS = ("grid", "random", "bayes")
A9_SPLIT_SHA256 = "bf89975d82fce100525cbfd99e7e783f8f36ffd777199a9538bfc551a5b4cec1"
DIRECTION = "maximize"
TPE_OPTIONS = {"multivariate": True, "group": False, "n_ei_candidates": 24, "constant_liar": True}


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


def _csv_hash(path: Path) -> str:
    # Universal newlines also normalize quoted cells containing line breaks.
    with path.open(encoding="utf-8-sig", newline=None) as handle:
        return protocol_hash([row for row in csv.reader(handle, strict=True) if row])


def data_hashes() -> dict[str, str]:
    return {
        "split_csv_sha256": _csv_hash(Path(config.SPLITS_PATH)),
        "embedding_index_csv_sha256": _csv_hash(config.embeddings_index_path()),
        "embedding_matrix_sha256": _file_hash(config.embeddings_path()),
    }


def data_provenance() -> dict[str, str]:
    return {"approved_a9_split_raw_sha256": A9_SPLIT_SHA256,
            "active_split_raw_sha256": _file_hash(Path(config.SPLITS_PATH)),
            "embedding_index_raw_sha256": _file_hash(config.embeddings_index_path())}


def _array_spec(values) -> dict:
    array = np.asarray(values)
    if array.dtype.kind in "OUS":
        return {"shape": list(array.shape), "sha256": protocol_hash(array.tolist())}
    array = np.ascontiguousarray(array, dtype=array.dtype.newbyteorder("<"))
    return {"shape": list(array.shape), "dtype": array.dtype.str, "sha256": hashlib.sha256(array).hexdigest()}


def method_seeds(method: str) -> list[int]:
    return [config.SEED] if method == "grid" else list(config.SEEDS)


def n_startup(n_trials: int) -> int:
    return min(10, max(3, n_trials // 3))


def _model_protocol(name: str) -> dict:
    points = grid_points(name)
    return {
        "pipeline": {
            "scaler": models.SCALER_DEFAULTS,
            **({"pca": models.PCA_DEFAULTS} if name == "hgb" else {}),
            "classifier_defaults": models.model_defaults(name),
        },
        # Suggestion order matters even when canonical JSON sorts object keys.
        "space": [{"name": param, "type": type(dist).__name__, **asdict(dist)}
                  for param, dist in SPACE[name].items()],
        "grid_levels": GRID[name],
        "grid_points": points,
        "trials_per_seed": {method: len(points) for method in METHODS},
    }


def make_manifest(X, y, groups) -> dict:
    """Şema sürümünü, bilimsel davranış değiştiğinde protokol tanımıyla birlikte güncelleyin."""
    model_specs = {name: _model_protocol(name) for name in MODEL_NAMES}
    payload = {
        "schema_version": SCHEMA_VERSION,
        "data": {"backbone": config.BACKBONE, "search_split": "train", **data_hashes()},
        # Etiket ve grup kimliklerinin platforma bağlı tamsayı genişliği bilimsel kimlik değildir.
        "fit_input": {"X": _array_spec(X), **{
            key: {"shape": list(np.shape(values)), "sha256": protocol_hash(np.asarray(values).tolist())}
            for key, values in (("y", y), ("groups", groups))
        }},
        "classes": {"order": config.CLASSES, "label_ids": config.CLASS_TO_ID},
        "seed_policy": {"model": config.SEED, "search": {method: method_seeds(method) for method in METHODS}},
        "cv": {
            "outer": {"splitter": "StratifiedGroupKFold", "n_splits": N_SPLITS, "shuffle": True,
                      "seed": config.SEED, "groups": "group_id"},
            "svm_inner": {"splitter": "StratifiedGroupKFold", "n_splits": models.SVM_CALIBRATION_SPLITS,
                          "shuffle": True, "seed": models.SVM_CALIBRATION_SEED, "groups": "group_id",
                          "scope": "outer_train", "method": models.SVM_CALIBRATION_METHOD,
                          "ensemble": models.SVM_CALIBRATION_ENSEMBLE, "scale_inside_inner_fit": True},
        },
        "grid_design": {"full": "cartesian", "partial": "balanced_level_permutations",
                        "partial_counts": FRACTIONAL_GRID_COUNTS, "seed": GRID_DESIGN_SEED, "rng": "PCG64"},
        "optimization": {
            "metric": OPTIMIZATION_METRIC, "direction": DIRECTION, "reported_metrics": METRIC_NAMES,
            "prediction": "predict_proba_argmax", "fold_reduction": "unweighted_mean_and_population_std",
            "random_sampler": {"rng": "PCG64", "log_int": "round(exp(U(log(low-0.5), log(high+0.5))))"},
            "bayes_sampler": {"name": "Optuna.TPESampler", **TPE_OPTIONS,
                              "prior_weight": 1.0, "consider_prior": True, "consider_magic_clip": True,
                              "consider_endpoints": False, "gamma": "Optuna adaptive default",
                              "weights": "Optuna default_weights", "constraints": None, "pruning": False,
                              "resume_seed": "SeedSequence([search_seed, previous_trial_count]).uint32[0]",
                              "n_startup_trials": {name: n_startup(len(spec["grid_points"]))
                                                   for name, spec in model_specs.items()}},
            "budgets": {method: len(method_seeds(method)) * sum(len(spec["grid_points"])
                                                              for spec in model_specs.values())
                        for method in METHODS},
        },
        "models": model_specs,
    }
    payload = json.loads(canonical_json(payload))
    return {SCIENTIFIC_HASH: protocol_hash(payload), "protocol": payload}


def read_manifest(path: Path) -> dict:
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
        payload = manifest["protocol"]
        if payload.get("schema_version") != SCHEMA_VERSION or manifest[SCIENTIFIC_HASH] != protocol_hash(payload):
            raise ValueError("Bilimsel protokol şeması veya SHA256 uyuşmuyor")
    except (AttributeError, OSError, KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{path}: protokol manifesti okunamadı veya geçersiz. {exc}") from exc
    return manifest
