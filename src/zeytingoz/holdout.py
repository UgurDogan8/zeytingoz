"""Holdout testinin ön kayıtlı parçaları: final konfigürasyon, sabit eşikler, metrikler ve doğrulama.

Ön kayıt: docs/holdout_preregistration.md ve results/final/preregistration.json.
Buradaki fonksiyonlar saftır (dosya okumaz, test bölmesini yüklemez); scripts/evaluate_holdout.py
ve scripts/select_abstention_threshold.py kullanır.

Raporlanacak skalerler (hepsi group_id düzeyinde bootstrap güven aralığıyla):
    doğruluk, makro/ağırlıklı kesinlik-duyarlılık-F1, sınıf bazlı özgüllük, ROC-AUC (OvR, makro),
    ECE, seçilen çekimser kalma eşiğinde kapsama ve cevap verilenlerde doğruluk,
    OOD yanlış red oranı (gerçek yaprakların OOD diye reddedilme oranı).
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

from . import config
from .calibration import expected_calibration_error
from .metrics import LABELS, specificity_per_class

# --- Final konfigürasyon ------------------------------------------------------------
FINAL_MODEL = "logreg"
# Kaynak deneme; parametreler results/g10/cv_plan.json'dan okunur (tek kaynak).
FINAL_SOURCE = {"method": "bayes", "search_seed": 43, "zero_based_trial": 5}
CV_PLAN_PATH = config.ROOT / "results" / "g10" / "cv_plan.json"
FINAL_CALIBRATION = "none"  # LogisticRegression'ın kendi predict_proba'sı; ek kalibrasyon katmanı yok

# --- Çekimser kalma eşiği (yalnızca val) -------------------------------------------
ABSTENTION_THRESHOLDS = np.round(np.arange(40, 100) / 100, 2)  # 0,40 … 0,99, adım 0,01
ABSTENTION_RULE = "accuracy"
ABSTENTION_TARGET = 0.97
ABSTENTION_RULE_TEXT = "cevap verilen görüntülerde doğruluk >= 0,97 olan en düşük güven eşiği"

# --- Holdout istatistikleri ---------------------------------------------------------
BOOTSTRAP_REPEATS = 1000
BOOTSTRAP_SEED = config.SEED
CI_LEVEL = 0.95
ECE_BINS = 15

# --- Ön kayıt dosyaları -------------------------------------------------------------
PREREGISTRATION_NAME = "preregistration.json"
ABSTENTION_NAME = "abstention_threshold.json"
TEXT_SUFFIXES = {".csv", ".json", ".md", ".py", ".txt"}
# Ön kayıtta özeti tutulan dosyalar (repo köküne göre). Holdout bunlardan biri değiştiyse çalışmaz.
PINNED_DATA = {
    "embeddings": "data/processed/embeddings_efficientnet_b0.npy",
    "embeddings_index": "data/processed/embeddings_efficientnet_b0_index.csv",
    "splits": "data/processed/splits.csv",
    "ood_threshold": "app/ood_threshold.json",
    "abstention_threshold": "results/final/abstention_threshold.json",
}
PINNED_CODE = [
    "scripts/evaluate_holdout.py",
    "src/zeytingoz/holdout.py",
    "src/zeytingoz/metrics.py",
    "src/zeytingoz/calibration.py",
    "src/zeytingoz/models.py",
    "src/zeytingoz/ood.py",
    "src/zeytingoz/data.py",
]


def final_dir(*parts: str) -> Path:
    """results/final/... (geçici bölmede results/dev/final/...)."""
    return config.output_dir("final", *parts)


def final_config(cv_plan_path: Path = CV_PLAN_PATH) -> tuple[str, dict, dict]:
    """Final model adı, hiperparametreleri ve kaynak denemesi (results/g10/cv_plan.json'dan)."""
    plan = json.loads(Path(cv_plan_path).read_text(encoding="utf-8"))
    matches = [
        entry for entry in plan["b5_pair"]
        if entry["model"] == FINAL_MODEL and all(entry[k] == v for k, v in FINAL_SOURCE.items())
    ]
    if len(matches) != 1:
        raise ValueError(f"{cv_plan_path}: {FINAL_MODEL} {FINAL_SOURCE} için tek kayıt bekleniyordu, {len(matches)} bulundu.")
    entry = matches[0]
    return entry["model"], dict(entry["params"]), {**FINAL_SOURCE, "file": "results/g10/cv_plan.json",
                                                   "source_commit": plan.get("source_commit")}


# --- Özetler ------------------------------------------------------------------------
def content_sha256(path: str | Path) -> str:
    """Dosyanın sha256'sı; metin dosyalarında satır sonları önce LF'ye normalize edilir.

    Repo core.autocrlf=input ile çalışır: git'teki içerik LF, çalışma kopyası CRLF olabilir.
    Normalize özet, `git show HEAD:<dosya> | sha256sum` ile her makinede aynı çıkar.
    """
    data = Path(path).read_bytes()
    if Path(path).suffix.lower() in TEXT_SUFFIXES:
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def pinned_hashes(root: Path = config.ROOT) -> dict[str, dict[str, str]]:
    """Ön kayda yazılan ve holdout'ta yeniden doğrulanan özetler."""
    return {
        "data": {name: {"path": rel, "sha256": content_sha256(root / rel)} for name, rel in PINNED_DATA.items()},
        "code": {rel: content_sha256(root / rel) for rel in PINNED_CODE},
    }


def same_params(a: dict, b: dict) -> bool:
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def verify_preregistration(prereg: dict, model: str, params: dict, root: Path = config.ROOT) -> list[str]:
    """Ön kayıtla bu çalıştırma arasındaki her uyuşmazlık (boş liste = uyumlu)."""
    problems = []
    final = prereg["final_model"]
    if final["model"] != model:
        problems.append(f"model: ön kayıtta {final['model']}, bu çalıştırmada {model}")
    if not same_params(final["params"], params):
        problems.append(f"parametreler: ön kayıtta {final['params']}, bu çalıştırmada {params}")
    for name, item in prereg["hashes"]["data"].items():
        path = root / item["path"]
        if not path.exists():
            problems.append(f"{item['path']} yok")
        elif content_sha256(path) != item["sha256"]:
            problems.append(f"{item['path']} ön kayıttan sonra değişmiş (sha256)")
    for rel, digest in prereg["hashes"]["code"].items():
        path = root / rel
        if not path.exists() or content_sha256(path) != digest:
            problems.append(f"{rel} ön kayıttan sonra değişmiş (sha256)")
    return problems


# --- Metrikler ----------------------------------------------------------------------
def _roc_auc(y_true, proba) -> float:
    try:
        return float(roc_auc_score(y_true, proba, multi_class="ovr", average="macro", labels=LABELS))
    except ValueError:  # bootstrap örneğinde bir sınıf hiç yoksa tanımsız
        return float("nan")


def classification_metrics(y_true, proba, ece_bins: int = ECE_BINS) -> dict[str, float]:
    """Ön kayıtlı sınıflandırma skalerleri (tahmin = en yüksek olasılıklı sınıf, eşiksiz)."""
    y_true = np.asarray(y_true)
    proba = np.asarray(proba, dtype=float)
    y_pred = proba.argmax(axis=1)
    out = {"accuracy": float(accuracy_score(y_true, y_pred))}
    for avg in ("macro", "weighted"):
        kw = {"labels": LABELS, "average": avg, "zero_division": 0}
        out[f"precision_{avg}"] = float(precision_score(y_true, y_pred, **kw))
        out[f"recall_{avg}"] = float(recall_score(y_true, y_pred, **kw))
        out[f"f1_{avg}"] = float(f1_score(y_true, y_pred, **kw))
    spec = specificity_per_class(y_true, y_pred)
    for i, cls in enumerate(config.CLASSES):
        out[f"specificity_{cls}"] = float(spec[i])
    out["roc_auc_ovr"] = _roc_auc(y_true, proba)
    out["ece"] = expected_calibration_error(y_true, proba, ece_bins)
    return out


def abstention_metrics(y_true, proba, threshold: float) -> dict[str, float]:
    """Güven >= eşik olanlar cevaplanır (uygulamadaki inference.is_uncertain ile aynı yön)."""
    proba = np.asarray(proba, dtype=float)
    answered = proba.max(axis=1) >= threshold
    correct = proba.argmax(axis=1) == np.asarray(y_true)
    return {
        "abstention_coverage": float(answered.mean()),
        "abstention_accuracy_answered": float(correct[answered].mean()) if answered.any() else float("nan"),
    }


def ood_false_reject_rate(ood_scores, threshold: float) -> float:
    """Gerçek yaprak görüntülerinden OOD diye reddedilenlerin oranı (skor > eşik)."""
    return float(np.mean(np.asarray(ood_scores, dtype=float) > threshold))


def preregistered_metrics(y_true, proba, ood_scores, abstention_threshold: float, ood_threshold: float,
                          ece_bins: int = ECE_BINS) -> dict[str, float]:
    """Ön kayıttaki tüm skalerler tek sözlükte (bootstrap her örnekte bunu çağırır)."""
    return {
        **classification_metrics(y_true, proba, ece_bins),
        **abstention_metrics(y_true, proba, abstention_threshold),
        "ood_false_reject_rate": ood_false_reject_rate(ood_scores, ood_threshold),
    }


def group_bootstrap(statistic: Callable[[np.ndarray], dict[str, float]], groups, n_boot: int = BOOTSTRAP_REPEATS,
                    seed: int = BOOTSTRAP_SEED) -> dict[str, np.ndarray]:
    """Grupları (group_id) iadeli yeniden örnekler; her tekrarda statistic(satır indeksleri) çağrılır.

    Aynı yaprağın yakın kopyaları birlikte seçilir; görüntü düzeyinde örneklemek aralığı yapay daraltırdı.
    """
    _, inverse = np.unique(np.asarray(groups), return_inverse=True)
    n_groups = inverse.max() + 1
    order = np.argsort(inverse, kind="stable")
    members = np.split(order, np.cumsum(np.bincount(inverse, minlength=n_groups))[:-1])
    rng = np.random.default_rng(seed)
    draws: dict[str, list[float]] = {}
    for _ in range(n_boot):
        picked = rng.integers(0, n_groups, n_groups)
        idx = np.concatenate([members[g] for g in picked])
        for key, value in statistic(idx).items():
            draws.setdefault(key, []).append(value)
    return {key: np.asarray(values, dtype=float) for key, values in draws.items()}


def percentile_ci(estimates: dict[str, float], draws: dict[str, np.ndarray],
                  level: float = CI_LEVEL) -> dict[str, dict[str, float]]:
    """Yüzdelik (percentile) güven aralığı; tanımsız (NaN) tekrarlar dışarıda kalır ve sayılır."""
    tail = (1 - level) / 2 * 100
    out = {}
    for key, estimate in estimates.items():
        values = draws[key]
        valid = values[~np.isnan(values)]
        low, high = (np.percentile(valid, [tail, 100 - tail]) if len(valid) else (np.nan, np.nan))
        out[key] = {"estimate": float(estimate), "ci_low": float(low), "ci_high": float(high),
                    "n_valid": int(len(valid))}
    return out


def bootstrap_report(y_true, proba, ood_scores, groups, abstention_threshold: float, ood_threshold: float,
                     n_boot: int = BOOTSTRAP_REPEATS, seed: int = BOOTSTRAP_SEED, level: float = CI_LEVEL,
                     ece_bins: int = ECE_BINS) -> dict[str, dict[str, float]]:
    """Nokta tahminleri + group_id düzeyinde bootstrap %level güven aralıkları."""
    y_true = np.asarray(y_true)
    proba = np.asarray(proba, dtype=float)
    ood_scores = np.asarray(ood_scores, dtype=float)
    if not len(y_true) == len(proba) == len(ood_scores) == len(groups):
        raise ValueError("y_true, proba, ood_scores ve groups aynı uzunlukta olmalı.")

    def statistic(idx: np.ndarray) -> dict[str, float]:
        return preregistered_metrics(y_true[idx], proba[idx], ood_scores[idx], abstention_threshold,
                                     ood_threshold, ece_bins)

    estimates = statistic(np.arange(len(y_true)))
    draws = group_bootstrap(statistic, groups, n_boot, seed)
    return percentile_ci(estimates, draws, level)
