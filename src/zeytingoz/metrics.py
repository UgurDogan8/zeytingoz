"""Projenin tüm metrikleri tek yerde.

Ödevin istediği: doğruluk, hassasiyet, özgüllük, F1. "Hassasiyet" Türkçede hem
kesinlik (precision) hem duyarlılık (recall) için kullanıldığından ikisi de raporlanır.
Çok sınıflı durumda her sınıf için "bu sınıf mı, değil mi" (bire karşı hepsi)
ayrımı yapılır, sonra sınıflar eşit ağırlıkla ortalanır (macro).
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from . import config

N_CLASSES = len(config.CLASSES)
LABELS = list(range(N_CLASSES))


def specificity_per_class(y_true, y_pred, n_classes: int = N_CLASSES) -> np.ndarray:
    """Her sınıf için özgüllük = TN / (TN + FP).

    TN: gerçekte o sınıf olmayan ve o sınıf diye tahmin edilmeyen örnekler.
    FP: gerçekte o sınıf olmayan ama o sınıf diye tahmin edilen örnekler.
    """
    cm = confusion_matrix(y_true, y_pred, labels=range(n_classes))
    tp = np.diag(cm)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    tn = cm.sum() - tp - fp - fn
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(tn + fp > 0, tn / (tn + fp), 0.0)


def compute_metrics(y_true, y_pred, y_proba=None) -> dict[str, float]:
    """Tek bir değerlendirme için tüm özet metrikler (sözlük, hepsi float)."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    out = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0),
        "specificity_macro": float(specificity_per_class(y_true, y_pred).mean()),
        "f1_macro": f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0),
        "f1_weighted": f1_score(y_true, y_pred, labels=LABELS, average="weighted", zero_division=0),
    }
    if y_proba is not None:
        out["roc_auc_ovr"] = roc_auc_score(y_true, y_proba, multi_class="ovr", average="macro", labels=LABELS)
    else:
        out["roc_auc_ovr"] = float("nan")
    return {k: float(v) for k, v in out.items()}


def per_class_report(y_true, y_pred) -> dict[str, dict[str, float]]:
    """Sınıf bazlı kesinlik, duyarlılık, özgüllük, F1 ve destek (örnek sayısı)."""
    prec = precision_score(y_true, y_pred, labels=LABELS, average=None, zero_division=0)
    rec = recall_score(y_true, y_pred, labels=LABELS, average=None, zero_division=0)
    spec = specificity_per_class(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, labels=LABELS, average=None, zero_division=0)
    support = np.bincount(np.asarray(y_true), minlength=N_CLASSES)
    return {
        cls: {
            "precision": float(prec[i]),
            "recall": float(rec[i]),
            "specificity": float(spec[i]),
            "f1": float(f1[i]),
            "support": int(support[i]),
        }
        for i, cls in enumerate(config.CLASSES)
    }


METRIC_NAMES = [
    "accuracy",
    "precision_macro",
    "recall_macro",
    "specificity_macro",
    "f1_macro",
    "f1_weighted",
    "roc_auc_ovr",
]
