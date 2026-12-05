"""Olasılık kalibrasyonu ölçütleri ve çekimser kalma eşiğinin seçimi (saf fonksiyonlar).

Güven = en yüksek sınıf olasılığı. Model güveni eşiğin altındaysa cevap vermez ("Emin değilim").
"""
from __future__ import annotations

import numpy as np

THRESHOLD_GRID = np.round(np.arange(0.34, 1.0, 0.01), 2)  # 3 sınıfta güven her zaman >= 1/3
RULES = ("accuracy", "coverage")


def expected_calibration_error(y_true, proba, n_bins: int = 15) -> float:
    """En yüksek olasılık üzerinden ECE: kutulardaki |doğruluk - ortalama güven| farkının ağırlıklı ortalaması."""
    conf, correct = _conf_correct(y_true, proba)
    bins = np.minimum((conf * n_bins).astype(int), n_bins - 1)  # eşit genişlikte kutular, 1.0 son kutuda
    ece = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


def reliability_table(y_true, proba, n_bins: int = 15) -> list[dict]:
    """Güvenilirlik diyagramı için kutu başına ortalama güven, doğruluk ve örnek sayısı."""
    conf, correct = _conf_correct(y_true, proba)
    bins = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    return [
        {"bin_low": b / n_bins, "bin_high": (b + 1) / n_bins, "n": int(m.sum()),
         "confidence": float(conf[m].mean()), "accuracy": float(correct[m].mean())}
        for b in range(n_bins) if (m := bins == b).any()
    ]


def multiclass_brier(y_true, proba) -> float:
    onehot = np.eye(proba.shape[1])[np.asarray(y_true)]
    return float(((proba - onehot) ** 2).sum(axis=1).mean())


def coverage_accuracy(y_true, proba, thresholds=THRESHOLD_GRID) -> dict[str, np.ndarray]:
    """Her eşik için kapsama (cevap verilen oran) ve cevap verilen örneklerdeki doğruluk."""
    conf, correct = _conf_correct(y_true, proba)
    coverage, accuracy = [], []
    for t in thresholds:
        answered = conf >= t
        coverage.append(answered.mean())
        accuracy.append(correct[answered].mean() if answered.any() else np.nan)
    return {"threshold": np.asarray(thresholds, dtype=float), "coverage": np.array(coverage),
            "accuracy": np.array(accuracy)}


def select_threshold(curve: dict[str, np.ndarray], rule: str, target: float) -> float | None:
    """Önceden belirlenmiş kurala göre eşik; ulaşılamıyorsa None.

    accuracy: cevap verilen örneklerde doğruluk >= target olan EN DÜŞÜK eşik.
    coverage: kapsama >= target olan EN YÜKSEK eşik.
    """
    t, cov, acc = curve["threshold"], curve["coverage"], curve["accuracy"]
    if rule == "accuracy":
        ok = np.where((cov > 0) & (np.nan_to_num(acc, nan=-1) >= target))[0]
        return float(t[ok[0]]) if len(ok) else None
    if rule == "coverage":
        ok = np.where(cov >= target)[0]
        return float(t[ok[-1]]) if len(ok) else None
    raise ValueError(f"Bilinmeyen kural: {rule}. Seçenekler: {RULES}")


def _conf_correct(y_true, proba) -> tuple[np.ndarray, np.ndarray]:
    proba = np.asarray(proba, dtype=float)
    return proba.max(axis=1), (proba.argmax(axis=1) == np.asarray(y_true)).astype(float)
