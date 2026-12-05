import numpy as np
import pytest
from sklearn.metrics import recall_score

from zeytingoz.metrics import compute_metrics, per_class_report, specificity_per_class


def test_specificity_hand_computed():
    # 0: doğru, yanlış(1) | 1: doğru, doğru | 2: doğru, yanlış(0)
    y_true = [0, 0, 1, 1, 2, 2]
    y_pred = [0, 1, 1, 1, 2, 0]
    # sınıf 0: negatifler {2,3,4,5}, biri (5) 0 tahmin edilmiş -> 3/4
    # sınıf 1: negatifler {0,1,4,5}, biri (1) 1 tahmin edilmiş -> 3/4
    # sınıf 2: negatifler {0,1,2,3}, hiçbiri 2 tahmin edilmemiş -> 4/4
    np.testing.assert_allclose(specificity_per_class(y_true, y_pred), [0.75, 0.75, 1.0])


def test_specificity_equals_recall_of_negative_class():
    # İkili durumda sınıf 1'in özgüllüğü, sınıf 0'ın duyarlılığına eşittir.
    rng = np.random.default_rng(0)
    y_true = rng.integers(0, 2, 200)
    y_pred = rng.integers(0, 2, 200)
    spec = specificity_per_class(y_true, y_pred, n_classes=2)
    assert spec[1] == pytest.approx(recall_score(y_true, y_pred, pos_label=0))


def test_perfect_predictions():
    y = np.array([0, 1, 2, 0, 1, 2])
    proba = np.eye(3)[y]
    m = compute_metrics(y, y, proba)
    for k in ["accuracy", "precision_macro", "recall_macro", "specificity_macro", "f1_macro", "roc_auc_ovr"]:
        assert m[k] == pytest.approx(1.0), k


def test_missing_class_in_predictions_does_not_crash():
    y_true = [0, 1, 2, 2]
    y_pred = [0, 0, 0, 0]
    m = compute_metrics(y_true, y_pred)
    assert 0.0 <= m["f1_macro"] <= 1.0
    assert np.isnan(m["roc_auc_ovr"])


def test_per_class_report_keys_and_support():
    rep = per_class_report([0, 0, 1, 2], [0, 1, 1, 2])
    assert set(rep) == {"healthy", "aculus_olearius", "peacock_spot"}
    assert rep["healthy"]["support"] == 2
    assert rep["peacock_spot"]["f1"] == pytest.approx(1.0)
