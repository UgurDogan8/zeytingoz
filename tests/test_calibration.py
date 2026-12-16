import json

import numpy as np
import pandas as pd
import pytest
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from conftest import load_script
from zeytingoz import config
from zeytingoz.calibration import coverage_accuracy, expected_calibration_error, select_threshold
from zeytingoz.models import DecisionSoftmax, build_model
from zeytingoz.objective import cv_folds


def _toy(n=150, d=20, seed=0):
    rng = np.random.default_rng(seed)
    y = np.repeat([0, 1, 2], n // 3)
    X = rng.normal(size=(n, d)) + y[:, None] * 0.8
    return X, y, np.arange(n) // 2  # ikişerli gruplar


# --- build_model(calibration=...) ---------------------------------------------------
def test_svm_default_uses_grouped_platt_and_scales_inside_each_calibration_fit(monkeypatch):
    X, y, groups = _toy()
    fitted_rows = []
    fit = StandardScaler.fit

    def spy(self, X, *args, **kwargs):
        fitted_rows.append(X.copy())
        return fit(self, X, *args, **kwargs)

    monkeypatch.setattr(StandardScaler, "fit", spy)
    model = build_model("svm", {"C": 1.0}).fit(X, y, clf__groups=groups)
    clf = model.named_steps["clf"]
    assert isinstance(clf, CalibratedClassifierCV)
    assert (clf.method, clf.cv, clf.ensemble) == ("sigmoid", 3, False)  # aramalardaki davranış
    assert len(model.steps) == 1
    assert type(clf.estimator.named_steps["scaler"]) is StandardScaler
    assert type(clf.estimator.named_steps["svc"]) is SVC
    assert len(fitted_rows) == 4
    for fitted, (train, val) in zip(fitted_rows, cv_folds(y, groups, n_splits=3)):
        np.testing.assert_array_equal(fitted, X[train])
        assert not set(groups[train]) & set(groups[val])
    np.testing.assert_array_equal(fitted_rows[-1], X)
    assert np.array_equal(model.predict(X), model.classes_[model.predict_proba(X).argmax(axis=1)])


@pytest.mark.parametrize("method", ["sigmoid", "isotonic"])
def test_svm_calibration_is_a_single_layer(method):
    X, y, groups = _toy()
    folds = cv_folds(y, groups, n_splits=3)
    model = build_model("svm", {"C": 1.0}, calibration=method, calibration_cv=folds)
    model.fit(X, y, clf__groups=groups)
    clf = model.named_steps["clf"]
    assert isinstance(clf, CalibratedClassifierCV) and clf.method == method
    assert type(clf.estimator.named_steps["svc"]) is SVC
    for fitted in clf.calibrated_classifiers_:
        assert type(fitted.estimator.named_steps["svc"]) is SVC
    assert clf.cv is folds  # gruplu katlar aynen kullanıldı
    np.testing.assert_allclose(model.predict_proba(X).sum(axis=1), 1.0)


def test_svm_rejects_missing_groups_insufficient_groups_and_foreign_folds():
    X, y, groups = _toy()
    with pytest.raises(ValueError, match="group_id"):
        build_model("svm").fit(X, y)
    with pytest.raises(ValueError, match="3 farklı grup"):
        build_model("svm").fit(X, y, clf__groups=y)
    with pytest.raises(ValueError, match="fit girdisinin"):
        build_model("svm", calibration_cv=cv_folds(y, groups, n_splits=3, cv_seed=1)).fit(X, y, clf__groups=groups)


def test_svm_none_uses_softmax_of_decision_function():
    X, y, _ = _toy()
    model = build_model("svm", {"C": 1.0}, calibration="none").fit(X, y)
    clf = model.named_steps["clf"]
    assert isinstance(clf, DecisionSoftmax) and clf.proba_source == "softmax(decision_function)"
    assert type(clf.estimator_) is SVC and not hasattr(clf.estimator_, "predict_proba")  # olasılık SVC'den gelmiyor
    proba = model.predict_proba(X)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)
    assert (model.predict(X) == proba.argmax(axis=1)).all()


def test_other_models_get_the_same_single_layer():
    clf = build_model("logreg", {"C": 0.1}, calibration="isotonic").named_steps["clf"]
    assert isinstance(clf, CalibratedClassifierCV) and type(clf.estimator) is LogisticRegression
    assert type(build_model("logreg", calibration="none").named_steps["clf"]) is LogisticRegression
    with pytest.raises(ValueError, match="kalibrasyon"):
        build_model("logreg", calibration="platt")


# --- Ölçütler ve eşik kuralları ----------------------------------------------------
def test_ece_known_values():
    y = np.array([0, 0, 0, 1, 1])  # tahmin hep sınıf 0, güven 0.8 -> doğruluk 0.6
    proba = np.tile([0.8, 0.1, 0.1], (5, 1))
    assert expected_calibration_error(y, proba) == pytest.approx(0.2)
    assert expected_calibration_error(np.zeros(5, int), np.tile([1.0, 0, 0], (5, 1))) == pytest.approx(0.0)


def test_threshold_rules():
    y = np.array([0, 0, 0, 0, 1])
    proba = np.array([[0.95, 0.03, 0.02], [0.9, 0.05, 0.05], [0.8, 0.1, 0.1], [0.7, 0.2, 0.1], [0.6, 0.3, 0.1]])
    curve = coverage_accuracy(y, proba)  # son örnek (güven 0.6) yanlış
    assert select_threshold(curve, "accuracy", 1.0) == pytest.approx(0.61)  # en düşük eşik
    assert select_threshold(curve, "coverage", 0.8) == pytest.approx(0.7)  # en yüksek eşik
    assert select_threshold(curve, "accuracy", 1.01) is None  # ulaşılamaz


def test_config_reads_only_real_calibration_json(tmp_path):
    path = tmp_path / "abstain_threshold.json"
    assert config.load_abstain_threshold(path) == config.DEFAULT_ABSTAIN_THRESHOLD  # dosya yok
    path.write_text(json.dumps({"threshold": 0.83, "dev_split": False}), encoding="utf-8")
    assert config.load_abstain_threshold(path) == 0.83
    path.write_text(json.dumps({"threshold": 0.83, "dev_split": True}), encoding="utf-8")
    with pytest.raises(ValueError, match="geçici"):
        config.load_abstain_threshold(path)
    path.write_text(json.dumps({"threshold": 1.5, "dev_split": False}), encoding="utf-8")
    with pytest.raises(ValueError, match="aralığında"):
        config.load_abstain_threshold(path)
    path.write_text(json.dumps({"threshold": 0.5, "dev_split": False, "test_loaded": True}), encoding="utf-8")
    with pytest.raises(ValueError, match="test bölmesi"):
        config.load_abstain_threshold(path)


def test_app_threshold_is_preregistered_final_threshold():
    assert config.ABSTAIN_THRESHOLD_JSON == config.ROOT / "results" / "final" / "abstention_threshold.json"
    prereg = json.loads((config.ROOT / "results" / "final" / "preregistration.json").read_text(encoding="utf-8"))
    assert config.ABSTAIN_THRESHOLD == prereg["thresholds"]["abstention"]["threshold"] == 0.57


# --- Script -------------------------------------------------------------------------
def test_script_never_loads_test_split_and_writes_json(dev_split, monkeypatch):
    script = load_script("calibrate_threshold")
    requested = []
    real = script.load_split
    monkeypatch.setattr(script, "load_split", lambda s, *a, **k: requested.append(s) or real(s, *a, **k))
    report = script.main(["--model", "logreg", "--params", '{"C": 0.01}'])
    assert sorted(requested) == ["train", "val"]  # test bölmesi hiç yüklenmedi

    out = config.output_dir("calibration")
    assert out == config.RESULTS_DIR / "dev" / "calibration"
    data = json.loads((out / "abstain_threshold.json").read_text(encoding="utf-8"))
    assert data["dev_split"] is True and data["threshold"] == report["threshold"]
    assert set(data["methods"]) == {"none", "sigmoid", "isotonic"}
    assert data["calibration"] in data["methods"] and data["val_accuracy_answered"] >= 0.97
    for name in ("reliability_logreg.png", "coverage_accuracy_logreg.png", "coverage_accuracy_logreg.csv"):
        assert (out / name).exists()


def test_script_unreachable_target_writes_no_threshold(dev_split):
    script = load_script("calibrate_threshold")
    with pytest.raises(SystemExit, match="eşik yazılmadı"):
        script.main(["--model", "logreg", "--params", '{"C": 0.01}', "--methods", "none", "--target", "1.01"])
    assert not (config.output_dir("calibration") / "abstain_threshold.json").exists()


def test_holdout_packages_with_requested_calibration(dev_split):
    holdout = load_script("evaluate_holdout")
    report = holdout.main(["--model", "logreg", "--params", '{"C": 0.01}', "--calibration", "isotonic", "--no-bundle"])
    assert report["calibration"] == "isotonic"
    log = pd.read_csv(config.output_dir("holdout_trial_log.csv"))
    assert log.loc[0, "calibration"] == "isotonic"
