"""Ön kayıtlı holdout parçaları: final konfigürasyon, özetler, metrikler, group_id bootstrap."""
import json

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import precision_score, recall_score

from zeytingoz import config
from zeytingoz import holdout as H
from zeytingoz.calibration import expected_calibration_error

PREREG_KEYS = {
    "accuracy", "precision_macro", "recall_macro", "f1_macro", "precision_weighted", "recall_weighted",
    "f1_weighted", "specificity_healthy", "specificity_aculus_olearius", "specificity_peacock_spot",
    "roc_auc_ovr", "ece", "abstention_coverage", "abstention_accuracy_answered", "ood_false_reject_rate",
}


def toy(n=120, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 3, n)
    logits = rng.normal(size=(n, 3)) + 2.0 * np.eye(3)[y]
    proba = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    return y, proba, rng.uniform(0, 0.6, n), np.arange(n) // 3


# --- Final konfigürasyon --------------------------------------------------------------
def test_final_config_is_bayes_seed43_trial5_and_matches_val_comparison():
    model, params, source = H.final_config()
    assert model == "logreg"
    assert params == {"C": 0.03815823389432584, "class_weight": None}
    assert (source["method"], source["search_seed"], source["zero_based_trial"]) == ("bayes", 43, 5)
    val = pd.read_csv(config.ROOT / "results" / "model_selection" / "val_comparison.csv")
    row = val[val["name"] == "Lojistik Regresyon (dondurulmuş)"].iloc[0]
    assert H.same_params(json.loads(row["params"]), params)
    assert row["source"] == "bayes seed 43 deneme 5"


def test_abstention_grid_is_040_to_099_step_001():
    grid = H.ABSTENTION_THRESHOLDS
    assert len(grid) == 60 and grid[0] == 0.40 and grid[-1] == 0.99
    assert np.allclose(np.diff(grid), 0.01)


def test_committed_preregistration_matches_threshold_files():
    prereg = json.loads((config.ROOT / "results" / "final" / "preregistration.json").read_text(encoding="utf-8"))
    abstention = json.loads((config.ROOT / "results" / "final" / "abstention_threshold.json").read_text(encoding="utf-8"))
    ood = json.loads(config.OOD_THRESHOLD_JSON.read_text(encoding="utf-8"))
    assert prereg["thresholds"]["abstention"]["threshold"] == abstention["threshold"]
    assert prereg["thresholds"]["ood"]["threshold"] == ood["threshold"]
    assert prereg["training"] == {"fit_on": "train+val", "n_train": 2313, "n_val": 496, "n_fit": 2809,
                                  "test": {"n": 497, "single_use": True}}
    assert not prereg["dev_split"] and not abstention["test_loaded"]
    assert set(prereg["hashes"]["data"]) == set(H.PINNED_DATA) and set(prereg["hashes"]["code"]) == set(H.PINNED_CODE)


# --- Özetler ve ön kayıt doğrulaması --------------------------------------------------
def test_content_sha256_ignores_line_endings_only_for_text(tmp_path):
    lf, crlf = tmp_path / "a.json", tmp_path / "b.json"
    lf.write_bytes(b'{"x": 1}\n')
    crlf.write_bytes(b'{"x": 1}\r\n')
    assert H.content_sha256(lf) == H.content_sha256(crlf)
    bin_lf, bin_crlf = tmp_path / "a.npy", tmp_path / "b.npy"
    bin_lf.write_bytes(b"\x00\n")
    bin_crlf.write_bytes(b"\x00\r\n")
    assert H.content_sha256(bin_lf) != H.content_sha256(bin_crlf)


def _prereg_on(root, params):
    for rel in [*H.PINNED_DATA.values(), *H.PINNED_CODE]:
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_bytes(f"içerik {rel}\n".encode())  # LF; Windows write_text CRLF yazar
    return {"final_model": {"model": "logreg", "params": params}, "hashes": H.pinned_hashes(root)}


def test_verify_preregistration_accepts_identical_and_flags_every_change(tmp_path):
    params = {"C": 0.5, "class_weight": None}
    prereg = _prereg_on(tmp_path, params)
    assert H.verify_preregistration(prereg, "logreg", dict(params), tmp_path) == []

    (tmp_path / H.PINNED_DATA["ood_threshold"]).write_text("değişti\n", encoding="utf-8")
    (tmp_path / "src/zeytingoz/models.py").write_text("değişti\n", encoding="utf-8")
    (tmp_path / H.PINNED_DATA["splits"]).unlink()
    problems = H.verify_preregistration(prereg, "svm", {"C": 0.6, "class_weight": None}, tmp_path)
    text = "\n".join(problems)
    assert len(problems) == 5
    for needle in ("model:", "parametreler:", "app/ood_threshold.json", "src/zeytingoz/models.py",
                   "data/processed/splits.csv yok"):
        assert needle in text


def test_verify_preregistration_ignores_crlf_checkout(tmp_path):
    prereg = _prereg_on(tmp_path, {"C": 1.0})
    path = tmp_path / H.PINNED_DATA["splits"]
    path.write_bytes(path.read_bytes().replace(b"\n", b"\r\n"))
    assert H.verify_preregistration(prereg, "logreg", {"C": 1.0}, tmp_path) == []


# --- Metrikler ------------------------------------------------------------------------
def test_classification_metrics_cover_preregistered_list():
    y, proba, _, _ = toy()
    m = H.classification_metrics(y, proba)
    y_pred = proba.argmax(axis=1)
    assert m["precision_weighted"] == pytest.approx(precision_score(y, y_pred, average="weighted"))
    assert m["recall_weighted"] == pytest.approx(recall_score(y, y_pred, average="weighted"))
    assert m["recall_weighted"] == pytest.approx(m["accuracy"])  # ağırlıklı duyarlılık = doğruluk
    assert m["ece"] == pytest.approx(expected_calibration_error(y, proba, 15))
    assert PREREG_KEYS - {"abstention_coverage", "abstention_accuracy_answered", "ood_false_reject_rate"} == set(m)


def test_specificity_per_class_on_hand_example():
    y = np.array([0, 0, 1, 2])
    proba = np.eye(3)[[0, 1, 1, 2]] * 0.9 + 0.1 / 3  # tahmin: 0, 1, 1, 2
    m = H.classification_metrics(y, proba)
    assert m["specificity_healthy"] == 1.0                    # 0 diye tahmin edilen sağlıklı olmayan yok
    assert m["specificity_aculus_olearius"] == pytest.approx(2 / 3)  # 3 negatiften 1'i 1 diye tahmin edildi
    assert m["specificity_peacock_spot"] == 1.0


def test_abstention_metrics_answer_at_or_above_threshold():
    y = np.array([0, 1, 2, 0])
    proba = np.array([[0.9, 0.05, 0.05], [0.5, 0.4, 0.1], [0.2, 0.2, 0.6], [0.3, 0.6, 0.1]])
    m = H.abstention_metrics(y, proba, threshold=0.6)  # güven 0,9 0,5 0,6 0,6 -> 3 cevap; 0,6 dahil
    assert m["abstention_coverage"] == 0.75
    assert m["abstention_accuracy_answered"] == pytest.approx(2 / 3)
    assert np.isnan(H.abstention_metrics(y, proba, threshold=0.95)["abstention_accuracy_answered"])


def test_ood_false_reject_rate_is_strictly_above_threshold():
    assert H.ood_false_reject_rate([0.1, 0.30764, 0.4, 0.2], 0.30764) == 0.25  # eşiğe eşit skor reddedilmez


# --- group_id bootstrap ---------------------------------------------------------------
def test_group_bootstrap_draws_whole_groups_and_is_reproducible():
    groups = np.array([7, 7, 7, 3, 9, 9])
    sizes = {7: 3, 3: 1, 9: 2}
    seen = []

    def statistic(idx):
        seen.append(idx)
        return {"n": float(len(idx))}

    draws = H.group_bootstrap(statistic, groups, n_boot=200, seed=1)
    for idx in seen:
        counts = pd.Series(groups[idx]).value_counts()
        assert all(counts[g] % sizes[g] == 0 for g in counts.index)  # grup ya hiç ya bütün olarak
    again = H.group_bootstrap(statistic, groups, n_boot=200, seed=1)
    assert np.array_equal(draws["n"], again["n"])
    assert len(draws["n"]) == 200 and draws["n"].min() >= 3 and draws["n"].max() <= 9


def test_percentile_ci_skips_undefined_draws():
    draws = {"m": np.array([np.nan, 1.0, 2.0, 3.0, np.nan])}
    ci = H.percentile_ci({"m": 2.0}, draws, level=0.5)
    assert ci["m"] == {"estimate": 2.0, "ci_low": 1.5, "ci_high": 2.5, "n_valid": 3}


def test_bootstrap_report_has_every_preregistered_scalar_with_ci():
    y, proba, ood, groups = toy()
    report = H.bootstrap_report(y, proba, ood, groups, abstention_threshold=0.57, ood_threshold=0.30764,
                                n_boot=100, seed=42)
    assert set(report) == PREREG_KEYS
    for key, r in report.items():
        assert r["n_valid"] == 100, key
        assert r["ci_low"] <= r["estimate"] <= r["ci_high"] or key == "ece", key  # ECE yanlı; nokta dışarıda kalabilir
    assert report["ood_false_reject_rate"]["estimate"] == pytest.approx(np.mean(ood > 0.30764))
    again = H.bootstrap_report(y, proba, ood, groups, 0.57, 0.30764, n_boot=100, seed=42)
    assert again == report  # seed 42 ile birebir tekrarlanır


def test_group_bootstrap_ci_is_wider_than_image_level_when_groups_are_correlated():
    # Her grup 4 aynı görüntü: gerçek bağımsız örnek sayısı 4 kat az; gruplu aralık daha geniş olmalı.
    y, proba, ood, _ = toy(n=60, seed=3)
    y, proba, ood = (np.repeat(a, 4, axis=0) for a in (y, proba, ood))
    grouped = H.bootstrap_report(y, proba, ood, np.arange(len(y)) // 4, 0.57, 0.3, n_boot=300)
    per_image = H.bootstrap_report(y, proba, ood, np.arange(len(y)), 0.57, 0.3, n_boot=300)
    width = lambda r: r["accuracy"]["ci_high"] - r["accuracy"]["ci_low"]  # noqa: E731
    assert width(grouped) > 1.4 * width(per_image)


def test_bootstrap_report_rejects_misaligned_inputs():
    y, proba, ood, groups = toy()
    with pytest.raises(ValueError, match="aynı uzunlukta"):
        H.bootstrap_report(y, proba, ood[:-1], groups, 0.5, 0.3)
