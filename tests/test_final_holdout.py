"""Ön kayıtlı holdout parçaları: final konfigürasyon, özetler, metrikler, group_id bootstrap."""
import hashlib
import json
import subprocess

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score, precision_score, recall_score

from conftest import load_script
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
    assert ci["m"] == {"estimate": 2.0, "ci_low": 1.5, "ci_high": 2.5, "n_valid": 3, "n_boot": 5}


# --- Tanımsız metrikler NaN (değişiklik 1, madde 4) ---------------------------------------
def onehot(pred, confidence=0.9):
    return np.eye(3)[pred] * (confidence - (1 - confidence) / 2) + (1 - confidence) / 2


def test_metrics_match_sklearn_when_everything_is_defined():
    y, proba, _, _ = toy()
    m, y_pred = H.classification_metrics(y, proba), proba.argmax(axis=1)
    for avg in ("macro", "weighted"):
        assert m[f"precision_{avg}"] == pytest.approx(precision_score(y, y_pred, average=avg))
        assert m[f"recall_{avg}"] == pytest.approx(recall_score(y, y_pred, average=avg))
        assert m[f"f1_{avg}"] == pytest.approx(f1_score(y, y_pred, average=avg))


def test_class_missing_from_sample_makes_macro_nan_not_zero():
    y, pred = np.array([0, 0, 1, 1]), np.array([0, 0, 1, 1])  # sınıf 2 ne örnekte ne tahminde
    m = H.classification_metrics(y, onehot(pred))
    for key in ("precision_macro", "recall_macro", "f1_macro", "roc_auc_ovr"):
        assert np.isnan(m[key]), key
    for key in ("precision_weighted", "recall_weighted", "f1_weighted", "accuracy"):
        assert m[key] == 1.0, key  # desteği 0 olan sınıfın ağırlığı 0
    assert m["specificity_peacock_spot"] == 1.0  # 4 negatif, hiçbiri 2 diye tahmin edilmedi: tanımlı


def test_never_predicted_class_has_nan_precision_but_zero_recall_and_f1():
    y, pred = np.array([0, 1, 2, 2]), np.array([0, 1, 1, 1])  # sınıf 2 var ama hiç tahmin edilmedi
    m = H.classification_metrics(y, onehot(pred))
    assert np.isnan(m["precision_macro"]) and np.isnan(m["precision_weighted"])
    assert m["recall_macro"] == pytest.approx((1 + 1 + 0) / 3)  # duyarlılık tanımlı: 0
    assert m["f1_macro"] == pytest.approx((1 + 0.5 + 0) / 3)    # F1 tanımlı: sınıf örnekte var


def test_specificity_undefined_when_every_image_is_that_class():
    m = H.classification_metrics(np.zeros(5, dtype=int), onehot(np.zeros(5, dtype=int)))
    assert np.isnan(m["specificity_healthy"])  # negatif yok: TN + FP = 0
    assert m["specificity_aculus_olearius"] == 1.0 and m["specificity_peacock_spot"] == 1.0


def test_bootstrap_ci_uses_only_defined_draws_and_reports_their_count():
    # Kusursuz tahmin; sınıf 2 tek bir grupta. O grubu içermeyen tekrarlarda makro duyarlılık tanımsız.
    y = np.array([0] * 20 + [1] * 20 + [2] * 2)
    groups = np.r_[np.arange(40), [40, 40]]
    report = H.bootstrap_report(y, onehot(y), np.zeros(len(y)), groups, 0.57, 0.3, n_boot=200, seed=0)
    r = report["recall_macro"]
    assert 0 < r["n_valid"] < r["n_boot"] == 200
    assert r["ci_low"] == r["ci_high"] == 1.0  # eskiden tanımsız tekrarlar 0 sayılır, aralık 2/3'e inerdi
    assert report["accuracy"]["n_valid"] == 200  # doğruluk her tekrarda tanımlı


# --- Akışlı özet ve ön kayıt değişikliği ------------------------------------------------
@pytest.mark.parametrize("chunk_size", [1, 2, 3, 7, 1 << 20])
def test_streamed_content_sha256_equals_whole_file_hash(tmp_path, chunk_size):
    raw = b"a,b\r\n1,2\r\n\r\nyaln\xc4\xb1z \r ve \r\r\n son\r"
    text, binary = tmp_path / "x.csv", tmp_path / "x.npy"
    text.write_bytes(raw)
    binary.write_bytes(raw)
    assert H.content_sha256(text, chunk_size) == hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()
    assert H.content_sha256(binary, chunk_size) == hashlib.sha256(raw).hexdigest()


def test_committed_preregistration_is_amendment_1_of_078b677():
    writer = load_script("write_preregistration")
    new = json.loads((config.ROOT / "results" / "final" / "preregistration.json").read_text(encoding="utf-8"))
    blob = subprocess.run(["git", "show", "078b677:results/final/preregistration.json"], cwd=config.ROOT,
                          capture_output=True, check=True).stdout
    old = json.loads(blob.decode("utf-8"))
    amendment = new["amendment"]
    assert amendment["number"] == 1 and amendment["amends"]["commit"].startswith("078b677")
    assert amendment["amends"]["sha256"] == hashlib.sha256(blob.replace(b"\r\n", b"\n")).hexdigest()
    assert (config.ROOT / amendment["document"]).exists()
    assert writer.frozen_differences(old, new) == []  # model, eşikler, A9, raporlar aynı
    assert new["thresholds"]["abstention"]["threshold"] == 0.57
    assert new["thresholds"]["ood"]["threshold"] == pytest.approx(0.30764, abs=1e-5)
    assert set(amendment["code_hash_changes"]) == {"scripts/evaluate_holdout.py", "src/zeytingoz/holdout.py",
                                                   "src/zeytingoz/data.py"}
    assert not new["git_dirty"] and new["single_use_guard"]["force"] == "yok"


def test_amendment_cannot_touch_frozen_fields():
    writer = load_script("write_preregistration")
    old = json.loads(subprocess.run(["git", "show", "078b677:results/final/preregistration.json"], cwd=config.ROOT,
                                    capture_output=True, check=True).stdout.decode("utf-8"))
    new = json.loads(json.dumps(old))
    new["hashes"]["code"]["src/zeytingoz/data.py"] = "yeni"
    new["rules"] = ["değişebilir"]
    assert writer.frozen_differences(old, new) == []  # kod özetleri ve kurallar değişebilir
    for path, value in ((("thresholds", "abstention", "threshold"), 0.6), (("final_model", "params", "C"), 1.0),
                        (("hashes", "data", "splits", "sha256"), "x"), (("reports",), []),
                        (("statistics", "bootstrap", "repeats"), 999)):
        changed = json.loads(json.dumps(new))
        target = changed
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = value
        assert writer.frozen_differences(old, changed), path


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
