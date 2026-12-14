"""Sızıntı deneyi: gruplu ve grupsuz CV karşılaştırması."""
import json

import numpy as np
import pandas as pd
import pytest

from conftest import load_script
from zeytingoz import config, data
from zeytingoz.objective import cv_folds


def test_leaked_per_fold_counts_test_images_with_train_sibling():
    script = load_script("leakage_cv")
    groups = np.array([1, 1, 2, 3, 3, 4])
    folds = [(np.array([0, 2, 3]), np.array([1, 4, 5]))]  # 1 (grup 1) ve 4 (grup 3) sızar, 5 (grup 4) sızmaz
    assert script.leaked_per_fold(folds, groups) == [2]


def test_grouped_folds_never_leak_ungrouped_do():
    script = load_script("leakage_cv")
    with data.forbid_splits("val", "test"):
        _, y, idx = data.load_split("train")
    groups = idx["group_id"].to_numpy()
    assert script.leaked_per_fold(cv_folds(y, groups, cv_seed=43), groups) == [0] * 5
    assert sum(script.leaked_per_fold(script.ungrouped_folds(y, 43), groups)) > 0


def test_best_bayes_config_picks_highest_cv_f1(tmp_path):
    script = load_script("leakage_cv")
    path = tmp_path / "bayes.csv"
    pd.DataFrame({"model": ["logreg", "logreg", "svm"], "seed": [42, 43, 42], "trial": [0, 5, 1],
                  "params": [json.dumps({"C": 1.0}), json.dumps({"C": 0.04}), json.dumps({"C": 9})],
                  "f1_macro_mean": [0.95, 0.96, 0.99]}).to_csv(path, index=False)
    best = script.best_bayes_config(path)
    assert best == {"params": {"C": 0.04}, "seed": 43, "trial": 5, "hpo_f1_macro": 0.96}


def test_leakage_script_end_to_end(tmp_path, monkeypatch):
    script = load_script("leakage_cv")
    requested, real = [], data.load_split

    def spy(split, *a, **kw):
        requested.append(split)
        for forbidden in ("val", "test"):
            with pytest.raises(PermissionError):
                real(forbidden)
        return real(split, *a, **kw)

    monkeypatch.setattr(script, "load_split", spy)
    monkeypatch.setattr(config, "SEEDS", [42, 43])
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path / "results")
    bayes = tmp_path / "bayes.csv"
    pd.DataFrame({"model": ["logreg"], "seed": [42], "trial": [0], "params": [json.dumps({"C": 0.04})],
                  "f1_macro_mean": [0.95]}).to_csv(bayes, index=False)
    table = script.main(["--bayes-csv", str(bayes), "--out", str(tmp_path / "leak.csv")])
    assert requested == ["train"]
    assert list(zip(table["scheme"], table["seed"].astype(str))) == [
        ("grouped", "42"), ("grouped", "43"), ("grouped", "özet"),
        ("ungrouped", "42"), ("ungrouped", "43"), ("ungrouped", "özet")]
    assert (table.loc[table["scheme"] == "grouped", "leaked_test_images"] == 0).all()
    assert (table.loc[table["scheme"] == "ungrouped", "leaked_test_images"] > 0).all()
    assert (table["params"] == json.dumps({"C": 0.04})).all()
    assert (tmp_path / "results" / "figures" / "leakage_cv.png").exists()
