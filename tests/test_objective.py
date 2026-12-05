import json

import numpy as np

from zeytingoz.objective import RESULT_COLUMNS, cv_folds, evaluate, make_row


def _toy_data(n=150, d=20, seed=0):
    rng = np.random.default_rng(seed)
    y = np.repeat([0, 1, 2], n // 3)
    X = rng.normal(size=(n, d)) + y[:, None] * 1.5
    groups = np.arange(n) // 2  # ikişerli gruplar (yakın kopyaları taklit eder)
    return X.astype(np.float32), y, groups


def test_folds_never_split_a_group():
    X, y, groups = _toy_data()
    for tr, te in cv_folds(y, groups):
        assert not set(groups[tr]) & set(groups[te])


def test_evaluate_returns_all_columns_and_is_deterministic():
    X, y, groups = _toy_data()
    a = evaluate("logreg", {"C": 1.0}, X, y, groups)
    b = evaluate("logreg", {"C": 1.0}, X, y, groups, n_jobs=2)
    assert a["fold_f1_macro"] == b["fold_f1_macro"]
    assert len(json.loads(a["fold_f1_macro"])) == 5
    assert 0.9 < a["f1_macro_mean"] <= 1.0
    row = make_row("grid", "logreg", 42, 0, {"C": 1.0}, a)
    assert set(RESULT_COLUMNS) == set(row)
