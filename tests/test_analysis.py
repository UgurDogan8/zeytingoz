import json

import numpy as np
import pandas as pd
import pytest

from zeytingoz import config
from zeytingoz.analysis import (
    best_params,
    best_so_far,
    grid_note,
    load_search_results,
    run_sequences,
    summary_table,
)

GRID = [0.80, 0.90, 0.85]
RANDOM = {42: [0.70, 0.95, 0.60], 43: [0.88, 0.80, 0.91]}


def _rows():
    rows = []
    for trial, f1 in enumerate(GRID):
        rows.append({"method": "grid", "model": "logreg", "seed": 42, "trial": trial, "f1_macro_mean": f1,
                     "params": json.dumps({"C": [0.01, 0.1, 1.0][trial]}), "fit_seconds": 1.0, "wall_seconds": 0.5})
    for seed, scores in RANDOM.items():
        for trial, f1 in enumerate(scores):
            rows.append({"method": "random", "model": "logreg", "seed": seed, "trial": trial, "f1_macro_mean": f1,
                         "params": json.dumps({"C": 0.5 + trial}), "fit_seconds": 2.0, "wall_seconds": 1.0})
    return pd.DataFrame(rows)


def test_load_search_results_empty_and_concat(tmp_path):
    assert load_search_results(tmp_path).empty
    df = _rows()
    df[df.method == "grid"].to_csv(tmp_path / "grid_results.csv", index=False)
    df[df.method == "random"].to_csv(tmp_path / "random_results.csv", index=False)
    (tmp_path / "notlar.csv").write_text("x\n1\n")  # *_results.csv olmayan dosya alınmaz
    assert len(load_search_results(tmp_path)) == len(df)


def test_hashed_results_flow_into_reports_and_different_protocols_cannot_mix(tmp_path):
    df = _rows().assign(protocol_hash="a" * 64)
    df[df.method == "grid"].to_csv(tmp_path / "grid_results.csv", index=False)
    random_csv = tmp_path / "random_results.csv"
    df[df.method == "random"].to_csv(random_csv, index=False)
    loaded = load_search_results(tmp_path)
    assert set(loaded["protocol_hash"]) == {"a" * 64}
    pd.testing.assert_frame_equal(summary_table(loaded), summary_table(df))
    df[df.method == "random"].assign(protocol_hash="b" * 64).to_csv(random_csv, index=False)
    with pytest.raises(ValueError, match="protocol_hash"):
        load_search_results(tmp_path)


def test_grid_without_permutation_follows_fixed_order():
    curve = best_so_far(_rows(), "logreg", grid_permutations=0)
    grid = curve[curve.method == "grid"]
    assert list(grid["mean"]) == pytest.approx([0.80, 0.90, 0.90])
    assert list(grid["std"]) == [0, 0, 0] and list(grid["n_runs"]) == [1, 1, 1]


def test_grid_permutations_use_config_seeds_and_reorder_only():
    runs = [r for r in run_sequences(_rows(), "logreg", grid_permutations=5) if r["method"] == "grid"]
    assert [r["run"] for r in runs] == [f"perm{s}" for s in config.SEEDS]
    for r, s in zip(runs, config.SEEDS):
        expected = np.array(GRID)[np.random.default_rng(s).permutation(3)]
        np.testing.assert_allclose(r["scores"], expected)  # yalnızca yeniden sıralama, yeni skor yok
    curve = best_so_far(_rows(), "logreg", grid_permutations=5)
    grid = curve[curve.method == "grid"]
    assert grid["n_runs"].eq(5).all()
    assert grid["mean"].iloc[-1] == pytest.approx(0.90)  # son denemede herkes en iyiyi görmüş
    with pytest.raises(ValueError):
        run_sequences(_rows(), "logreg", grid_permutations=len(config.SEEDS) + 1)


def test_random_curve_is_mean_and_std_over_seeds():
    curve = best_so_far(_rows(), "logreg")
    rnd = curve[curve.method == "random"]
    a, b = np.maximum.accumulate(RANDOM[42]), np.maximum.accumulate(RANDOM[43])
    assert list(rnd["mean"]) == pytest.approx(list((a + b) / 2))
    assert list(rnd["std"]) == pytest.approx(list(np.abs(a - b) / 2))
    assert list(curve["method"].unique()) == ["grid", "random"]


def test_summary_table_values():
    table = summary_table(_rows(), grid_permutations=0).set_index(["model", "method"])
    g, r = table.loc[("logreg", "grid")], table.loc[("logreg", "random")]
    assert g["best_mean"] == pytest.approx(0.90) and g["best_std"] == 0 and g["trials_to_best"] == 2
    assert r["best_mean"] == pytest.approx((0.95 + 0.91) / 2) and r["best_std"] == pytest.approx(0.02)
    assert r["trials_to_best"] == pytest.approx((2 + 3) / 2)  # seed 42: 2. deneme, seed 43: 3. deneme
    assert g["fit_seconds"] == 3.0 and r["fit_seconds"] == 6.0 and r["n_trials"] == 3 and r["n_runs"] == 2


def test_best_params_per_method():
    bp = best_params(_rows(), "logreg")
    assert list(bp["method"]) == ["grid", "random"]
    assert json.loads(bp.loc[0, "params"]) == {"C": 0.1} and bp.loc[1, "f1_macro_mean"] == 0.95


def test_grid_note_mentions_permutations():
    assert grid_note(5) == "Grid eğrisi, grid noktalarının 5 rastgele sırasının ortalamasıdır."
