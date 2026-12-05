import pandas as pd
import pytest

from zeytingoz.results import best_so_far, load_search_results, summarize_best


def _rows():
    rows = []
    # grid: tek seed; random: iki seed. Skorlar elle seçildi ki beklenen değer belli olsun.
    for trial, f1 in enumerate([0.80, 0.90, 0.85]):
        rows.append({"method": "grid", "model": "logreg", "seed": 42, "trial": trial, "f1_macro_mean": f1})
    for seed, scores in {42: [0.70, 0.95, 0.60], 43: [0.88, 0.80, 0.91]}.items():
        for trial, f1 in enumerate(scores):
            rows.append({"method": "random", "model": "logreg", "seed": seed, "trial": trial, "f1_macro_mean": f1})
    return pd.DataFrame(rows)


def test_load_search_results_empty_and_concat(tmp_path):
    assert load_search_results(tmp_path).empty
    df = _rows()
    df[df.method == "grid"].to_csv(tmp_path / "grid_results.csv", index=False)
    df[df.method == "random"].to_csv(tmp_path / "random_results.csv", index=False)
    (tmp_path / "notlar.csv").write_text("x\n1\n")  # *_results.csv olmayan dosya alınmaz
    assert len(load_search_results(tmp_path)) == len(df)


def test_summarize_best_uses_best_per_seed():
    mean, std = summarize_best(_rows())
    assert list(mean.columns) == ["grid", "random"]
    assert mean.loc["logreg", "grid"] == pytest.approx(0.90)
    assert mean.loc["logreg", "random"] == pytest.approx((0.95 + 0.91) / 2)
    assert std.loc["logreg", "grid"] == 0.0


def test_best_so_far_is_running_max_averaged_over_seeds():
    curve = best_so_far(_rows(), "logreg")
    assert list(curve.index) == [1, 2, 3]
    assert list(curve["grid"]) == pytest.approx([0.80, 0.90, 0.90])
    assert list(curve["random"]) == pytest.approx([(0.70 + 0.88) / 2, (0.95 + 0.88) / 2, (0.95 + 0.91) / 2])
