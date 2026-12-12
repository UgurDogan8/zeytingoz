"""run_search.py (smoke klasörü ve koruma) ve analyze_optuna.py: geçici bölme, geçici klasörler."""
import pandas as pd
import pytest

from conftest import load_script
from zeytingoz import config


def test_dev_split_refuses_to_write_real_results(dev_split):
    with pytest.raises(SystemExit, match="Geçici bölmeyle results/'a yazılmaz"):
        load_script("run_search").main(["--method", "grid", "--models", "logreg", "--max-trials", "1",
                                        "--out-dir", str(config.RESULTS_DIR)])
    assert not config.RESULTS_DIR.exists() or not any(config.RESULTS_DIR.glob("*_results.csv"))


def test_smoke_bayes_search_then_optuna_figures(dev_split, tmp_path):
    out = load_script("run_search").main(["--method", "bayes", "--models", "logreg", "--max-trials", "2",
                                          "--seeds", "42", "43"])
    assert out == config.RESULTS_DIR / "smoke" / "bayes"  # geçici bölmede varsayılan klasör
    df = pd.read_csv(out / "bayes_results.csv")
    assert len(df) == 4 and set(df["seed"]) == {42, 43}
    assert (out / "optuna.db").exists()

    fig_dir = tmp_path / "figs"
    paths = load_script("analyze_optuna").main(["--db", str(out / "optuna.db"), "--out-dir", str(fig_dir)])
    assert sorted(p.name for p in paths) == [
        "optimization_history_logreg.png", "param_importances_logreg.png", "slice_logreg.png"]
    assert all(p.stat().st_size > 10_000 for p in paths)

    with pytest.raises(SystemExit, match="svm"):
        load_script("analyze_optuna").main(["--db", str(out / "optuna.db"), "--models", "svm"])
