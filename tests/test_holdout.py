"""Holdout script'i: tek kullanım koruması, kuru çalıştırma ve çıktılar (geçici bölme, geçici klasör)."""
import json

import pandas as pd
import pytest

from conftest import load_script
from zeytingoz import config
from zeytingoz.data import load_split

ARGS = ["--model", "logreg", "--params", '{"C": 0.01}', "--no-bundle"]


@pytest.fixture
def holdout():
    return load_script("evaluate_holdout")


def test_dry_run_touches_nothing(holdout, dev_split, capsys):
    assert holdout.main(ARGS + ["--dry-run"]) is None
    out = capsys.readouterr().out
    split = pd.read_csv(dev_split)["split"].value_counts()
    assert "Kuru çalıştırma" in out and f"test: {split['test']} görüntü" in out
    assert f"Eğitim (train+val): {split['train'] + split['val']}" in out
    assert not config.output_dir().exists()  # ne klasör ne log


def test_run_writes_outputs_and_log(holdout, dev_split):
    report = holdout.main(ARGS)
    out_dir = config.output_dir("holdout")
    assert out_dir == config.RESULTS_DIR / "dev" / "holdout"  # geçici bölme -> results/dev
    for name in ("metrics.json", "confusion_matrix.png", "roc_curves.png", "test_predictions.csv"):
        assert (out_dir / name).exists(), name

    metrics = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
    assert set(metrics["per_class"]) == set(config.CLASSES)
    assert metrics["metrics"]["f1_macro"] == pytest.approx(report["metrics"]["f1_macro"])

    preds = pd.read_csv(out_dir / "test_predictions.csv")
    assert {"md5", "path", "y_true", "y_pred", "confidence"} <= set(preds.columns)
    assert all(f"proba_{c}" in preds for c in config.CLASSES)
    _, _, idx_te = load_split("test")
    _, _, idx_tr = load_split("train")
    _, _, idx_va = load_split("val")
    assert set(preds["md5"]) == set(idx_te["md5"])  # tahminler yalnızca test görüntüleri
    assert not set(preds["md5"]) & (set(idx_tr["md5"]) | set(idx_va["md5"]))
    official = pd.read_csv(config.DEFAULT_SPLITS_PATH)
    assert not set(preds["md5"]) & set(official.loc[official["split"] == "test", "md5"])

    log = pd.read_csv(config.output_dir("holdout_log.csv"))
    assert len(log) == 1 and log.loc[0, "model"] == "logreg" and len(str(log.loc[0, "git_commit"])) >= 7
    assert not log.loc[0, "forced"] and log.loc[0, "dev_split"]


def test_second_run_is_refused_then_forced(holdout, dev_split, capsys):
    holdout.main(ARGS)
    with pytest.raises(SystemExit, match="zaten kullanılmış"):
        holdout.main(ARGS)
    assert "daha önce 1 kez kullanıldı" in capsys.readouterr().out

    holdout.main(ARGS + ["--force"])
    log = pd.read_csv(config.output_dir("holdout_log.csv"))
    assert len(log) == 2 and bool(log.loc[1, "forced"])
    assert list(config.output_dir().glob("holdout_prev_*"))  # eski çıktılar silinmedi, kenara alındı


def test_from_results_refused_on_real_split(holdout, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "SPLITS_PATH", config.DEFAULT_SPLITS_PATH)
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path / "results")
    with pytest.raises(SystemExit, match="yalnızca geçici bölmede"):
        holdout.main(["--from-results", "--no-bundle"])


def test_from_results_picks_best_on_dev_split(holdout, dev_split, tmp_path, capsys):
    results = tmp_path / "smoke"
    results.mkdir()
    pd.DataFrame([
        {"method": "grid", "model": "logreg", "seed": 42, "trial": 0, "params": '{"C": 0.001}', "f1_macro_mean": 0.90},
        {"method": "grid", "model": "knn", "seed": 42, "trial": 0, "params": '{"n_neighbors": 7}', "f1_macro_mean": 0.95},
    ]).to_csv(results / "grid_results.csv", index=False)
    holdout.main(["--from-results", "--results-dir", str(results), "--dry-run"])
    out = capsys.readouterr().out
    assert "(knn)" in out and "'n_neighbors': 7" in out  # en yüksek f1_macro_mean satırı


def test_requires_model_or_from_results(holdout, dev_split):
    with pytest.raises(SystemExit):
        holdout.main(["--no-bundle"])
