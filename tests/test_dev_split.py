import pandas as pd
import pytest

from conftest import load_script
from zeytingoz import config
from zeytingoz.data import load_embeddings, load_split


def test_dev_split_matches_a9_and_never_splits_a_group(dev_split_file):
    _, _, index = load_embeddings()
    split = index.merge(pd.read_csv(dev_split_file), on="md5", validate="one_to_one")
    ratios = split["split"].value_counts(normalize=True)
    assert ratios["train"] == pytest.approx(0.70, abs=0.01)
    assert ratios["val"] == pytest.approx(0.15, abs=0.01)
    assert ratios["test"] == pytest.approx(0.15, abs=0.01)
    assert (split.groupby("group_id")["split"].nunique() == 1).all()


def test_refuses_to_write_real_splits_path(tmp_path, monkeypatch):
    fake_real = tmp_path / "splits.csv"  # gerçek dosya yerine geçici yol
    monkeypatch.setattr(config, "DEFAULT_SPLITS_PATH", fake_real)
    with pytest.raises(SystemExit, match="Ömer"):
        load_script("make_dev_split").main(["--out", str(fake_real)])
    assert not fake_real.exists()


def test_dev_split_switches_outputs_to_results_dev(dev_split):
    assert config.using_dev_split()
    assert config.output_dir("holdout") == config.RESULTS_DIR / "dev" / "holdout"
    X_tr, _, idx_tr = load_split("train")
    X_te, _, idx_te = load_split("test")
    assert not set(idx_tr["md5"]) & set(idx_te["md5"])


def test_real_split_path_keeps_outputs_in_results(monkeypatch):
    monkeypatch.setattr(config, "SPLITS_PATH", config.DEFAULT_SPLITS_PATH)
    assert not config.using_dev_split()
    assert config.output_dir("holdout") == config.RESULTS_DIR / "holdout"
