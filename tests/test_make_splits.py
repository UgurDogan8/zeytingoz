"""A9 üretimi ve var olan/resmi dosyaların korunması; model eğitmez."""
import hashlib

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import StratifiedGroupKFold

from conftest import load_script
from zeytingoz import config


@pytest.fixture
def script():
    return load_script("make_splits")


@pytest.fixture
def inputs():
    y = np.repeat(np.arange(3), 80)
    index = pd.DataFrame({
        "md5": [hashlib.md5(str(i).encode()).hexdigest() for i in range(len(y))],
        "label": [config.CLASSES[i] for i in y],
        "label_id": y,
        "group_id": np.arange(len(y)) // 2,
    })
    return np.ones((len(y), 4), dtype=np.float32), y, index


def test_a9_matches_guide_and_preserves_every_image_and_group(script, inputs):
    X, y, index = inputs
    actual = script.make_split(*inputs)
    folds = np.full(len(y), -1)
    for k, (_, te) in enumerate(StratifiedGroupKFold(
        n_splits=20, shuffle=True, random_state=42
    ).split(X, y, groups=index["group_id"])):
        folds[te] = k
    assert list(actual.columns) == ["md5", "split"]
    assert actual["md5"].tolist() == index["md5"].tolist()
    assert actual["md5"].is_unique
    assert actual["split"].tolist() == np.where(folds < 3, "test", np.where(folds < 6, "val", "train")).tolist()
    assert (index.assign(split=actual["split"]).groupby("group_id")["split"].nunique() == 1).all()
    for name, target in [("train", .70), ("val", .15), ("test", .15)]:
        assert actual["split"].eq(name).mean() == pytest.approx(target, abs=.03)


@pytest.mark.parametrize("column", ["group_id", "md5", "label", "label_id"])
def test_rejects_missing_columns(script, inputs, column):
    X, y, index = inputs
    with pytest.raises(ValueError, match="Eksik sütun"):
        script.make_split(X, y, index.drop(columns=column))


@pytest.mark.parametrize("column,value", [
    ("group_id", None), ("group_id", " "), ("md5", None), ("md5", " "),
    ("md5", "not-a-hash"), ("label", "unknown"), ("label_id", 99),
])
def test_rejects_invalid_metadata(script, inputs, column, value):
    X, y, index = inputs
    index[column] = index[column].astype(object)
    index.loc[0, column] = value
    with pytest.raises(ValueError):
        script.make_split(X, y, index)


def test_rejects_duplicate_md5_even_with_different_case(script, inputs):
    X, y, index = inputs
    index.loc[1, "md5"] = index.loc[0, "md5"].upper()
    with pytest.raises(ValueError, match="Yinelenen MD5"):
        script.make_split(X, y, index)


@pytest.mark.parametrize("bad", ["X_length", "y_length", "y_mismatch", "nan", "inf", "few_groups"])
def test_rejects_invalid_arrays_or_too_few_groups(script, inputs, bad):
    X, y, index = inputs
    if bad == "X_length":
        X = X[:-1]
    elif bad == "y_length":
        y = y[:-1]
    elif bad == "y_mismatch":
        y = y.copy()
        y[0] = 2
    elif bad in ("nan", "inf"):
        X[0, 0] = np.nan if bad == "nan" else np.inf
    else:
        index["group_id"] = 0
    with pytest.raises(ValueError):
        script.make_split(X, y, index)


def test_two_cli_outputs_are_byte_identical(script, inputs, monkeypatch, tmp_path):
    monkeypatch.setattr(script, "load_embeddings", lambda: inputs)
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    script.main(["--out", str(a)])
    script.main(["--out", str(b)])
    assert a.read_bytes() == b.read_bytes()
    assert list(pd.read_csv(a).columns) == ["md5", "split"]


def test_environment_override_does_not_redirect_official_output(script, inputs, monkeypatch, tmp_path):
    official, dev = tmp_path / "splits.csv", tmp_path / "dev.csv"
    monkeypatch.setattr(script, "load_embeddings", lambda: inputs)
    monkeypatch.setattr(config, "DEFAULT_SPLITS_PATH", official)
    monkeypatch.setattr(config, "SPLITS_PATH", dev)
    monkeypatch.setenv(config.SPLITS_ENV_VAR, str(dev))
    assert script.main([]) == official
    assert official.exists() and not dev.exists()


def test_existing_file_is_never_overwritten(script, monkeypatch, tmp_path):
    official = tmp_path / "splits.csv"
    original = b"existing official split\n"
    official.write_bytes(original)
    monkeypatch.setattr(config, "DEFAULT_SPLITS_PATH", official)
    with pytest.raises(SystemExit):
        script.main([])
    assert official.read_bytes() == original


def test_concurrent_writer_is_preserved(script, inputs, monkeypatch, tmp_path):
    out = tmp_path / "race.csv"
    def load():
        out.write_text("other writer\n")
        return inputs
    monkeypatch.setattr(script, "load_embeddings", load)
    with pytest.raises(SystemExit):
        script.main(["--out", str(out)])
    assert out.read_text() == "other writer\n"
