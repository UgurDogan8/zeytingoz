import numpy as np
import pandas as pd
import pytest

from conftest import load_script
from zeytingoz import config
from zeytingoz.models import MODEL_NAMES, build_model


@pytest.fixture
def curves():
    return load_script("learning_curves")


def test_uses_only_train_split_and_writes_figures(curves, dev_split, monkeypatch):
    requested = []
    real_load_split = curves.load_split

    def spy(split, *a, **k):
        requested.append(split)
        return real_load_split(split, *a, **k)

    monkeypatch.setattr(curves, "load_split", spy)
    out = curves.main(["--model", "logreg", "--params", '{"C": 0.01}', "--sizes", "3", "--n-values", "3"])
    assert requested == ["train"]  # val ve test hiç yüklenmez
    for path in out.values():
        assert path.exists() and path.parent == config.output_dir("figures")

    lc = pd.read_csv(path.parent / "learning_curve_logreg.csv")
    n_train = len(real_load_split("train")[1])
    assert len(lc) == 3 and lc["n_train"].max() <= int(n_train * 0.8) + 1  # 5 katın eğitim kısmı
    vc = pd.read_csv(path.parent / "validation_curve_logreg_C.csv")
    assert len(vc) == 3 and vc["val_f1_mean"].between(0, 1).all()


@pytest.mark.parametrize("model", MODEL_NAMES)
def test_validation_param_exists_in_every_pipeline(curves, model):
    param, step = curves.VALIDATION_PARAM[model]
    assert step in build_model(model, {}).get_params()
    values, _ = curves.param_range(model, param, 5)
    assert len(values) >= 3 and np.all(np.diff(values) > 0)


def test_svm_curves_pass_groups_to_every_fit_subset(curves, tmp_path, monkeypatch):
    rng = np.random.default_rng(42)
    y = np.repeat([0, 1, 2], 100)
    X = rng.normal(size=(len(y), 12)) + y[:, None]
    index = pd.DataFrame({"group_id": np.arange(len(y)) // 2})
    monkeypatch.setattr(curves, "load_split", lambda split: (X, y, index))
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path)
    out = curves.main(["--model", "svm", "--param", "gamma", "--sizes", "2", "--n-values", "2"])
    assert all(path.is_file() for path in out.values())
