import numpy as np
import optuna
import pytest
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from zeytingoz.models import MODEL_NAMES, build_model
from zeytingoz.search_spaces import GRID, SPACE, Cat, Float, Int, budget, grid_points, sample_random, suggest_optuna


@pytest.mark.parametrize("model", ["hgb", "mlp"])
def test_hgb_mlp_keep_fixed_iterations_and_fold_local_preprocessing(model):
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=42))
    rng = np.random.default_rng(42)
    y = np.repeat([0, 1, 2], 100)
    X = rng.normal(size=(len(y), 12)) + y[:, None]
    points = [grid_points(model)[0], sample_random(model, rng), suggest_optuna(model, study.ask())]
    for params in points:
        pipeline = build_model(model, params)
        clf = pipeline.named_steps["clf"]
        assert clf.early_stopping is False and clf.max_iter == 500
        assert type(pipeline.named_steps["scaler"]) is StandardScaler
        if model == "hgb":
            assert type(pipeline.named_steps["pca"]) is PCA
            pipeline.set_params(pca__n_components=4)
        pipeline.fit(X, y)
        assert pipeline.predict(X[:2]).shape == (2,)
        np.testing.assert_allclose(pipeline.predict_proba(X[:2]).sum(axis=1), 1)


def _inside(dist, v) -> bool:
    if isinstance(dist, Cat):
        return v in dist.choices
    return dist.low <= v <= dist.high


def test_every_model_has_space_and_grid():
    assert set(SPACE) == set(GRID) == set(MODEL_NAMES)


@pytest.mark.parametrize("model", MODEL_NAMES)
def test_grid_points_are_inside_space(model):
    for point in grid_points(model):
        for name, value in point.items():
            assert name in SPACE[model], f"{model}.{name} SPACE'te yok"
            assert _inside(SPACE[model][name], value), f"{model}.{name}={value} aralık dışında"


@pytest.mark.parametrize("model", MODEL_NAMES)
def test_random_samples_are_inside_space_and_reproducible(model):
    a = [sample_random(model, np.random.default_rng(7)) for _ in range(3)]
    b = [sample_random(model, np.random.default_rng(7)) for _ in range(3)]
    assert a == b
    rng = np.random.default_rng(0)
    for _ in range(200):
        p = sample_random(model, rng)
        for name, value in p.items():
            assert _inside(SPACE[model][name], value)
            if isinstance(SPACE[model][name], Int):
                assert isinstance(value, int)


@pytest.mark.parametrize("model", MODEL_NAMES)
def test_optuna_suggestions_build_a_model(model):
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0))
    trial = study.ask()
    params = suggest_optuna(model, trial)
    assert set(params) == set(SPACE[model])
    build_model(model, params)  # hata vermemeli


@pytest.mark.parametrize("model", MODEL_NAMES)
def test_every_grid_point_builds(model):
    for point in grid_points(model):
        build_model(model, point)


def test_budgets():
    assert {m: budget(m) for m in MODEL_NAMES} == {
        "logreg": 12, "svm": 20, "rf": 12, "knn": 24, "hgb": 24, "mlp": 18,
    }


def test_float_log_spaces_have_positive_bounds():
    for model, space in SPACE.items():
        for name, dist in space.items():
            if isinstance(dist, (Float, Int)) and dist.log:
                assert dist.low > 0, f"{model}.{name}"
