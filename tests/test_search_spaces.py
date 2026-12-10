import numpy as np
import optuna
import pytest
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from zeytingoz.models import MODEL_NAMES, build_model
from zeytingoz.search_spaces import (
    GRID, SPACE, Cat, Float, Int, budget, grid_points, params_in_space, sample_random, suggest_optuna,
)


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
    points = grid_points(model)
    assert points == grid_points(model)
    assert len({tuple(point.items()) for point in points}) == len(points)
    for name, dist in SPACE[model].items():
        levels = {point[name] for point in points}
        assert levels == set(GRID[model][name])
        if isinstance(dist, Cat):
            assert levels == set(dist.choices)
        else:
            assert (min(levels), max(levels)) == (dist.low, dist.high)
    for point in points:
        assert params_in_space(model, point)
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
    assert params_in_space(model, params)
    build_model(model, params)  # hata vermemeli


@pytest.mark.parametrize("model", MODEL_NAMES)
def test_every_grid_point_builds(model):
    for point in grid_points(model):
        build_model(model, point)


def test_budgets():
    assert {m: budget(m) for m in MODEL_NAMES} == {
        "logreg": 12, "svm": 20, "rf": 12, "knn": 24, "hgb": 24, "mlp": 18,
    }
    total = sum(budget(m) for m in MODEL_NAMES)
    assert (total, 5 * total, 5 * total, 5 * 11 * total) == (110, 550, 550, 6050)


def test_random_log_integer_prior_matches_optuna_startup_transform():
    # Aynı log-uzayı kuantili ve Optuna'nın gerçek örnekleme dönüşümü.
    class QuantileRng:
        def __init__(self, q):
            self.q = q

        def uniform(self, low, high):
            return low + (high - low) * self.q

        def integers(self, *args):
            return 0

    from optuna._transform import _SearchSpaceTransform
    for model, name in [("knn", "n_neighbors"), ("hgb", "max_leaf_nodes"), ("hgb", "min_samples_leaf")]:
        spec = SPACE[model][name]
        transform = _SearchSpaceTransform({name: optuna.distributions.IntDistribution(spec.low, spec.high, log=True)})
        low, high = transform.bounds[0]
        for q in (0.0, 0.13, 0.25, 0.5, 0.9, 0.99999):
            value = transform.untransform(np.array([low + (high - low) * q]))[name]
            assert sample_random(model, QuantileRng(q))[name] == value


def test_float_log_spaces_have_positive_bounds():
    for model, space in SPACE.items():
        for name, dist in space.items():
            if isinstance(dist, (Float, Int)) and dist.log:
                assert dist.low > 0, f"{model}.{name}"
