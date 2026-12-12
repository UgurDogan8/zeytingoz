import csv
import json

import numpy as np
import optuna
import pandas as pd
import pytest
from filelock import FileLock
from optuna.trial import TrialState

from zeytingoz import config, models, search
from zeytingoz.search_spaces import GRID
from conftest import fake_search_scores
from zeytingoz.protocol import MANIFEST_NAME, SCIENTIFIC_HASH, make_manifest, read_manifest


class Interrupted(Exception):
    pass


@pytest.fixture
def dataset():
    y = np.repeat([0, 1, 2], 30)
    return np.arange(len(y) * 3).reshape(-1, 3), y, np.arange(len(y)) // 2


@pytest.fixture
def objective(monkeypatch):
    points = []

    def evaluate(model, params, *args, **kwargs):
        points.append(params)
        return fake_search_scores()

    monkeypatch.setattr(search, "evaluate", evaluate)
    return points


def run(method, directory, dataset, count=2):
    search.run(method, "logreg", 42, *dataset, out_dir=directory, max_trials=count)


def get_study(directory):
    return optuna.load_study(study_name="logreg_seed42", storage=search.storage_url(directory / "optuna.db"))


def rewrite_cell(path, column, value):
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    rows[0][column] = value
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=search.RESULT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


@pytest.mark.parametrize("change", ["index", "matrix", "groups", "model", "seeds", "cv", "grid"])
def test_rejects_changed_protocol_without_touching_results(change, tmp_path, monkeypatch, dataset, objective):
    run("grid", tmp_path, dataset, count=1)
    outputs = [tmp_path / name for name in (MANIFEST_NAME, "grid_results.csv")]
    before = [path.read_bytes() for path in outputs]
    if change in ("index", "matrix"):
        attribute = "embeddings_index_path" if change == "index" else "embeddings_path"
        copy = tmp_path / "copy"
        content = getattr(config, attribute)().read_bytes()
        copy.write_bytes(content.replace(b",healthy,0,", b",healthy,1,", 1) if change == "index" else content + b"\n")
        monkeypatch.setattr(config, attribute, lambda: copy)
    elif change == "groups":
        X, y, groups = dataset
        dataset = X, y, groups + 10
    elif change == "model":
        monkeypatch.setattr(models, "HGB_MAX_ITER", 499)
    elif change == "seeds":
        monkeypatch.setattr(config, "SEEDS", [42, 43])
    elif change == "cv":
        monkeypatch.setattr("zeytingoz.protocol.N_SPLITS", 4)
    else:
        monkeypatch.setitem(GRID["logreg"], "C", [1e-5, 100.0])
    with pytest.raises(ValueError, match="HPO protokolü uyuşmuyor"):
        run("grid", tmp_path, dataset)
    assert [path.read_bytes() for path in outputs] == before
    assert len(objective) == 1


def test_rejects_legacy_results_and_bad_csv_hash(tmp_path, dataset, objective):
    path = tmp_path / "grid_results.csv"
    legacy = b"method,model,seed,trial,params,f1_macro_mean\ngrid,logreg,42,0,{},0.5\n"
    path.write_bytes(legacy)
    with pytest.raises(ValueError, match="manifesti bulunamadı"):
        run("grid", tmp_path, dataset)
    assert path.read_bytes() == legacy and not objective
    path.unlink()
    run("grid", tmp_path, dataset, count=1)
    current = path.read_bytes()
    path.write_bytes(legacy)
    with pytest.raises(ValueError, match="CSV şeması"):
        run("grid", tmp_path, dataset)
    path.write_bytes(current)
    rewrite_cell(path, SCIENTIFIC_HASH, "different")
    with pytest.raises(ValueError, match="satırının scientific_protocol_hash"):
        run("grid", tmp_path, dataset)
    assert len(objective) == 1


@pytest.mark.parametrize("method", ["grid", "random"])
def test_deterministic_resume_equals_uninterrupted_and_does_not_duplicate(method, tmp_path, dataset, objective):
    uninterrupted = tmp_path / "whole"
    resumed = tmp_path / "resumed"
    run(method, uninterrupted, dataset, count=4)
    full = objective.copy()
    objective.clear()
    run(method, resumed, dataset, count=1)
    run(method, resumed, dataset, count=4)
    run(method, resumed, dataset, count=4)
    assert objective == full
    a = pd.read_csv(uninterrupted / f"{method}_results.csv").drop(columns="timestamp")
    b = pd.read_csv(resumed / f"{method}_results.csv").drop(columns="timestamp")
    pd.testing.assert_frame_equal(a, b)
    whole_manifest = read_manifest(uninterrupted / MANIFEST_NAME)
    resumed_manifest = read_manifest(resumed / MANIFEST_NAME)
    assert whole_manifest[SCIENTIFIC_HASH] == resumed_manifest[SCIENTIFIC_HASH]
    assert [r["target_trials"] for r in resumed_manifest["runs"]] == [1, 4, 4]
    rewrite_cell(resumed / f"{method}_results.csv", "params", a.loc[1, "params"])
    with pytest.raises(ValueError, match="parametreler beklenen sırayla"):
        run(method, resumed, dataset, count=4)


@pytest.mark.parametrize("column,value", [("f1_macro_mean", "NaN"), ("fold_f1_macro", "[0.5]"),
                                            ("accuracy_mean", ""), ("roc_auc_ovr_mean", "1.1"),
                                            ("fit_seconds", "Inf"), ("f1_macro_std", "bozuk")])
def test_bad_scores_are_evaluated_again_without_duplicate(column, value, tmp_path, dataset, objective):
    run("grid", tmp_path, dataset)
    rewrite_cell(tmp_path / "grid_results.csv", column, value)
    run("grid", tmp_path, dataset)
    assert objective == [objective[0], objective[1], objective[0]]
    assert len(pd.read_csv(tmp_path / "grid_results.csv")) == 2


def test_existing_duplicate_and_second_writer_fail_closed(tmp_path, dataset, objective):
    with FileLock(tmp_path / ".hpo.lock"):
        with pytest.raises(ValueError, match="başka bir HPO yazarı"):
            run("grid", tmp_path, dataset)
    run("grid", tmp_path, dataset, count=1)
    path = tmp_path / "grid_results.csv"
    original = path.read_bytes()
    path.write_bytes(original + original.splitlines(keepends=True)[1])
    with pytest.raises(ValueError, match="Yinelenen trial"):
        run("grid", tmp_path, dataset)
    assert len(objective) == 1


@pytest.mark.parametrize("identity", [None, "different"])
def test_bayes_study_hash_is_checked(tmp_path, dataset, objective, identity):
    run("bayes", tmp_path, dataset, count=1)
    study = get_study(tmp_path)
    study.set_user_attr(SCIENTIFIC_HASH, identity)
    with pytest.raises(ValueError, match="Optuna .* scientific_protocol_hash"):
        run("bayes", tmp_path, dataset)
    assert len(study.trials) == len(objective) == 1


def test_bayes_complete_db_trial_restores_missing_csv_without_refit(tmp_path, dataset, objective, monkeypatch):
    write = search._write_results
    with monkeypatch.context() as patch:
        def interrupt(*args):
            raise Interrupted

        patch.setattr(search, "_write_results", interrupt)
        with pytest.raises(Interrupted):
            run("bayes", tmp_path, dataset, count=1)
    assert search._write_results is write
    study = get_study(tmp_path)
    identity = read_manifest(tmp_path / MANIFEST_NAME)[SCIENTIFIC_HASH]
    assert study.user_attrs[SCIENTIFIC_HASH] == identity
    assert study.trials[0].state == TrialState.COMPLETE
    assert study.trials[0].user_attrs["resumed"] is False
    assert not (tmp_path / "bayes_results.csv").exists()
    run("bayes", tmp_path, dataset, count=1)
    rewrite_cell(tmp_path / "bayes_results.csv", "wall_seconds", "NaN")
    run("bayes", tmp_path, dataset, count=1)
    df = pd.read_csv(tmp_path / "bayes_results.csv")
    assert len(objective) == len(df) == 1 and df.loc[0, SCIENTIFIC_HASH] == identity
    assert not df.loc[0, "resumed"]
    rewrite_cell(tmp_path / "bayes_results.csv", "wall_seconds", "12.0")
    with pytest.raises(ValueError, match="CSV ve Optuna trial .* uyuşmuyor"):
        run("bayes", tmp_path, dataset, count=1)


def test_bayes_running_trial_with_durable_score_is_finalized(tmp_path, dataset, objective, monkeypatch):
    with monkeypatch.context() as patch:
        def interrupt(*args):
            raise Interrupted

        patch.setattr(optuna.Study, "tell", interrupt)
        with pytest.raises(Interrupted):
            run("bayes", tmp_path, dataset, count=1)
    assert get_study(tmp_path).trials[0].state == TrialState.RUNNING
    run("bayes", tmp_path, dataset, count=1)
    assert get_study(tmp_path).trials[0].state == TrialState.COMPLETE
    assert len(objective) == 1


def test_bayes_running_trial_without_score_is_preserved_as_failed(tmp_path, dataset, objective, monkeypatch):
    with monkeypatch.context() as patch:
        def interrupt(*args, **kwargs):
            raise Interrupted

        patch.setattr(search, "evaluate", interrupt)
        with pytest.raises(Interrupted):
            run("bayes", tmp_path, dataset, count=1)
    run("bayes", tmp_path, dataset, count=1)
    trials = get_study(tmp_path).trials
    assert [t.state for t in trials] == [TrialState.FAIL, TrialState.COMPLETE]
    assert pd.read_csv(tmp_path / "bayes_results.csv")["trial"].tolist() == [1]
    assert len(objective) == 1


def test_bayes_startup_does_not_restart_first_proposal_on_resume(tmp_path, dataset, objective):
    run("bayes", tmp_path, dataset, count=1)
    run("bayes", tmp_path, dataset, count=2)
    trials = get_study(tmp_path).trials
    assert len(trials) == 2 and trials[0].params != trials[1].params
    run("bayes", tmp_path, dataset, count=3)
    trials = get_study(tmp_path).trials
    assert [trial.user_attrs["resumed"] for trial in trials] == [False, True, True]
    assert len({trial.user_attrs["sampler_seed"] for trial in trials}) == 3
    assert pd.read_csv(tmp_path / "bayes_results.csv")["resumed"].tolist() == [False, True, True]


def test_bayes_recovers_resumed_row_with_original_environment(tmp_path, dataset, objective, monkeypatch):
    run("bayes", tmp_path, dataset, count=1)
    with monkeypatch.context() as patch:
        patch.setattr("zeytingoz.environment.platform.python_version", lambda: "3.99.0")

        def interrupt(*args):
            raise Interrupted

        patch.setattr(search, "_write_results", interrupt)
        with pytest.raises(Interrupted):
            run("bayes", tmp_path, dataset, count=2)

    run("bayes", tmp_path, dataset, count=2)
    df = pd.read_csv(tmp_path / "bayes_results.csv")
    assert len(objective) == len(df) == 2
    assert df["resumed"].tolist() == [False, True]
    assert df["environment_hash"].nunique() == 2
    assert df.loc[1, "environment_hash"] == get_study(tmp_path).trials[1].user_attrs["result_row"]["environment_hash"]
