"""post_search.py: arama sonuçlarının kontrolü, adım sırası, kuru çalıştırma ve test bölmesi koruması.

Arama sonuçları gerçek arama yapılmadan, doğru biçimde elle kurulur (hızlı olsun diye):
logreg, --max-trials 2 -> grid 1 seed, random ve bayes 5 seed x 2 deneme.
"""
import shutil

import numpy as np
import optuna
import pandas as pd
import pytest

from conftest import fake_search_scores, load_script
from zeytingoz import config, data, search
from zeytingoz.protocol import method_seeds

SMOKE = ["--models", "logreg", "--max-trials", "2"]
MODEL = ["--model", "logreg", "--params", '{"C": 0.01}']


@pytest.fixture
def post():
    return load_script("post_search")


@pytest.fixture(scope="session")
def fake_search_results(tmp_path_factory, evaluation_split_file):
    base = tmp_path_factory.mktemp("post_search")

    def fake_evaluate(model, params, *args, **kwargs):
        value = 0.85 + np.log10(params["C"]) / 100
        return fake_search_scores(float(value))

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(config, "SPLITS_PATH", evaluation_split_file)
        patch.setattr(search, "evaluate", fake_evaluate)
        X, y, index = data.load_split("train")
        for method in search.METHODS:
            for seed in method_seeds(method):
                search.run(method, "logreg", seed, X, y, index["group_id"].to_numpy(), out_dir=base / method, max_trials=2)
    return base


@pytest.fixture
def smoke_results(dev_split, fake_search_results):
    base = config.RESULTS_DIR / "smoke"
    shutil.copytree(fake_search_results, base)
    return base


def test_forbid_splits_blocks_only_inside_block(dev_split):
    with data.forbid_splits("test"):
        with pytest.raises(PermissionError, match="test"):
            data.load_split("test")
        assert len(data.load_split("val")[1]) > 0
    assert len(data.load_split("test")[1]) > 0  # blok dışında yine yüklenebilir


def test_expected_trials_match_budget_and_seeds(post):
    exp = post.expected_trials(["logreg", "svm"])
    assert exp[("grid", "svm", config.SEED)] == 20
    assert {s for (m, mo, s) in exp if m == "grid"} == {config.SEED}
    assert {s for (m, mo, s) in exp if m == "bayes"} == set(config.SEEDS)
    assert sum(n for (m, mo, s), n in exp.items() if m == "random") == (12 + 20) * 5
    assert set(post.expected_trials(["svm"], max_trials=3).values()) == {3}


def test_check_passes_on_complete_results(post, smoke_results):
    missing, warnings = post.check_results(smoke_results, ["logreg"], max_trials=2)
    assert missing == [] and warnings == []


def test_check_names_missing_method_model_seed_and_runs_nothing(post, smoke_results):
    rnd = pd.read_csv(smoke_results / "random" / "random_results.csv")
    rnd = rnd[~((rnd["seed"] == 44) & (rnd["trial"] == 1))]
    rnd.to_csv(smoke_results / "random" / "random_results.csv", index=False)
    optuna.delete_study(study_name="logreg_seed46", storage=f"sqlite:///{(smoke_results / 'bayes' / 'optuna.db').as_posix()}")
    (smoke_results / "grid" / "grid_results.csv").unlink()

    missing, _ = post.check_results(smoke_results, ["logreg"], max_trials=2)
    text = "\n".join(missing)
    assert "grid: " in text and "grid_results.csv yok" in text
    assert "random/logreg/seed=44: 1/2 deneme; eksik trial: 1" in text
    assert "bayes/logreg/seed=46: optuna.db'de 'logreg_seed46' çalışması yok" in text
    assert "seed=42" not in text  # tamamlanmış olanlar listelenmez

    with pytest.raises(SystemExit, match="random/logreg/seed=44"):
        post.main([*MODEL, *SMOKE])
    assert not (config.RESULTS_DIR / "dev").exists()  # hiçbir adım çalışmadı


def test_check_full_budget_reports_counts(post, smoke_results):
    missing, _ = post.check_results(smoke_results, ["logreg"])  # --max-trials yok: bütçe 12
    assert "grid/logreg/seed=42: 2/12 deneme; eksik trial: 2, 3, 4, 5, 6, 7, 8, 9, 10, 11" in missing
    assert "bayes/logreg/seed=43: optuna.db'de 2/12 tamamlanmış deneme" in missing


def test_dry_run_shows_order_and_touches_nothing(post, dev_split, capsys):
    assert post.main([*MODEL, *SMOKE, "--dry-run"]) == []
    out = capsys.readouterr().out
    positions = [out.index(f"scripts/{name}.py") for name in post.STEP_NAMES]
    assert positions == sorted(positions)
    assert out.index("0. Kontrol") < positions[0]
    assert "--model logreg --params '{\"C\": 0.01}'" in out
    assert "random: 1 model x 5 seed" in out and "= 10 deneme" in out
    assert not config.RESULTS_DIR.exists()  # sonuç bile okunmaz, hiçbir şey yazılmaz


def test_max_trials_refused_on_real_split(post, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "SPLITS_PATH", config.DEFAULT_SPLITS_PATH)
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path / "results")
    with pytest.raises(SystemExit, match="yalnızca geçici bölmede"):
        post.main([*MODEL, *SMOKE, "--dry-run"])


def test_full_pipeline_never_loads_test_split(post, smoke_results, monkeypatch):
    requested = []
    real_load_split = data.load_split

    def spy(split, *a, **k):
        requested.append(split)
        return real_load_split(split, *a, **k)

    # Adım script'leri her çalıştırmada yeniden yüklenir ve load_split'i bu casustan alır.
    monkeypatch.setattr(data, "load_split", spy)
    results = post.main([*MODEL, *SMOKE, "--sizes", "3", "--n-values", "3"])

    assert [r.name for r in results] == post.STEP_NAMES and all(r.ok for r in results)
    assert "test" not in requested and set(requested) == {"train", "val"}
    outputs = {r.name: {p.name for p in r.outputs} for r in results}
    assert "optimization_history_logreg.png" in outputs["analyze_optuna"]
    assert "learning_curve_logreg.png" in outputs["learning_curves"]
    assert "abstain_threshold.json" in outputs["calibrate_threshold"]
    assert all(r.seconds > 0 for r in results)


def test_step_loading_test_split_stops_pipeline(post, smoke_results, monkeypatch, capsys):
    class Leaky:  # test bölmesini isteyen bir adım
        @staticmethod
        def main(argv):
            data.load_split("test")

    real_load_step = post.load_step
    monkeypatch.setattr(post, "load_step", lambda name: Leaky if name == "learning_curves" else real_load_step(name))
    with pytest.raises(SystemExit, match="'learning_curves' adımı başarısız"):
        post.main([*MODEL, *SMOKE])
    out = capsys.readouterr().out
    assert "PermissionError" in out and "calibrate_threshold" not in out  # sonraki adım çalışmadı


def test_steps_analyze_only_needs_no_model_and_forbids_val(post, smoke_results, monkeypatch):
    requested = []
    real_load_split = data.load_split
    spy = lambda s, *a, **k: requested.append(s) or real_load_split(s, *a, **k)  # noqa: E731
    monkeypatch.setattr(data, "load_split", spy)
    monkeypatch.setattr(post, "load_split", spy)  # kontrol adımı (bilimsel hash için train)
    results = post.main(["--steps", "analyze_optuna", *SMOKE])
    assert [r.name for r in results] == ["analyze_optuna"] and results[0].ok
    assert set(requested) == {"train"}  # kontrol train'i okur; val ve test hiç istenmez
    assert post.forbidden_splits(["analyze_optuna", "learning_curves"]) == ("val", "test")
    assert post.forbidden_splits(post.STEP_NAMES) == ("test",)


def test_model_steps_require_model_and_params(post, dev_split, capsys):
    with pytest.raises(SystemExit):
        post.main(["--steps", "learning_curves", *SMOKE, "--dry-run"])
    assert "--model ve --params gerekli" in capsys.readouterr().err
    assert post.main(["--steps", "analyze_optuna", *SMOKE, "--dry-run"]) == []


def test_compare_best_of_picks_highest_train_cv_and_never_loads_test(smoke_results, monkeypatch):
    cmp = load_script("compare_on_val")
    requested = []
    real_load_split = cmp.load_split
    monkeypatch.setattr(cmp, "load_split", lambda s, *a, **k: requested.append(s) or real_load_split(s, *a, **k))
    table = cmp.main(["--best-of", "logreg", "--max-trials", "2", "--no-finetune", "--timing-images", "0"])

    rows = pd.concat(pd.read_csv(smoke_results / m / f"{m}_results.csv").assign(method=m) for m in search.METHODS)
    best = rows["f1_macro_mean"].max()
    row = table.iloc[0]
    method, _, seed, _, trial = row["source"].split()
    chosen = rows[(rows["method"] == method) & (rows["seed"] == int(seed)) & (rows["trial"] == int(trial))]
    assert len(chosen) == 1 and chosen["f1_macro_mean"].iloc[0] == pytest.approx(best)
    assert row["cv_f1_macro_mean"] == pytest.approx(best) and row["n_seeds"] == 1
    assert "test" not in requested and set(requested) == {"train", "val"}
    assert (config.output_dir("model_selection") / "val_comparison.csv").exists()


def test_compare_best_of_refuses_incomplete_search(smoke_results):
    cmp = load_script("compare_on_val")
    (smoke_results / "grid" / "grid_results.csv").unlink()
    with pytest.raises(SystemExit, match="eksik veya tutarsız"):
        cmp.main(["--best-of", "logreg", "--max-trials", "2", "--no-finetune", "--timing-images", "0"])


def test_compare_max_trials_refused_on_real_split(tmp_path, monkeypatch):
    cmp = load_script("compare_on_val")
    monkeypatch.setattr(config, "SPLITS_PATH", config.DEFAULT_SPLITS_PATH)
    with pytest.raises(SystemExit, match="yalnızca geçici bölmede"):
        cmp.main(["--best-of", "logreg", "--max-trials", "2"])


@pytest.fixture
def smoke_comparison(smoke_results):
    load_script("compare_on_val").main(["--best-of", "logreg", "--max-trials", "2", "--no-finetune",
                                        "--timing-images", "0"])
    return config.output_dir("model_selection") / "val_comparison.csv"


def test_analyze_candidates_outputs_and_split_guards(smoke_comparison, monkeypatch):
    calls = []
    real_load_split = data.load_split

    def spy(split, *a, **k):
        calls.append((split, frozenset(data._FORBIDDEN_SPLITS)))
        return real_load_split(split, *a, **k)

    monkeypatch.setattr(data, "load_split", spy)
    script = load_script("analyze_candidates")  # load_split'i casustan alır
    out = script.main(["--models", "logreg", "--max-trials", "2", "--n-jobs", "1"])

    assert {s for s, _ in calls} == {"train", "val"}  # test hiç istenmez
    assert all("test" in banned for _, banned in calls)
    assert {"val", "test"} <= calls[-1][1]  # öğrenme eğrisi: yalnızca train, val de yasak
    cal = pd.read_csv(out["calibration_csv"])
    assert list(cal["model"]) == ["logreg"] and cal[["ece", "brier", "log_loss"]].notna().all().all()
    assert 0 <= cal["ece"].iloc[0] <= 1
    cov = pd.read_csv(out["coverage_csv"])
    assert cov["coverage"].is_monotonic_decreasing and cov["coverage"].iloc[0] == 1.0
    lc = pd.read_csv(out["learning_csv"])
    assert list(lc["train_fraction"]) == [0.1, 0.25, 0.5, 0.75, 1.0] and lc["n_train"].is_monotonic_increasing
    assert (lc["n_folds"] == 5).all()
    for key in ("calibration_png", "coverage_png", "learning_png"):
        assert out[key].exists()


def test_analyze_candidates_refuses_config_not_in_val_comparison(smoke_comparison):
    table = pd.read_csv(smoke_comparison)
    table.loc[0, "params"] = '{"C": 123.0}'
    table.to_csv(smoke_comparison, index=False)
    with pytest.raises(SystemExit, match="aynı değil"):
        load_script("analyze_candidates").main(["--models", "logreg", "--max-trials", "2", "--parts", "calibration"])
