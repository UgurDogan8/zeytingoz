"""post_search.py: arama sonuçlarının kontrolü, adım sırası, kuru çalıştırma ve test bölmesi koruması.

Arama sonuçları gerçek arama yapılmadan, doğru biçimde elle kurulur (hızlı olsun diye):
logreg, --max-trials 2 -> grid 1 seed, random ve bayes 5 seed x 2 deneme.
"""
import numpy as np
import optuna
import pandas as pd
import pytest
from optuna.distributions import CategoricalDistribution, FloatDistribution

from conftest import load_script
from zeytingoz import config, data
from zeytingoz.search import METHODS

SMOKE = ["--models", "logreg", "--max-trials", "2"]
MODEL = ["--model", "logreg", "--params", '{"C": 0.01}']


@pytest.fixture
def post():
    return load_script("post_search")


def _write_fake_results(base, models=("logreg",), n=2):
    base.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    storage = f"sqlite:///{(base / 'optuna.db').as_posix()}"
    dists = {"C": FloatDistribution(1e-4, 10.0, log=True), "class_weight": CategoricalDistribution([None, "balanced"])}
    for method in METHODS:
        seeds = [config.SEED] if method == "grid" else config.SEEDS
        rows = [{"method": method, "model": m, "seed": s, "trial": t, "params": "{}",
                 "f1_macro_mean": rng.uniform(0.8, 0.95)}
                for m in models for s in seeds for t in range(n)]
        pd.DataFrame(rows).to_csv(base / f"{method}_results.csv", index=False)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    for m in models:
        for s in config.SEEDS:
            study = optuna.create_study(study_name=f"{m}_seed{s}", storage=storage, direction="maximize")
            for _ in range(n):
                study.add_trial(optuna.trial.create_trial(
                    params={"C": float(10 ** rng.uniform(-4, 1)), "class_weight": [None, "balanced"][rng.integers(2)]},
                    distributions=dists, value=float(rng.uniform(0.8, 0.95))))


@pytest.fixture
def smoke_results(dev_split):
    base = config.RESULTS_DIR / "smoke"  # geçici bölmede post_search'ün baktığı yer
    _write_fake_results(base)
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
    rnd = pd.read_csv(smoke_results / "random_results.csv")
    rnd = rnd[~((rnd["seed"] == 44) & (rnd["trial"] == 1))]
    rnd.to_csv(smoke_results / "random_results.csv", index=False)
    optuna.delete_study(study_name="logreg_seed46", storage=f"sqlite:///{(smoke_results / 'optuna.db').as_posix()}")
    (smoke_results / "grid_results.csv").unlink()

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
