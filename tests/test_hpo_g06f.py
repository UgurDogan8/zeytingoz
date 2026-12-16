"""Bilimsel kimlik, ortam provenance ve yöntemlerin birlikte okunması."""
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event

import numpy as np
import pandas as pd
import pytest
from filelock import FileLock

from conftest import fake_search_scores
from zeytingoz import config, environment, search
from zeytingoz.analysis import load_search_results, summary_table
from zeytingoz.protocol import MANIFEST_NAME, METHODS, SCIENTIFIC_HASH, data_provenance, make_manifest, read_manifest


@pytest.fixture
def fit_data(monkeypatch, tmp_path):
    y = np.repeat([0, 1, 2], 30)
    monkeypatch.setattr(search, "evaluate", lambda *args, **kwargs: fake_search_scores())
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path)
    return np.arange(len(y) * 3, dtype=np.float32).reshape(-1, 3), y, np.arange(len(y)) // 2


def test_scientific_identity_ignores_python_packages_and_checkout(monkeypatch, tmp_path, fit_data):
    identity = make_manifest(*fit_data)[SCIENTIFIC_HASH]
    original = environment.collect_environment(1)
    monkeypatch.setattr(environment.platform, "python_version", lambda: "3.99.0")
    monkeypatch.setattr(environment, "version", lambda package: "999.0")
    monkeypatch.chdir(tmp_path)

    relocated = tmp_path / "split.csv"
    relocated.write_bytes(config.SPLITS_PATH.read_bytes())
    monkeypatch.setattr(config, "SPLITS_PATH", relocated)
    changed = environment.collect_environment(3)
    assert changed["python"] != original["python"]
    assert changed["packages"] != original["packages"]
    assert changed["threads"]["n_jobs"] != original["threads"]["n_jobs"]
    assert make_manifest(*fit_data)[SCIENTIFIC_HASH] == identity


def test_line_endings_and_integer_width_are_canonical(monkeypatch, tmp_path, fit_data):
    original = make_manifest(*fit_data)
    original_provenance = data_provenance()
    index = tmp_path / "index.csv"
    split = tmp_path / "split.csv"
    for destination, source in ((index, config.embeddings_index_path()), (split, config.SPLITS_PATH)):
        destination.write_bytes(source.read_text(encoding="utf-8").replace("\n", "\r\n").encode())
    monkeypatch.setattr(config, "SPLITS_PATH", split)
    monkeypatch.setattr(config, "embeddings_index_path", lambda: index)

    X, y, groups = fit_data
    assert make_manifest(X.astype(">f4"), y.astype(np.int32), groups.astype(np.int32)) == original
    assert data_provenance()["active_split_raw_sha256"] != original_provenance["active_split_raw_sha256"]
    assert data_provenance()["approved_a9_split_raw_sha256"] == original_provenance["active_split_raw_sha256"]
    split.write_bytes(split.read_bytes().replace(b",train", b",val", 1))
    assert make_manifest(*fit_data)[SCIENTIFIC_HASH] != original[SCIENTIFIC_HASH]


def test_three_default_directories_have_same_identity_and_separate_outputs(fit_data):
    manifests = {}
    for method in METHODS:
        search.run(method, "logreg", 42, *fit_data, max_trials=1)
        directory = config.RESULTS_DIR / "hpo" / method
        assert search.results_path(method) == directory / f"{method}_results.csv"
        manifest = read_manifest(directory / MANIFEST_NAME)
        assert manifest["method"] == method
        assert (directory / "environment.json").is_file()
        # Kilit çalıştırma bitince bırakılmış olmalı. Dosyanın kalıp kalmaması platforma bağlı: filelock
        # Windows'ta bırakılan kilit dosyasını siler, Unix'te bırakır. Bu yüzden dosyanın varlığına değil,
        # kilidin hemen yeniden alınabildiğine bakılır.
        with FileLock(directory / ".hpo.lock", timeout=0):
            pass
        assert (directory / "optuna.db").is_file() == (method == "bayes")
        manifests[method] = manifest[SCIENTIFIC_HASH]
    merged = load_search_results(search.results_root())
    assert len(set(manifests.values())) == 1
    assert set(merged["method"]) == set(METHODS)
    assert len(merged) == 3
    assert not merged["resumed"].any()
    assert summary_table(merged)["n_resumed"].sum() == 0


def test_grid_and_random_write_concurrently_but_second_grid_is_blocked(monkeypatch, fit_data):
    entered, release = Event(), Event()
    rendezvous = Barrier(2)

    def evaluate(*args, **kwargs):
        rendezvous.wait(timeout=10)
        entered.set()
        assert release.wait(10)
        return fake_search_scores()

    monkeypatch.setattr(search, "evaluate", evaluate)
    with ThreadPoolExecutor(max_workers=2) as pool:
        workers = [pool.submit(search.run, method, "logreg", 42, *fit_data, max_trials=1)
                   for method in ("grid", "random")]
        try:
            assert entered.wait(10)
            with pytest.raises(ValueError, match="başka bir HPO yazarı"):
                search.run("grid", "logreg", 42, *fit_data, max_trials=1)
        finally:
            release.set()
        for worker in workers:
            worker.result()
    for method in ("grid", "random"):
        row, = pd.read_csv(search.results_path(method))["method"]
        assert row == method
    with pytest.raises(ValueError, match="dizin 'grid' yöntemine ait"):
        search.run("random", "logreg", 42, *fit_data, max_trials=1,
                   out_dir=search.results_path("grid").parent)


def test_environment_change_warns_and_preserves_prior_rows(monkeypatch, caplog, fit_data):
    search.run("grid", "logreg", 42, *fit_data, max_trials=1)
    old = pd.read_csv(search.results_path("grid")).iloc[0]["environment_hash"]
    monkeypatch.setattr(environment.platform, "python_version", lambda: "3.99.0")
    search.run("grid", "logreg", 42, *fit_data, max_trials=2)
    assert "HPO devam ortamı değişti" in caplog.text and "python.version" in caplog.text
    search.run("random", "logreg", 42, *fit_data, max_trials=1)
    df = load_search_results(search.results_root())
    assert len(df) == 3 and df[SCIENTIFIC_HASH].nunique() == 1
    assert df.iloc[0]["environment_hash"] == old and df["environment_hash"].nunique() == 2
    assert any("HPO ortamları farklı" in warning and "python.version" in warning for warning in df.attrs["warnings"])


def test_analysis_rejects_incompatible_methods_even_with_valid_manifests(fit_data):
    search.run("grid", "logreg", 42, *fit_data, max_trials=1)
    X, y, groups = fit_data
    search.run("random", "logreg", 42, X, y, groups + 1, max_trials=1)
    with pytest.raises(ValueError, match="farklı scientific_protocol_hash"):
        load_search_results(search.results_root())


def test_analysis_reports_missing_or_broken_rows_and_rejects_duplicates(fit_data):
    search.run("grid", "logreg", 42, *fit_data, max_trials=2)
    path = search.results_path("grid")
    rows = pd.read_csv(path)
    rows.loc[0, "f1_macro_mean"] = float("nan")
    rows.to_csv(path, index=False)
    df = load_search_results(search.results_root())
    assert df["trial"].tolist() == [1]
    assert any("bozuk veya eksik skor" in warning for warning in df.attrs["warnings"])
    assert any(warning.startswith("random:") for warning in df.attrs["warnings"])
    pd.concat([rows, rows.iloc[:1]]).to_csv(path, index=False)
    with pytest.raises(ValueError, match="Yinelenen trial"):
        load_search_results(search.results_root())


def test_old_results_rejected_without_relabelling(fit_data):
    root = search.results_root()
    assert load_search_results(root).empty
    path = search.results_path("grid")
    path.parent.mkdir(parents=True)
    legacy = b"method,model,seed,trial,f1_macro_mean\ngrid,logreg,42,0,0.9\n"
    path.write_bytes(legacy)
    with pytest.raises(ValueError, match="hash'siz"):
        load_search_results(root)
    assert path.read_bytes() == legacy
