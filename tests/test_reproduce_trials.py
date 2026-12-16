"""Son kontrol betiği: deneme seçimi, holdout tek kullanım denetimi ve kayıtlı sonuç."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def module():
    spec = importlib.util.spec_from_file_location("reproduce_trials", ROOT / "scripts" / "reproduce_trials.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _results(module):
    return {m: pd.read_csv(module.HPO_DIR / m / f"{m}_results.csv") for m in module.METHODS}


def test_selection_two_per_method_six_distinct_models_deterministic(module):
    first = module.select_trials(_results(module))
    second = module.select_trials(_results(module))
    pd.testing.assert_frame_equal(first, second)
    assert first["method"].value_counts().to_dict() == {"grid": 2, "random": 2, "bayes": 2}
    assert first["model"].nunique() == 6


def test_committed_check_matches_selection_and_passed(module):
    table = pd.read_csv(module.OUT_CSV)
    summary = json.loads(module.OUT_JSON.read_text(encoding="utf-8"))
    selected = module.select_trials(_results(module))
    assert table[["method", "model", "seed", "trial"]].values.tolist() == \
        selected[["method", "model", "seed", "trial"]].values.tolist()
    assert table["f1_macro_csv"].tolist() == selected["f1_macro_mean"].tolist()
    assert summary["tolerance"] == 1e-9 and summary["all_within_tolerance"]
    assert (table["abs_diff_f1_macro"] <= 1e-9).all() and table["fold_f1_macro_equal"].all()
    assert summary["loaded_splits"] == ["train"]
    assert summary["holdout_single_use"]["ok"]


def _write_log(path: Path, statuses: list[str], record: dict) -> None:
    rows = [{**record, "mode": "resmî", "status": s} for s in statuses]
    pd.DataFrame(rows).to_csv(path, index=False)


RECORD = {"timestamp": "2026-12-16T18:40:44", "git_commit": "abc", "split_md5": "def",
          "preregistration_sha256": "123"}


@pytest.mark.parametrize("statuses,marker,ok", [
    (["tamamlandı"], True, True),
    (["tamamlandı"], False, False),        # işaret dosyası yok
    (["başladı"], True, False),            # yarıda kalmış
    (["tamamlandı", "tamamlandı"], True, False),  # iki kullanım
])
def test_single_use_check(module, monkeypatch, tmp_path, statuses, marker, ok):
    log, marker_path = tmp_path / "holdout_log.csv", tmp_path / "marker.json"
    _write_log(log, statuses, RECORD)
    if marker:
        marker_path.write_text(json.dumps(RECORD), encoding="utf-8")
    monkeypatch.setattr(module, "HOLDOUT_LOG", log)
    monkeypatch.setattr(module, "single_use_marker", lambda: marker_path)
    assert module.check_holdout_single_use()["ok"] is ok


def test_marker_must_match_log(module, monkeypatch, tmp_path):
    log, marker_path = tmp_path / "holdout_log.csv", tmp_path / "marker.json"
    _write_log(log, ["tamamlandı"], RECORD)
    marker_path.write_text(json.dumps({**RECORD, "git_commit": "other"}), encoding="utf-8")
    monkeypatch.setattr(module, "HOLDOUT_LOG", log)
    monkeypatch.setattr(module, "single_use_marker", lambda: marker_path)
    assert not module.check_holdout_single_use()["ok"]
