"""Keşifsel hata analizi: holdout tahminlerini yalnızca okur, sayılar holdout'la tutarlı."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
HOLDOUT_FILES = sorted((ROOT / "results" / "holdout").iterdir()) + [ROOT / "results" / "holdout_log.csv"]


def _load_script():
    spec = importlib.util.spec_from_file_location("error_analysis", ROOT / "scripts" / "error_analysis.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    module = _load_script()
    module.OUT_DIR = tmp_path_factory.mktemp("error_analysis")
    before = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in HOLDOUT_FILES}
    result = module.main(["--no-figures"])
    after = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in HOLDOUT_FILES}
    return module, result, before, after


def test_holdout_files_untouched(run):
    _, _, before, after = run
    assert before == after


def test_counts_match_holdout(run):
    module, result, _, _ = run
    df, cases = result["all"], result["cases"]
    metrics = json.loads(module.HOLDOUT_METRICS.read_text(encoding="utf-8"))
    pre = metrics["preregistered"]
    assert len(df) == metrics["n_test"] == 497
    assert int(df["abstained"].sum()) == pre["n_abstained"] == 7
    n_wrong = int(df["wrong"].sum())
    assert n_wrong == round((1 - metrics["metrics"]["accuracy"]) * len(df)) == 17
    assert len(cases) == int((df["wrong"] | df["abstained"]).sum()) == 20
    assert int(df["peacock_to_healthy"].sum()) == 8
    # Cevap verilenlerde doğruluk ön kayıtlı değerle aynı (477 / 490).
    answered = df[~df["abstained"]]
    acc = float((~answered["wrong"]).mean())
    assert acc == pytest.approx(pre["metrics"]["abstention_accuracy_answered"]["estimate"])


def test_breakdown_partitions_every_factor(run):
    _, result, _, _ = run
    table = result["breakdown"]
    for _, part in table.groupby("faktör"):
        assert part["n_test"].sum() == 497
        assert part["yanlış"].sum() == 17
        assert part["çekimser"].sum() == 7
        assert (part["yanlış_grup"] <= part["yanlış"]).all()
    wood = table[table["düzey"].str.startswith("ahşap")].iloc[0]
    assert wood["n_test"] == 26 and wood["yanlış"] == 0


def test_outputs_written_only_to_out_dir(run):
    module, _, _, _ = run
    assert {p.name for p in module.OUT_DIR.iterdir()} == {"cases.csv", "breakdown.csv"}
