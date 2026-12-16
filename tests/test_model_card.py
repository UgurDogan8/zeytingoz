"""Model kartı (docs ve uygulama) resmî holdout sayılarıyla uyumlu kalmalı."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from zeytingoz import config

ROOT = Path(__file__).resolve().parents[1]
CARDS = [ROOT / "docs" / "model_card_draft.md", ROOT / "app" / "model_card.md"]
METRICS = json.loads(config.HOLDOUT_METRICS_JSON.read_text(encoding="utf-8"))
CI_METRICS = ["f1_macro", "accuracy", "precision_macro", "recall_macro", "roc_auc_ovr", "ece",
              "abstention_coverage", "abstention_accuracy_answered", "ood_false_reject_rate",
              "specificity_healthy", "specificity_aculus_olearius", "specificity_peacock_spot"]


def tr(value: float) -> str:
    return f"{value:.3f}".replace(".", ",")


def with_ci(name: str) -> str:
    m = METRICS["preregistered"]["metrics"][name]
    return f"{tr(m['estimate'])} [{tr(m['ci_low'])}–{tr(m['ci_high'])}]"


@pytest.mark.parametrize("card", CARDS, ids=lambda p: p.parent.name)
def test_card_reports_preregistered_holdout_metrics_with_ci(card):
    text = card.read_text(encoding="utf-8")
    for name in CI_METRICS:
        assert with_ci(name) in text, name
    assert tr(METRICS["metrics"]["specificity_macro"]) in text
    for label, stats in METRICS["per_class"].items():
        assert f"| {stats['support']} |" in text, label
        assert tr(stats["recall"]) in text and tr(stats["f1"]) in text, label


@pytest.mark.parametrize("card", CARDS, ids=lambda p: p.parent.name)
def test_card_lists_required_limitations(card):
    text = card.read_text(encoding="utf-8")
    for heading in ("kapalı küme" if card.parent.name == "docs" else "yalnızca üç sınıf",
                    "laboratuvar koşulları", "arka plan kısayolu", "tek bölge", "saha testi bekleniyor"):
        assert heading in text.lower(), heading
    assert "OOD" in text


def test_card_names_final_release_and_sha():
    sha = config.MODEL_RELEASE["sha256"]
    assert sha in CARDS[0].read_text(encoding="utf-8")
    app_text = CARDS[1].read_text(encoding="utf-8")
    assert config.MODEL_RELEASE["tag"] in app_text and f"{sha[:8]}…{sha[-4:]}" in app_text
