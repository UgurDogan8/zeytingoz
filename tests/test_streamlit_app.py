"""Streamlit uygulamasının başsız (headless) duman testleri: AppTest betiği tarayıcısız çalıştırır."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from zeytingoz import config

APP = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")
TIMEOUT = 60


def _texts(elements) -> str:
    return "\n".join(str(e.value) for e in elements)


@pytest.fixture
def no_results(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path)
    return tmp_path


def test_app_renders_three_tabs(make_bundle, monkeypatch, no_results):
    monkeypatch.setenv(config.MODEL_ENV_VAR, str(make_bundle("logreg")))
    at = AppTest.from_file(APP, default_timeout=TIMEOUT).run()
    assert not at.exception
    assert [t.label for t in at.tabs] == ["Teşhis", "Model Karşılaştırma ve HPO Laboratuvarı", "Model Kartı"]
    assert "açık renkli bir zemine" in _texts(at.info)
    assert "Sonuçlar henüz yok" in _texts(at.info)


def _click_example(bundle, monkeypatch) -> AppTest:
    monkeypatch.setenv(config.MODEL_ENV_VAR, str(bundle))
    at = AppTest.from_file(APP, default_timeout=TIMEOUT).run()
    at.button[0].click().run()
    assert not at.exception
    assert len(at.get("progress")) == len(config.CLASSES)  # olasılık çubukları
    assert at.metric[0].label == "Güven skoru"
    return at


def test_confident_prediction_shows_label(make_bundle, monkeypatch, no_results):
    # Hep "healthy" diyen model: güven 1.0 >= eşik -> normal sonuç
    at = _click_example(make_bundle("dummy", {"strategy": "constant", "constant": 0}), monkeypatch)
    assert "Sağlıklı" in _texts(at.success)
    assert at.metric[0].value == "%100,0"
    assert "Emin değilim" not in _texts(at.warning)


def test_low_confidence_abstains_and_shows_top_two(make_bundle, monkeypatch, no_results):
    # Her sınıfa 1/3 veren model: güven 0.33 < 0.60 -> çekimser
    at = _click_example(make_bundle("dummy", {"strategy": "uniform"}), monkeypatch)
    warning = _texts(at.warning)
    assert not at.success
    assert "Emin değilim" in warning and "En olası iki sınıf" in warning
    assert "açık renkli bir zemine koyup tekrar çekin" in warning
    assert "öneri gösterilmiyor" in _texts(at.info)


def test_app_reads_github_token_from_secrets(fake_github, monkeypatch, tmp_path, no_results):
    """Deploy senaryosu: model gizli Release'ten iner, token yalnızca st.secrets'ta."""
    import streamlit as st

    st.cache_resource.clear()  # başka testin önbelleğe aldığı model kullanılmasın
    monkeypatch.setenv(config.MODEL_ENV_VAR, fake_github.url)
    monkeypatch.delenv(config.GITHUB_TOKEN_KEY, raising=False)
    monkeypatch.setattr(config, "MODEL_CACHE_DIR", tmp_path / "cache")
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    at.secrets[config.GITHUB_TOKEN_KEY] = fake_github.token
    at.run()
    assert not at.exception
    assert not at.error, _texts(at.error)
    assert "/repos/o/r/releases/assets/7" in fake_github.seen["calls"]
    assert fake_github.seen["storage_auth"] is None
    st.cache_resource.clear()


def test_missing_model_shows_error_not_crash(tmp_path, monkeypatch, no_results):
    monkeypatch.setenv(config.MODEL_ENV_VAR, str(tmp_path / "yok.joblib"))
    at = AppTest.from_file(APP, default_timeout=TIMEOUT).run()
    assert not at.exception
    assert "Model yüklenemedi" in _texts(at.error)


def test_comparison_tab_reads_results(make_bundle, monkeypatch, no_results):
    rng = np.random.default_rng(0)
    rows = [
        {"method": method, "model": "logreg", "seed": seed, "trial": t, "params": "{}",
         "f1_macro_mean": float(rng.uniform(0.8, 0.95)), "f1_macro_std": 0.01, "fit_seconds": 1.0}
        for method, seeds in {"grid": [42], "random": [42, 43], "bayes": [42, 43]}.items()
        for seed in seeds for t in range(4)
    ]
    df = pd.DataFrame(rows)
    for method in ("grid", "random", "bayes"):
        df[df.method == method].to_csv(no_results / f"{method}_results.csv", index=False)
    monkeypatch.setenv(config.MODEL_ENV_VAR, str(make_bundle("logreg")))
    at = AppTest.from_file(APP, default_timeout=TIMEOUT).run()
    assert not at.exception
    assert "Sonuçlar henüz yok" not in _texts(at.info)
    assert at.selectbox[0].value == "logreg"
