"""Streamlit uygulamasının başsız (headless) duman testleri: AppTest betiği tarayıcısız çalıştırır."""
from pathlib import Path

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from conftest import ALWAYS_OOD, NEVER_OOD, fake_search_scores
from zeytingoz import config, search
from zeytingoz.ood import OODDetector

APP = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")
TIMEOUT = 60


def _texts(elements) -> str:
    return "\n".join(str(e.value) for e in elements)


@pytest.fixture(autouse=True)
def ood_threshold(make_ood_detector, monkeypatch):
    """Uygulamanın OOD indeksi yerine küçük bir dedektör; varsayılan hiçbir görüntüyü reddetmez.

    Test state["threshold"] = ALWAYS_OOD yaparak her görüntüyü dağılım dışı saydırabilir.
    st.cache_resource süreç geneli olduğundan önbellek her testte temizlenir.
    """
    import streamlit as st

    state = {"threshold": NEVER_OOD}
    monkeypatch.setattr(OODDetector, "from_threshold_file",
                        classmethod(lambda cls, path=None: make_ood_detector(state["threshold"])))
    st.cache_resource.clear()
    yield state
    st.cache_resource.clear()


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
    assert "zeytin yaprağı algılanmadı" not in _texts(at.warning)
    assert "(OOD) skoru" in _texts(at.caption)  # yaprak görüntüsünde de skor küçük satırda


def test_out_of_distribution_hides_diagnosis(make_bundle, monkeypatch, no_results, ood_threshold):
    ood_threshold["threshold"] = ALWAYS_OOD
    # Hep %100 "healthy" diyen model: OOD olmasaydı güvenle teşhis koyardı
    monkeypatch.setenv(config.MODEL_ENV_VAR, str(make_bundle("dummy", {"strategy": "constant", "constant": 0})))
    at = AppTest.from_file(APP, default_timeout=TIMEOUT).run()
    at.button[0].click().run()
    assert not at.exception
    assert ("Görüntüde zeytin yaprağı algılanmadı. Yaprağı açık renkli düz bir zemine koyup tekrar çekin."
            in _texts(at.warning))
    assert not at.success and not at.metric and not at.get("progress")  # teşhis ve olasılık yok
    assert "Sağlıklı" not in _texts(at.markdown) and "Bakım önerisi" not in _texts(at.markdown)
    assert not any("Grad-CAM" in e.label for e in at.expander)  # Grad-CAM bölümü de yok
    caption = _texts(at.caption)
    assert "(OOD) skoru" in caption and "eşik 0,000" in caption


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
    # Deploy'daki gibi: üç sekme açılıyor, sonuç yoksa karşılaştırma sekmesi bilgi veriyor
    assert [t.label for t in at.tabs] == ["Teşhis", "Model Karşılaştırma ve HPO Laboratuvarı", "Model Kartı"]
    assert "Sonuçlar henüz yok" in _texts(at.info)
    at.button[0].click().run()  # örnek görüntüyle tahmin
    assert not at.exception and len(at.get("progress")) == len(config.CLASSES)
    st.cache_resource.clear()


def test_missing_model_shows_error_not_crash(tmp_path, monkeypatch, no_results):
    monkeypatch.setenv(config.MODEL_ENV_VAR, str(tmp_path / "yok.joblib"))
    at = AppTest.from_file(APP, default_timeout=TIMEOUT).run()
    assert not at.exception
    assert "Model yüklenemedi" in _texts(at.error)


def _write_results(folder, monkeypatch):
    X = np.zeros((90, 3))
    y = np.repeat([0, 1, 2], 30)
    groups = np.arange(len(y)) // 2
    rng = np.random.default_rng(0)
    with monkeypatch.context() as patch:
        patch.setattr(search, "evaluate", lambda *a, **k: fake_search_scores(float(rng.uniform(0.8, 0.95))))
        for method in search.METHODS:
            search.run_batch(method, ["logreg", "knn"], [42], X, y, groups,
                             out_dir=folder / method, max_trials=2)


def test_comparison_tab_reads_results(make_bundle, monkeypatch, no_results):
    _write_results(no_results / "hpo", monkeypatch)
    monkeypatch.setenv(config.MODEL_ENV_VAR, str(make_bundle("logreg")))
    at = AppTest.from_file(APP, default_timeout=TIMEOUT).run()
    assert not at.exception
    assert "Sonuçlar henüz yok" not in _texts(at.info)
    assert at.selectbox(key="hpo_model").value == "logreg"
    assert at.multiselect(key="hpo_methods").value == ["Grid", "Random", "Bayes (TPE)"]
    assert len(at.get("vega_lite_chart")) == 2  # en iyi skor eğrisi + süre karşılaştırması
    assert "Grid eğrisi, grid noktalarının 5 rastgele sırasının ortalamasıdır." in _texts(at.caption)
    assert not any("DENEME" in str(w.value) for w in at.warning)  # gerçek sonuçlar: deneme uyarısı yok

    at.multiselect(key="hpo_methods").unselect("Grid").run()  # interaktif yöntem seçimi
    at.selectbox(key="hpo_model").select("knn").run()
    assert not at.exception
    assert at.multiselect(key="hpo_methods").value == ["Random", "Bayes (TPE)"]


def test_comparison_tab_marks_smoke_results(make_bundle, monkeypatch, no_results):
    _write_results(no_results / "smoke", monkeypatch)  # yalnızca smoke sonuçları var
    monkeypatch.setenv(config.MODEL_ENV_VAR, str(make_bundle("logreg")))
    at = AppTest.from_file(APP, default_timeout=TIMEOUT).run()
    assert not at.exception
    assert "Smoke" in at.radio(key="hpo_source").value
    assert any("DENEME verisi" in str(w.value) for w in at.warning)
