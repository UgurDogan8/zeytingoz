"""Streamlit uygulamasının başsız (headless) duman testleri: AppTest betiği tarayıcısız çalıştırır."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image
from streamlit.testing.v1 import AppTest

from conftest import ALWAYS_OOD, NEVER_OOD, fake_search_scores
from zeytingoz import config, gradcam, inference, search
from zeytingoz.ood import OODDetector

APP = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")
TIMEOUT = 60


def _texts(elements) -> str:
    return "\n".join(str(e.value) for e in elements)


def _images(app: AppTest):
    return app.get("image") or app.get("imgs")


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


@pytest.mark.parametrize("class_id,label", list(enumerate(config.CLASSES)))
def test_confident_prediction_shows_label_and_care(class_id, label, make_bundle, monkeypatch, no_results):
    at = _click_example(make_bundle("dummy", {"strategy": "constant", "constant": class_id}), monkeypatch)
    assert config.CLASS_LABELS_TR[label] in _texts(at.success)
    assert at.metric[0].value == "%100,0"
    assert "Emin değilim" not in _texts(at.warning)
    assert "zeytin yaprağı algılanmadı" not in _texts(at.warning)
    assert "(OOD) skoru" in _texts(at.caption)  # yaprak görüntüsünde de skor küçük satırda
    entries = json.loads(Path(APP).with_name("recommendations.json").read_text(encoding="utf-8"))
    assert set(entries) == set(config.CLASSES)
    assert entries[label]["title"] in _texts(at.markdown)
    assert all(item in _texts(at.markdown) for item in entries[label]["items"])
    assert all(source in _texts(at.caption) for source in entries[label]["sources"])


def test_abstention_caption_uses_final_threshold_and_test_accuracy(make_bundle, monkeypatch, no_results):
    at = _click_example(make_bundle("logreg"), monkeypatch)
    holdout = json.loads(config.HOLDOUT_METRICS_JSON.read_text(encoding="utf-8"))["preregistered"]
    accuracy = holdout["metrics"]["abstention_accuracy_answered"]["estimate"]  # 477 / 490
    assert f"{accuracy * 100:.1f}" == "97.3"
    assert ("Güven %57'nin altındaysa uygulama çekimser kalır (eşik doğrulama bölmesinde seçildi; "
            "testte cevap verilen görüntülerde doğruluk %97,3).") in _texts(at.caption)
    assert "geçicidir" not in _texts(at.caption)


@pytest.mark.parametrize("dev", [False, True])
def test_dev_model_warning_only_for_dev_bundle(dev, make_bundle, monkeypatch, no_results):
    monkeypatch.setenv(config.MODEL_ENV_VAR, str(make_bundle("logreg")))
    monkeypatch.setattr(inference.Predictor, "is_dev", property(lambda self: dev))
    at = AppTest.from_file(APP, default_timeout=TIMEOUT).run()
    assert not at.exception
    assert ("geliştirme modeli" in _texts(at.warning)) == dev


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
    # Yalnızca Teşhis sekmesi: Model Kartı sekmesi sınıf adlarını her zaman içerir.
    diagnosis = _texts(at.tabs[0].markdown)
    assert "Sağlıklı" not in diagnosis and "Bakım önerisi" not in diagnosis
    assert not any("ısı haritası" in button.label for button in at.button)
    assert len(_images(at)) == 1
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
    assert "Bakım önerisi" not in _texts(at.markdown)
    assert not any("ısı haritası" in button.label for button in at.button)


@pytest.mark.parametrize("decision,method", [
    (None, None), ("missing", None), (True, None),
    (False, "Grad-CAM"), (False, "Örtme duyarlılığı"),
])
def test_explanation_requires_explicit_id_prediction(decision, method, tmp_path, monkeypatch, no_results):
    image = Image.new("RGB", (12, 8), "green")
    example = tmp_path / "healthy.jpg"
    image.save(example)
    original_glob = Path.glob
    monkeypatch.setattr(Path, "glob", lambda self, pattern: (
        iter([example]) if self.name == "examples" else original_glob(self, pattern)
    ))
    monkeypatch.setenv(config.MODEL_ENV_VAR, str(tmp_path / "stub.joblib"))
    result = {
        "label": "healthy", "label_tr": "Sağlıklı", "confidence": 1.0,
        "probabilities": dict(zip(config.CLASSES, [1.0, 0.0, 0.0])),
        "ood_score": 0.3 if decision is True else 0.2,
    }
    if decision != "missing":
        result["is_ood"] = decision
    predictor = SimpleNamespace(
        predict=lambda _: result, is_dev=False, source="stub", model_name="logreg",
        params={}, meta={}, pipeline=object(), ood=SimpleNamespace(threshold=0.25),
    )
    monkeypatch.setattr(inference.Predictor, "load", lambda *args, **kwargs: predictor)
    calls = []

    def record(method_name):
        def explain(predictor, data, *, label, is_ood):
            calls.append((method_name, label, is_ood))
            return gradcam.Heatmap(np.ones((image.height, image.width)), image)
        return explain

    monkeypatch.setattr(gradcam, "supports_gradcam", lambda _: method == "Grad-CAM")
    monkeypatch.setattr(gradcam, "explain_gradcam", record("Grad-CAM"))
    monkeypatch.setattr(gradcam, "explain_occlusion", record("Örtme duyarlılığı"))
    app = AppTest.from_file(APP, default_timeout=TIMEOUT).run()
    app.button[0].click().run()
    assert not app.exception and not calls
    assert len(_images(app)) == 1
    buttons = [button for button in app.button if "ısı haritası" in button.label]
    if method:
        assert len(buttons) == 1 and buttons[0].label.startswith(method)
        buttons[0].click().run()
        assert not app.exception
        assert calls == [(method, "healthy", False)]
        assert len(_images(app)) == 2
    else:
        assert not buttons
        assert "Bakım önerisi" not in _texts(app.markdown)
        warning = "zeytin yaprağı algılanmadı" if decision is True else "kontrolü tamamlanamadı"
        assert warning in _texts(app.warning)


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


# --- Bozuk / geçersiz yüklemeler (zeytingoz.image_validation) -----------------------------
INVALID_MESSAGE = "Dosya okunamadı. Geçerli bir fotoğraf (JPG, PNG, WEBP, BMP) yükleyin."


def _upload(bundle, monkeypatch, name: str, data: bytes, mime: str) -> AppTest:
    monkeypatch.setenv(config.MODEL_ENV_VAR, str(bundle))
    at = AppTest.from_file(APP, default_timeout=TIMEOUT).run()
    at.file_uploader[0].set_value((name, data, mime)).run()
    return at


def _assert_rejected_without_diagnosis(at: AppTest) -> None:
    assert not at.exception, at.exception
    assert INVALID_MESSAGE in _texts(at.error)
    assert not _images(at)  # st.image hiç çağrılmadı
    assert not at.success and not at.metric and not at.get("progress")  # teşhis ve olasılık yok
    assert "(OOD) skoru" not in _texts(at.caption)  # OOD satırı yok
    assert not any("ısı haritası" in button.label for button in at.button)  # Grad-CAM yok
    assert "Bakım önerisi" not in _texts(at.tabs[0].markdown)


@pytest.mark.parametrize("case", ["text_as_jpg", "truncated_jpg", "empty"])
def test_invalid_upload_shows_error_and_does_not_crash(make_bundle, monkeypatch, no_results, invalid_uploads, case):
    name, data, _ = invalid_uploads[case]
    at = _upload(make_bundle("logreg"), monkeypatch, name, data, "image/jpeg")
    _assert_rejected_without_diagnosis(at)


def test_invalid_camera_photo_shows_error(make_bundle, monkeypatch, no_results, invalid_uploads):
    monkeypatch.setenv(config.MODEL_ENV_VAR, str(make_bundle("logreg")))
    at = AppTest.from_file(APP, default_timeout=TIMEOUT).run()
    at.toggle(key="camera_on").set_value(True).run()
    _, data, _ = invalid_uploads["truncated_jpg"]
    at.camera_input[0].set_value(("camera.jpg", data, "image/jpeg")).run()
    _assert_rejected_without_diagnosis(at)


def test_too_many_pixels_shows_same_message(make_bundle, monkeypatch, no_results, png_bytes):
    from zeytingoz import image_validation

    monkeypatch.setattr(image_validation, "MAX_IMAGE_PIXELS", 100)
    at = _upload(make_bundle("logreg"), monkeypatch, "leaf.png", png_bytes, "image/png")
    _assert_rejected_without_diagnosis(at)
    assert "en fazla" in _texts(at.caption)


def test_valid_png_upload_is_diagnosed(make_bundle, monkeypatch, no_results, png_bytes):
    at = _upload(make_bundle("logreg"), monkeypatch, "leaf.png", png_bytes, "image/png")
    assert not at.exception
    assert not at.error
    assert len(_images(at)) >= 1
    assert "(OOD) skoru" in _texts(at.caption)
    assert at.success or at.warning  # teşhis ya da çekimser uyarısı
