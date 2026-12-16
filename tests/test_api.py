import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from conftest import ALWAYS_OOD, NEVER_OOD
from zeytingoz import config, image_validation
from zeytingoz.image_validation import INVALID_IMAGE_MESSAGE


def _client(monkeypatch, model_path, detector_factory):
    import api.main as api_main

    monkeypatch.setenv(config.MODEL_ENV_VAR, str(model_path))
    monkeypatch.setattr(api_main, "load_ood_detector", detector_factory)
    return TestClient(api_main.app)


@pytest.fixture
def client(make_bundle, make_ood_detector, monkeypatch):
    with _client(monkeypatch, make_bundle("logreg"), lambda: make_ood_detector(NEVER_OOD)) as c:
        yield c  # "with" -> lifespan çalışır, model ve OOD indeksi yüklenir


@pytest.fixture
def client_without_model(tmp_path, make_ood_detector, monkeypatch):
    with _client(monkeypatch, tmp_path / "yok.joblib", lambda: make_ood_detector(NEVER_OOD)) as c:
        yield c


def _upload(client, data: bytes, content_type: str = "image/jpeg", name: str = "leaf.jpg"):
    return client.post("/predict", files={"file": (name, data, content_type)})


def test_health_ok(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["model"] == "logreg" and body["classes"] == config.CLASSES


def test_health_reports_missing_model(client_without_model):
    r = client_without_model.get("/health")
    assert r.status_code == 503
    assert r.json()["status"] == "model_unavailable" and "FileNotFoundError" in r.json()["detail"]


def test_predict_without_model_is_503(client_without_model, jpeg_bytes):
    assert _upload(client_without_model, jpeg_bytes).status_code == 503


def test_predict_ok(client, jpeg_bytes):
    r = _upload(client, jpeg_bytes)
    assert r.status_code == 200
    body = r.json()
    assert list(body) == ["label", "label_tr", "probabilities", "confidence", "ood_score", "is_ood"]
    assert body["is_ood"] is False and 0.0 <= body["ood_score"] <= 2.0
    assert body["label"] in config.CLASSES
    assert list(body["probabilities"]) == config.CLASSES
    assert sum(body["probabilities"].values()) == pytest.approx(1.0, abs=1e-6)
    assert body["confidence"] == body["probabilities"][body["label"]]


def test_predict_accepts_png(client):
    buf = io.BytesIO()
    Image.new("RGBA", (50, 40), (0, 128, 0, 255)).save(buf, format="PNG")
    assert _upload(client, buf.getvalue(), "image/png", "leaf.png").status_code == 200


def test_non_image_content_type_is_415(client):
    r = _upload(client, b"merhaba", "text/plain", "not.txt")
    assert r.status_code == 415
    assert "image/*" in r.json()["detail"]


def test_corrupt_image_is_422(client, jpeg_bytes):
    assert _upload(client, b"bu bir jpeg degil").status_code == 422
    assert _upload(client, jpeg_bytes[: len(jpeg_bytes) // 3]).status_code == 422  # yarıda kesilmiş JPEG


def test_empty_file_is_400(client):
    r = _upload(client, b"")
    assert r.status_code == 400
    assert r.json()["detail"] == "Dosya boş."


def test_too_large_file_is_413(client, jpeg_bytes, monkeypatch):
    import api.main

    monkeypatch.setattr(api.main, "MAX_UPLOAD_BYTES", len(jpeg_bytes) - 1)
    assert _upload(client, jpeg_bytes).status_code == 413


def test_missing_file_field_is_422(client):
    assert client.post("/predict").status_code == 422


def test_predict_flags_out_of_distribution(make_bundle, make_ood_detector, monkeypatch, jpeg_bytes):
    with _client(monkeypatch, make_bundle("logreg"), lambda: make_ood_detector(ALWAYS_OOD)) as c:
        body = _upload(c, jpeg_bytes).json()
    assert body["is_ood"] is True and body["ood_score"] > 0.0
    assert body["label"] in config.CLASSES  # sınıf yine döner; göstermemek istemcinin işi


def test_ood_index_failure_makes_service_unavailable(make_bundle, monkeypatch, jpeg_bytes):
    def broken():
        raise FileNotFoundError("app/ood_threshold.json yok")

    with _client(monkeypatch, make_bundle("logreg"), broken) as c:
        health = c.get("/health")
        assert health.status_code == 503 and "ood_threshold" in health.json()["detail"]
        assert _upload(c, jpeg_bytes).status_code == 503


def test_openapi_documents_ood_fields(client):
    props = client.get("/openapi.json").json()["components"]["schemas"]["Prediction"]["properties"]
    assert {"ood_score", "is_ood"} <= set(props)


# --- Ortak görüntü doğrulaması (zeytingoz.image_validation) ------------------------------
@pytest.mark.parametrize("case", ["text_as_jpg", "truncated_jpg"])
def test_invalid_image_is_422_with_descriptive_json(client, invalid_uploads, case):
    name, data, reason = invalid_uploads[case]
    r = _upload(client, data, "image/jpeg", name)
    assert r.status_code == 422
    detail = r.json()["detail"]
    assert detail["error"] == reason
    assert detail["message"] == INVALID_IMAGE_MESSAGE
    assert detail["detail"]


def test_zero_byte_jpg_is_400(client, invalid_uploads):
    name, data, _ = invalid_uploads["empty"]
    r = _upload(client, data, "image/jpeg", name)
    assert r.status_code == 400 and r.json()["detail"] == "Dosya boş."


def test_valid_png_is_200(client, png_bytes):
    r = _upload(client, png_bytes, "image/png", "leaf.png")
    assert r.status_code == 200 and r.json()["label"] in config.CLASSES


def test_too_many_pixels_is_413(client, png_bytes, monkeypatch):
    monkeypatch.setattr(image_validation, "MAX_IMAGE_PIXELS", 100)
    r = _upload(client, png_bytes, "image/png", "leaf.png")
    assert r.status_code == 413
    assert r.json()["detail"]["error"] == "too_large"


def test_invalid_image_never_reaches_model(client, invalid_uploads, monkeypatch):
    called = []
    monkeypatch.setattr(client.app.state.predictor, "predict", lambda data: called.append(data))
    for name, data, _ in invalid_uploads.values():
        assert _upload(client, data, "image/jpeg", name).status_code in (400, 422)
    assert called == []
