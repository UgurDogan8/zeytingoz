import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from zeytingoz import config


@pytest.fixture
def client(make_bundle, monkeypatch):
    monkeypatch.setenv(config.MODEL_ENV_VAR, str(make_bundle("logreg")))
    from api.main import app

    with TestClient(app) as c:  # "with" -> lifespan çalışır, model yüklenir
        yield c


@pytest.fixture
def client_without_model(tmp_path, monkeypatch):
    monkeypatch.setenv(config.MODEL_ENV_VAR, str(tmp_path / "yok.joblib"))
    from api.main import app

    with TestClient(app) as c:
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
    assert list(body) == ["label", "label_tr", "probabilities", "confidence"]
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
