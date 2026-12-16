import functools
import hashlib
import http.server
import io
import json
import threading

import joblib
import numpy as np
import pytest
from PIL import Image, UnidentifiedImageError

from conftest import ALWAYS_OOD, NEVER_OOD
from zeytingoz import config
from zeytingoz.inference import (
    RESULT_KEYS,
    Predictor,
    default_model_source,
    is_uncertain,
    save_bundle,
    top_k,
)
from zeytingoz.models import MODEL_NAMES, build_model


def assert_valid_result(r: dict) -> None:
    assert tuple(r) == RESULT_KEYS
    assert r["label"] in config.CLASSES
    assert r["label_tr"] == config.CLASS_LABELS_TR[r["label"]]
    assert list(r["probabilities"]) == config.CLASSES  # sıra sabit: label_id sırası
    probs = np.array(list(r["probabilities"].values()))
    assert np.all((probs >= 0) & (probs <= 1))
    assert probs.sum() == pytest.approx(1.0, abs=1e-6)
    assert r["confidence"] == max(r["probabilities"].values()) == r["probabilities"][r["label"]]
    json.dumps(r)  # API'den doğrudan dönebilmeli (numpy tipi kalmamalı)


def test_predict_output_format(make_bundle, jpeg_bytes):
    predictor = Predictor.load(make_bundle("logreg"))
    assert_valid_result(predictor.predict(jpeg_bytes))
    assert predictor.model_name == "logreg" and not predictor.is_dev


@pytest.mark.parametrize("model_name", MODEL_NAMES)
def test_every_model_type_loads_and_predicts(make_bundle, toy_embeddings, model_name):
    predictor = Predictor.load(make_bundle(model_name))
    X, y = toy_embeddings
    for i in (0, 45, 89):  # her sınıftan bir örnek
        assert_valid_result(predictor.predict_embedding(X[i]))


def test_path_bytes_and_pil_inputs_agree(make_bundle, jpeg_bytes, tmp_path):
    predictor = Predictor.load(make_bundle("logreg"))
    path = tmp_path / "leaf.jpg"
    path.write_bytes(jpeg_bytes)
    ref = predictor.predict(path)
    for source in (str(path), jpeg_bytes, io.BytesIO(jpeg_bytes), Image.open(io.BytesIO(jpeg_bytes))):
        r = predictor.predict(source)
        assert r["label"] == ref["label"]
        assert r["probabilities"] == pytest.approx(ref["probabilities"], abs=1e-6)


def test_corrupt_image_raises(make_bundle):
    predictor = Predictor.load(make_bundle("logreg"))
    with pytest.raises(UnidentifiedImageError):
        predictor.predict(b"%PDF-1.4 bu bir goruntu degil")


def test_load_errors(make_bundle, tmp_path):
    with pytest.raises(FileNotFoundError, match="train_dev_model"):
        Predictor.load(tmp_path / "yok.joblib")
    bad = tmp_path / "bad.joblib"
    joblib.dump({"format": 999}, bad)
    with pytest.raises(ValueError, match="biçimi"):
        Predictor.load(bad)
    with pytest.raises(ValueError, match="sha256"):
        Predictor.load(make_bundle("logreg"), sha256="0" * 64)


def test_save_bundle_rejects_pipeline_missing_a_class(toy_embeddings, backbone_state, tmp_path):
    X, y = toy_embeddings
    mask = y < 2
    pipeline = build_model("logreg", {"C": 0.01}).fit(X[mask], y[mask])
    with pytest.raises(ValueError, match="tüm sınıflarla"):
        save_bundle(tmp_path / "x.joblib", pipeline, "logreg", {}, purpose="test", trained_on="-",
                    n_samples=int(mask.sum()), backbone_state=backbone_state)


@pytest.fixture
def http_server(make_bundle):
    """Paketin bulunduğu klasörü yerel bir HTTP sunucusundan servis eder (GitHub Release yerine)."""
    bundle = make_bundle("logreg")
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(bundle.parent))
    handler.log_message = lambda *a, **k: None
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}/{bundle.name}", bundle
    server.shutdown()
    server.server_close()


def test_load_from_url_downloads_once_and_verifies_hash(http_server, tmp_path, jpeg_bytes):
    url, bundle = http_server
    digest = hashlib.sha256(bundle.read_bytes()).hexdigest()
    cache = tmp_path / "cache"

    predictor = Predictor.load(url, cache_dir=cache, sha256=digest)
    assert_valid_result(predictor.predict(jpeg_bytes))
    cached = list(cache.iterdir())
    assert len(cached) == 1 and cached[0].name.endswith(bundle.name)

    mtime = cached[0].stat().st_mtime_ns
    Predictor.load(url, cache_dir=cache, sha256=digest)  # ikinci kez: önbellekten
    assert cached[0].stat().st_mtime_ns == mtime

    with pytest.raises(ValueError, match="sha256"):  # indirilen dosyanın özeti uyuşmazsa
        Predictor.load(url, cache_dir=tmp_path / "cache2", sha256="f" * 64)
    assert not any((tmp_path / "cache2").iterdir())  # yarım / hatalı dosya önbellekte kalmaz


def test_default_model_source_order(monkeypatch, tmp_path):
    monkeypatch.delenv(config.MODEL_ENV_VAR, raising=False)
    dev, final = tmp_path / "dev_logreg.joblib", tmp_path / "final_logreg.joblib"
    monkeypatch.setattr(config, "DEV_MODEL_PATH", dev)
    monkeypatch.setattr(config, "FINAL_MODEL_PATH", final)
    dev.write_bytes(b"x")
    assert default_model_source() == config.model_release_url()  # dev paket varsayılan değil -> Release
    final.write_bytes(b"x")
    assert default_model_source() == str(final)  # yerel final paket varsa o (sha256 doğrulanır)
    monkeypatch.setenv(config.MODEL_ENV_VAR, "https://example.com/m.joblib")
    assert default_model_source() == "https://example.com/m.joblib"  # ortam değişkeni hepsinden önce


def test_model_release_is_final_model_v1():
    url = config.model_release_url()
    assert url == "https://github.com/UgurDogan8/zeytingoz/releases/download/model-v1/final_logreg.joblib"
    assert config.MODEL_RELEASE["sha256"] == "73488cf5be938d24568296115b06c27e37494b92f493cd1cc6d7ab6a00696680"
    assert config.FINAL_MODEL_PATH.name == config.MODEL_RELEASE["asset"]
    if config.FINAL_MODEL_PATH.exists():  # models/ git dışı; yerel kopya varsa Release'tekiyle aynı olmalı
        predictor = Predictor.load()
        assert predictor.meta["purpose"] == "final" and predictor.meta["trained_on"] == "train+val"
        assert not predictor.is_dev and predictor.params == {"C": 0.03815823389432584, "class_weight": None}


def test_local_final_bundle_is_sha256_verified(make_bundle, monkeypatch, tmp_path):
    monkeypatch.delenv(config.MODEL_ENV_VAR, raising=False)
    final = tmp_path / "final_logreg.joblib"
    final.write_bytes(make_bundle("logreg").read_bytes())
    monkeypatch.setattr(config, "FINAL_MODEL_PATH", final)
    monkeypatch.setattr(config, "MODEL_RELEASE", {**config.MODEL_RELEASE, "sha256": "0" * 64})
    with pytest.raises(ValueError, match="sha256"):
        Predictor.load()  # yerel kopya değiştirilmişse yüklenmez
    monkeypatch.setattr(config, "MODEL_RELEASE", {**config.MODEL_RELEASE,
                                                  "sha256": hashlib.sha256(final.read_bytes()).hexdigest()})
    assert Predictor.load().model_name == "logreg"


def test_uncertainty_and_top_k():
    r = {"probabilities": {"healthy": 0.5, "aculus_olearius": 0.3, "peacock_spot": 0.2}, "confidence": 0.5}
    assert is_uncertain(r)  # 0.5 < 0.60
    assert not is_uncertain({**r, "confidence": config.ABSTAIN_THRESHOLD})  # eşik dahil -> normal sonuç
    assert top_k(r) == [("healthy", 0.5), ("aculus_olearius", 0.3)]


# --- Gizli repodan GitHub Release indirme (fake_github: conftest.py) -------------------


def test_private_release_download_with_token(fake_github, tmp_path, jpeg_bytes):
    digest, seen = fake_github.digest, fake_github.seen
    predictor = Predictor.load(fake_github.url, token=fake_github.token, sha256=digest, cache_dir=tmp_path)
    assert_valid_result(predictor.predict(jpeg_bytes))
    assert seen["calls"][:2] == ["/repos/o/r/releases/tags/model-dev", "/repos/o/r/releases/assets/7"]
    assert seen["storage_auth"] is None  # token yönlendirilen depolama adresine gitmez


def test_private_release_token_from_env(fake_github, tmp_path, monkeypatch):
    digest = fake_github.digest
    monkeypatch.setenv(config.GITHUB_TOKEN_KEY, fake_github.token)
    assert Predictor.load(fake_github.url, sha256=digest, cache_dir=tmp_path).model_name == "logreg"


def test_private_release_bad_token_gives_clear_error(fake_github, tmp_path):
    digest = fake_github.digest
    with pytest.raises(RuntimeError, match="Contents: Read-only") as exc:
        Predictor.load(fake_github.url, token="yanlis-token", sha256=digest, cache_dir=tmp_path)
    assert "yanlis-token" not in str(exc.value)  # token hata mesajına sızmaz


def test_release_url_uses_configured_sha256(fake_github, tmp_path, monkeypatch):
    digest = fake_github.digest
    monkeypatch.setattr(config, "MODEL_RELEASE", {"repo": "o/r", "tag": "model-dev", "asset": "dev_m.joblib",
                                                  "sha256": "0" * 64})
    with pytest.raises(ValueError, match="sha256"):  # config'teki özet uyuşmuyor -> reddedilir
        Predictor.load(fake_github.url, token=fake_github.token, cache_dir=tmp_path)


def test_without_detector_ood_fields_are_none(make_bundle, jpeg_bytes):
    r = Predictor.load(make_bundle("logreg")).predict(jpeg_bytes)
    assert r["ood_score"] is None and r["is_ood"] is None


@pytest.mark.parametrize("threshold, expected", [(NEVER_OOD, False), (ALWAYS_OOD, True)])
def test_predict_adds_ood_fields(make_bundle, make_ood_detector, jpeg_bytes, threshold, expected):
    predictor = Predictor.load(make_bundle("logreg"), ood=make_ood_detector(threshold))
    r = predictor.predict(jpeg_bytes)
    assert_valid_result(r)
    assert r["is_ood"] is expected and isinstance(r["ood_score"], float)
    # dondurulmuş omurga: OOD skoru sınıflandırıcının gördüğü embedding'le hesaplanır
    assert predictor.backbone_frozen
    assert r["ood_score"] == pytest.approx(predictor.ood.check(predictor.embed(jpeg_bytes))["ood_score"])


def test_finetuned_bundle_scores_ood_with_frozen_backbone(
    make_ood_detector, toy_embeddings, backbone_state, tmp_path, jpeg_bytes, monkeypatch
):
    """Paketin omurgası fine-tune edilmişse OOD skoru yine orijinal (dondurulmuş) ağırlıklarla."""
    import torch

    from zeytingoz import inference

    X, y = toy_embeddings
    tuned = dict(backbone_state)
    tuned["conv_stem.weight"] = backbone_state["conv_stem.weight"] * 1.5  # "fine-tune edilmiş" ilk katman
    path = save_bundle(tmp_path / "ft.joblib", build_model("logreg", {"C": 0.01}).fit(X, y), "logreg", {},
                       purpose="test", trained_on="synthetic", n_samples=len(y), backbone_state=tuned,
                       backbone_frozen=False)
    monkeypatch.setattr(inference, "download_backbone_weights", lambda: backbone_state)  # ağ yok
    predictor = Predictor.load(path, ood=make_ood_detector(NEVER_OOD))
    assert not predictor.backbone_frozen
    frozen_sd = predictor.ood_backbone.state_dict()
    assert all(torch.equal(frozen_sd[k], backbone_state[k]) for k in backbone_state if not k.startswith("classifier"))

    r = predictor.predict(jpeg_bytes)
    frozen_emb = inference.embed_batch(predictor.ood_backbone, inference.preprocess(jpeg_bytes).unsqueeze(0))[0]
    assert r["ood_score"] == pytest.approx(predictor.ood.check(frozen_emb)["ood_score"])
    assert r["ood_score"] != pytest.approx(predictor.ood.check(predictor.embed(jpeg_bytes))["ood_score"])
