"""Testlerin ortak yardımcıları.

Testler models/ klasörüne (git dışı) ve internete bağlı değildir: küçük bir model
paketi her seferinde geçici klasörde kurulur. Omurga, ağırlık indirmemek için
rastgele başlatılmış EfficientNet-B0'dır; mimari ve çıktı boyutu gerçeğiyle aynıdır,
bu yüzden biçim ve akış testleri için yeterlidir.
"""
from __future__ import annotations

import hashlib
import http.server
import io
import json
import threading
import types

import numpy as np
import pandas as pd
import pytest
import timm
from PIL import Image

from zeytingoz import config
from zeytingoz.data import load_embeddings
from zeytingoz.inference import save_bundle
from zeytingoz.metrics import METRIC_NAMES
from zeytingoz.objective import N_SPLITS
from zeytingoz.models import build_model, group_fit_params

EMB_DIM = 1280


def fake_search_scores(value=0.5):
    return {
        **{f"{metric}_{part}": value if part == "mean" else 0.0
           for metric in METRIC_NAMES for part in ("mean", "std")},
        "fold_f1_macro": json.dumps([value] * N_SPLITS), "fit_seconds": 0.01, "wall_seconds": 0.01,
    }



# Küçük veride çalışsın diye bazı modellere hafif ayar (ör. PCA 128 bileşen 90 örnekten fazla).
TINY_PARAMS = {
    "logreg": {"C": 0.01},
    "svm": {},
    "rf": {"n_estimators": 20},
    "knn": {"n_neighbors": 5},
    "hgb": {"pca_components": 8, "min_samples_leaf": 5},
    "mlp": {"hidden_layer_sizes": "32"},
}


@pytest.fixture(scope="session")
def backbone_state():
    torch_model = timm.create_model(config.BACKBONE, pretrained=False)
    return torch_model.state_dict()


@pytest.fixture(scope="session")
def toy_embeddings():
    rng = np.random.default_rng(config.SEED)
    y = np.repeat([0, 1, 2], 30)
    X = rng.normal(size=(len(y), EMB_DIM)).astype(np.float32) + y[:, None] * 0.5
    return X, y


@pytest.fixture(scope="session")
def make_bundle(tmp_path_factory, backbone_state, toy_embeddings):
    """make_bundle(model_name, params=None) -> küçük, gerçek biçimde bir model paketinin yolu.

    Olasılıkları sabit bir paket için: make_bundle("dummy", {"strategy": "uniform"}) her
    sınıfa 1/3 verir (çekimser), {"strategy": "constant", "constant": 0} hep "healthy" der.
    """
    X, y = toy_embeddings
    cache = {}

    def _make(model_name: str = "logreg", params: dict | None = None):
        params = dict(params if params is not None else TINY_PARAMS[model_name])
        key = (model_name, json.dumps(params, sort_keys=True))
        if key not in cache:
            pipeline = build_model(model_name, dict(params), n_jobs=1)
            pipeline.fit(X, y, **group_fit_params(pipeline, np.arange(len(y)) // 2))
            path = tmp_path_factory.mktemp("bundles") / f"test_{model_name}.joblib"
            cache[key] = save_bundle(
                path, pipeline, model_name, params, purpose="test", trained_on="synthetic",
                n_samples=len(y), backbone_state=backbone_state,
            )
        return cache[key]

    return _make


@pytest.fixture
def jpeg_bytes():
    rng = np.random.default_rng(0)
    img = Image.fromarray(rng.integers(0, 255, (120, 160, 3), dtype=np.uint8))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


def encode_image(fmt: str, size: tuple[int, int] = (160, 120)) -> bytes:
    rng = np.random.default_rng(1)
    img = Image.fromarray(rng.integers(0, 255, (size[1], size[0], 3), dtype=np.uint8))
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


@pytest.fixture
def png_bytes():
    return encode_image("PNG")


@pytest.fixture
def invalid_uploads(jpeg_bytes):
    """Uçtan uca testte uygulamayı çökerten dosyalar: (dosya adı, bayt, beklenen neden)."""
    return {
        "text_as_jpg": ("leaf.jpg", "Bu bir fotoğraf değil, düz metin.\n".encode("utf-8"), "not_image"),
        "truncated_jpg": ("leaf.jpg", jpeg_bytes[: len(jpeg_bytes) // 2], "corrupt"),
        "empty": ("leaf.jpg", b"", "empty"),
    }


# --- Gizli repodaki GitHub Release'in taklidi ---------------------------------------
FAKE_GITHUB_TOKEN = "test-token-123"


@pytest.fixture
def fake_github(make_bundle, monkeypatch):
    """GitHub API'sini taklit eder: tag -> asset kimliği -> 302 ile başka host'taki depolamaya."""
    from zeytingoz import inference

    payload = make_bundle("logreg").read_bytes()
    seen = {"storage_auth": None, "calls": []}

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body=b"", headers=None):
            self.send_response(code)
            for k, v in (headers or {}).items():
                self.send_header(k, v)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            seen["calls"].append(self.path)
            authed = self.headers.get("Authorization") == f"Bearer {FAKE_GITHUB_TOKEN}"
            port = self.server.server_port
            if self.path == "/repos/o/r/releases/tags/model-dev":
                if not authed:
                    return self._send(404)
                assets = [{"name": "dev_m.joblib", "url": f"http://127.0.0.1:{port}/repos/o/r/releases/assets/7"}]
                return self._send(200, json.dumps({"assets": assets}).encode())
            if self.path == "/repos/o/r/releases/assets/7":
                if not authed or self.headers.get("Accept") != "application/octet-stream":
                    return self._send(404)
                # imzalı depolama adresine yönlendirme: farklı host adı (localhost)
                return self._send(302, headers={"Location": f"http://localhost:{port}/storage/dev_m.joblib"})
            if self.path == "/storage/dev_m.joblib":
                seen["storage_auth"] = self.headers.get("Authorization")
                return self._send(200, payload)
            return self._send(404)

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(inference, "GITHUB_API", f"http://127.0.0.1:{server.server_port}")
    yield types.SimpleNamespace(
        digest=hashlib.sha256(payload).hexdigest(), seen=seen, token=FAKE_GITHUB_TOKEN,
        url="https://github.com/o/r/releases/download/model-dev/dev_m.joblib",
    )
    server.shutdown()
    server.server_close()


# --- Script'ler ve geçici bölme ---------------------------------------------------
SCRIPTS_DIR = config.ROOT / "scripts"


def load_script(name: str):
    """scripts/<name>.py dosyasını modül olarak yükler (main(argv) çağrılabilsin diye)."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(f"script_{name}", SCRIPTS_DIR / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="session")
def dev_split_file(tmp_path_factory):
    """A9 koduyla üretilmiş geçici bölme (oturum başına bir kez)."""
    out = tmp_path_factory.mktemp("splits") / "dev_splits.csv"
    load_script("make_dev_split").main(["--out", str(out)])
    return out


@pytest.fixture(scope="session")
def evaluation_split_file(tmp_path_factory):
    """Script testlerinin geliştirme bölmesi, A9 holdout gruplarını tamamen dışarıda tutar."""
    X, y, index = load_embeddings()
    official = pd.read_csv(config.DEFAULT_SPLITS_PATH)
    reserved_md5 = official.loc[official["split"] == "test", "md5"]
    mask = index["md5"].isin(reserved_md5)
    assert mask.sum() == len(reserved_md5)
    assert not set(index.loc[mask, "group_id"]) & set(index.loc[~mask, "group_id"])
    split = load_script("make_splits").make_split(X[~mask], y[~mask], index.loc[~mask])
    reserved = index.loc[mask, ["md5"]].assign(split="reserved")
    path = tmp_path_factory.mktemp("evaluation_split") / "splits.csv"
    pd.concat([split, reserved]).to_csv(path, index=False)
    return path


@pytest.fixture(autouse=True)
def isolated_single_use_marker(tmp_path_factory, monkeypatch):
    """Hiçbir test gerçek tek kullanım işaretine (<git ortak dizini>/zeytingoz_holdout_used.json)
    dokunmasın: yanlışlıkla oluşursa gerçek holdout kalıcı olarak reddedilirdi. Yol geçici klasöre yönlenir."""
    from zeytingoz import holdout

    marker = tmp_path_factory.mktemp("git-common-dir") / holdout.SINGLE_USE_MARKER_NAME
    monkeypatch.setattr(holdout, "single_use_marker", lambda root=None: marker)
    return marker


@pytest.fixture
def dev_split(evaluation_split_file, tmp_path, monkeypatch):
    """Testi geçici bölmeyle ve geçici results/ klasörüyle çalıştırır (gerçek dosyalara dokunmaz)."""
    monkeypatch.setattr(config, "SPLITS_PATH", evaluation_split_file)
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(config, "MODELS_DIR", tmp_path / "models")
    return evaluation_split_file


# --- Dağılım dışı (OOD) dedektörü --------------------------------------------------
NEVER_OOD, ALWAYS_OOD = 2.0, 0.0  # kosinüs uzaklığı en fazla 2; skor > 0 her zaman


@pytest.fixture(scope="session")
def make_ood_detector(toy_embeddings):
    """make_ood_detector(threshold) -> küçük referansla gerçek OODDetector.

    Testlerdeki omurga rastgele olduğundan skorun kendisi anlamsızdır; davranışı eşik belirler:
    NEVER_OOD (2.0) hiçbir görüntüyü reddetmez, ALWAYS_OOD (0.0) hepsini reddeder.
    """
    from zeytingoz.ood import OODDetector

    X, _ = toy_embeddings
    return lambda threshold=NEVER_OOD: OODDetector(X, k=10, threshold=threshold)
