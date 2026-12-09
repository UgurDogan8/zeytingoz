"""select_app_examples.py: geçici bölmede, sentetik ham görüntülerle (ham veri ve app/examples/ kullanılmaz)."""
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from conftest import load_script
from zeytingoz import config
from zeytingoz.data import load_split

WHITE, WOOD, GRAY = (242, 242, 238), (160, 110, 60), (150, 150, 140)  # gri: koyu ve soluk -> "diğer"
LEAF = (60, 130, 40)


@pytest.fixture
def sel():
    return load_script("select_app_examples")


def _image(path: Path, background):
    arr = np.full((48, 64, 3), background, dtype=np.uint8)
    arr[10:38, 14:50] = LEAF  # ortadaki yaprak kenar çerçevesine taşmaz
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(path, quality=95)


@pytest.fixture
def raw(sel, dev_split, tmp_path, monkeypatch):
    """make(scenario): test bölmesindeki her görüntüyü scenario(sınıf, md5'e göre sıra) rengiyle yazar."""
    raw_dir = tmp_path / "raw"
    _, _, idx = load_split("test")
    by_path = {raw_dir / p: m for p, m in zip(idx["path"], idx["md5"])}
    real_md5 = sel.file_md5
    # Sentetik dosyaların md5'i index'tekiyle aynı olamaz; doğrulama index md5'ine yönlendirilir.
    monkeypatch.setattr(sel, "file_md5", lambda p: by_path.get(Path(p)) or real_md5(p))

    def make(scenario):
        for cls, group in idx.sort_values("md5").groupby("label"):
            for rank, path in enumerate(group["path"]):
                _image(raw_dir / path, scenario(cls, rank))
        return raw_dir, idx

    return make


def default_scenario(cls, rank):
    if cls == "healthy":
        return WHITE if rank < 2 else WOOD  # yalnızca iki beyaz aday
    if cls == "aculus_olearius":
        return GRAY                         # beyaz yok -> "diğer"e düşülür
    return WHITE


def test_classify_background():
    sel = load_script("select_app_examples")
    assert sel.classify_background(30, 0.50, 0.60) == "wood"
    assert sel.classify_background(200, 0.03, 0.80) == "white"
    assert sel.classify_background(87, 0.13, 0.60) == "other"  # gölgeli gri zemin kümesi
    assert sel.classify_background(30, 0.05, 0.60) == "other"  # soluk: ton önemsiz


def test_border_ignores_leaf_in_center(sel, tmp_path):
    _image(tmp_path / "a.jpg", WHITE)
    _image(tmp_path / "b.jpg", WOOD)
    assert sel.classify_background(**sel.border_stats(tmp_path / "a.jpg")) == "white"
    stats = sel.border_stats(tmp_path / "b.jpg")
    assert sel.classify_background(**stats) == "wood" and 20 < stats["hue"] < 40


def test_selects_one_per_class_from_test_never_wood(sel, raw):
    raw_dir, idx = raw(default_scenario)
    report = sel.main(["--raw-dir", str(raw_dir)])
    out_dir = config.output_dir("app_examples")  # geçici bölmede varsayılan
    assert out_dir == config.RESULTS_DIR / "dev" / "app_examples"

    ex = report["examples"]
    assert set(ex) == set(config.CLASSES)
    healthy_white = set(idx[idx["label"] == "healthy"].sort_values("md5")["md5"][:2])
    assert ex["healthy"]["md5"] in healthy_white and ex["healthy"]["background"] == "white"
    assert ex["aculus_olearius"]["background"] == "other" and ex["aculus_olearius"]["fallback"]
    assert ex["peacock_spot"]["background"] == "white" and not ex["peacock_spot"]["fallback"]
    assert set(e["md5"] for e in ex.values()) <= set(idx["md5"])  # hepsi test bölmesinden

    saved = json.loads((out_dir / "selection.json").read_text(encoding="utf-8"))
    assert saved["examples"] == ex and saved["dev_split"] is True and "ahşap zemin hiç seçilmez" in saved["rule"]
    assert saved["background_counts"]["healthy"]["white"] == 2
    for cls, e in ex.items():  # ham dosyanın birebir kopyası, uygulamanın beklediği adla
        assert (out_dir / f"{cls}.jpg").read_bytes() == (raw_dir / e["path"]).read_bytes()

    again = sel.main(["--raw-dir", str(raw_dir)])
    assert {c: e["md5"] for c, e in again["examples"].items()} == {c: e["md5"] for c, e in ex.items()}  # deterministik


def test_exclude_skips_a_choice(sel, raw):
    raw_dir, _ = raw(default_scenario)
    first = sel.main(["--raw-dir", str(raw_dir)])["examples"]["healthy"]["md5"]
    report = sel.main(["--raw-dir", str(raw_dir), "--exclude", first])
    assert report["examples"]["healthy"]["md5"] != first
    assert report["examples"]["healthy"]["background"] == "white"  # diğer beyaz aday
    assert report["excluded"] == [first]


def test_class_with_only_wood_fails_and_writes_nothing(sel, raw):
    raw_dir, _ = raw(lambda cls, rank: WOOD if cls == "healthy" else WHITE)
    with pytest.raises(SystemExit, match="healthy: beyaz ya da diğer zeminli aday yok"):
        sel.main(["--raw-dir", str(raw_dir)])
    assert not config.output_dir("app_examples").exists()


def test_dev_split_refuses_app_examples(sel, raw):
    raw_dir, _ = raw(default_scenario)
    app_examples = config.ROOT / "app" / "examples"
    before = {p.name: p.stat().st_mtime_ns for p in app_examples.iterdir()}
    for target in (app_examples, app_examples / "alt"):
        with pytest.raises(SystemExit, match="Geçici bölmeyle app/examples/'a yazılmaz"):
            sel.main(["--raw-dir", str(raw_dir), "--out-dir", str(target)])
    assert {p.name: p.stat().st_mtime_ns for p in app_examples.iterdir()} == before
