"""Dummy baseline ve örnek görüntü ızgarası script'leri."""
import numpy as np
import pandas as pd
import pytest
from PIL import Image

from conftest import load_script
from zeytingoz import config, data
from zeytingoz.metrics import METRIC_NAMES


def test_summarize_seeds_pools_fold_variance():
    script = load_script("dummy_baseline")
    rows = [{**{f"{m}_mean": mean for m in METRIC_NAMES}, **{f"{m}_std": 0.1 for m in METRIC_NAMES},
             "fit_seconds": 1.0, "wall_seconds": 2.0} for mean in (0.3, 0.5)]
    out = script.summarize_seeds(rows)
    assert out["f1_macro_mean"] == pytest.approx(0.4)
    # kat içi varyans 0,01 + seed'ler arası varyans 0,01 -> std sqrt(0,02)
    assert out["f1_macro_std"] == pytest.approx(np.sqrt(0.02))
    assert out["wall_seconds"] == pytest.approx(4.0)


def test_dummy_baseline_uses_only_train_and_hpo_folds(monkeypatch, tmp_path):
    script = load_script("dummy_baseline")
    requested = []
    real = data.load_split

    def spy(split, *a, **kw):
        requested.append(split)
        for forbidden in ("val", "test"):
            with pytest.raises(PermissionError):
                real(forbidden)
        return real(split, *a, **kw)

    monkeypatch.setattr(script, "load_split", spy)
    out = tmp_path / "dummy.csv"
    table = script.main(["--out", str(out)])
    assert requested == ["train"]
    assert list(table["seed"].astype(str)) == ["42", "42", "43", "44", "45", "46", "özet"]
    assert pd.read_csv(out).shape[0] == 7
    most = table[table["strategy"] == "most_frequent"].iloc[0]
    _, y, _ = data.load_split("train")
    assert most["accuracy_mean"] == pytest.approx(np.bincount(y).max() / len(y), abs=0.01)
    assert most["roc_auc_ovr_mean"] == pytest.approx(0.5)
    assert (table["n_splits"] == 5).all() and (table["cv_seed"] == config.SEED).all()


def _fake_index(n_per_class=12, group_size=2):
    rows = []
    for c, cls in enumerate(config.CLASSES):
        for i in range(n_per_class):
            rows.append({"md5": f"{cls}{i}", "path": f"{cls}/{i}.jpg", "label": cls,
                         "group_id": c * 100 + i // group_size})
    return pd.DataFrame(rows)


def test_select_samples_distinct_groups_and_deterministic():
    script = load_script("sample_grid")
    index = _fake_index()
    a, b = script.select_samples(index, per_class=6), script.select_samples(index, per_class=6)
    pd.testing.assert_frame_equal(a, b)  # seed 42 -> aynı seçim
    assert a.groupby("label")["group_id"].nunique().to_dict() == {c: 6 for c in config.CLASSES}
    assert len(a) == 18
    with pytest.raises(ValueError, match="farklı grup"):
        script.select_samples(index, per_class=7)  # sınıf başına yalnızca 6 grup


def test_plot_grid_writes_300_dpi_png_with_exif_rotation(tmp_path, monkeypatch):
    script = load_script("sample_grid")
    monkeypatch.setattr(script, "PER_CLASS", 2)
    index = _fake_index(n_per_class=2, group_size=1)
    for p in index["path"]:
        (tmp_path / p).parent.mkdir(parents=True, exist_ok=True)
        img = Image.new("RGB", (80, 60), (40, 120, 40))
        exif = img.getexif()
        exif[0x0112] = 6  # 90° döndürülmesi gereken telefon fotoğrafı
        img.save(tmp_path / p, exif=exif)
    seen = []
    real_load = script.load_image
    monkeypatch.setattr(script, "load_image", lambda p: seen.append(real_load(p).size) or real_load(p))
    out = script.plot_grid(script.select_samples(index, per_class=2), tmp_path, tmp_path / "grid.png")
    assert seen and all(size == (60, 80) for size in seen)  # EXIF uygulandı, kırpılmadı
    with Image.open(out) as im:
        assert round(im.info["dpi"][0]) == 300
