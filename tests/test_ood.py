"""Dağılım dışı (OOD) koruması: skor, eşik dosyası, kalibrasyon ve değerlendirme."""
import json

import numpy as np
import pandas as pd
import pytest

from conftest import load_script
from zeytingoz import config, data, ood
from zeytingoz.ood import OODDetector


def _unit(rng, n, d=16):
    return ood.l2_normalize(rng.normal(size=(n, d)))


def test_l2_normalize_unit_rows_and_zero_safe():
    X = ood.l2_normalize(np.array([[3.0, 4.0], [0.0, 0.0]]))
    assert np.allclose(X[0], [0.6, 0.8]) and np.allclose(X[1], 0.0)


def test_score_is_mean_cosine_distance_to_k_nearest():
    rng = np.random.default_rng(0)
    ref, queries = _unit(rng, 50), rng.normal(size=(7, 16)) * 5  # sorgu normalize edilmemiş: ölçek önemsiz olmalı
    detector = OODDetector(ref * 3.0, k=10)
    dist = 1.0 - ood.l2_normalize(queries) @ ref.T
    expected = np.sort(dist, axis=1)[:, :10].mean(axis=1)
    assert np.allclose(detector.score(queries), expected, atol=1e-5)


def test_reference_point_scores_near_zero_and_far_point_high():
    rng = np.random.default_rng(1)
    ref = ood.l2_normalize(np.abs(rng.normal(size=(30, 16))))  # hepsi aynı orthant'ta: -ref hepsine uzak
    detector = OODDetector(ref, k=1, threshold=0.5)
    assert detector.score(ref[3])[0] == pytest.approx(0.0, abs=1e-5)
    assert detector.score(-ref[3])[0] > 1.0


def test_is_ood_is_strictly_above_threshold_and_check_is_json_ready():
    rng = np.random.default_rng(2)
    detector = OODDetector(_unit(rng, 20), k=5, threshold=0.3)
    assert detector.is_ood(np.array([0.29, 0.3, 0.31])).tolist() == [False, False, True]
    result = detector.check(rng.normal(size=16))
    assert set(result) == {"ood_score", "is_ood"}
    assert type(result["ood_score"]) is float and type(result["is_ood"]) is bool
    json.dumps(result)


def test_detector_rejects_bad_k_and_threshold():
    ref = _unit(np.random.default_rng(3), 5)
    with pytest.raises(ValueError, match="k="):
        OODDetector(ref, k=6)
    with pytest.raises(ValueError, match="Eşik"):
        OODDetector(ref, k=2, threshold=2.5)
    with pytest.raises(ValueError, match="calibrate_ood"):
        OODDetector(ref, k=2).is_ood(0.1)


def test_calibrate_threshold_is_val_percentile():
    rng = np.random.default_rng(4)
    ref, val = _unit(rng, 200), _unit(rng, 300)
    detector, scores = ood.calibrate(ref, val, k=10, percentile=99)
    assert detector.threshold == pytest.approx(np.percentile(scores, 99))
    assert np.mean(scores > detector.threshold) == pytest.approx(0.01, abs=0.005)


def test_check_disjoint_catches_shared_group_and_md5():
    train = pd.DataFrame({"md5": ["a", "b"], "group_id": [1, 2]})
    ood.check_disjoint(train, pd.DataFrame({"md5": ["c"], "group_id": [3]}))
    with pytest.raises(ValueError, match="group_id"):
        ood.check_disjoint(train, pd.DataFrame({"md5": ["c"], "group_id": [2]}))
    with pytest.raises(ValueError, match="md5"):
        ood.check_disjoint(train, pd.DataFrame({"md5": ["a"], "group_id": [9]}))


def test_real_split_val_groups_not_in_train():
    with data.forbid_splits("test"):
        _, _, train = data.load_split("train")
        _, _, val = data.load_split("val")
    ood.check_disjoint(train, val)


# --- Eşik dosyası ------------------------------------------------------------------
def _valid_info(**over):
    info = {"threshold": 0.3, "k": 10, "percentile": 99.0, "n_reference": 100,
            "created": "2026-12-14T00:00:00", "embeddings_sha256": "x" * 64, "dev_split": False}
    return {**info, **over}


@pytest.mark.parametrize("change, message", [
    ({"threshold": 0.0}, "eşik"),
    ({"threshold": 2.5}, "eşik"),
    ({"k": 0}, "tutarsız"),
    ({"n_reference": 5}, "tutarsız"),
    ({"dev_split": True}, "geçici bölme"),
])
def test_load_threshold_validates(tmp_path, change, message):
    path = tmp_path / "t.json"
    path.write_text(json.dumps(_valid_info(**change)), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        ood.load_threshold(path)


def test_load_threshold_missing_file_and_keys(tmp_path):
    with pytest.raises(FileNotFoundError, match="calibrate_ood"):
        ood.load_threshold(tmp_path / "yok.json")
    info = _valid_info()
    del info["embeddings_sha256"]
    (tmp_path / "t.json").write_text(json.dumps(info), encoding="utf-8")
    with pytest.raises(ValueError, match="embeddings_sha256"):
        ood.load_threshold(tmp_path / "t.json")


def test_committed_threshold_file_matches_current_data():
    """app/ood_threshold.json deploy'da okunur: embedding ve train bölmesiyle tutarlı olmalı."""
    info = ood.load_threshold(config.OOD_THRESHOLD_JSON)
    assert (info["k"], info["percentile"]) == (ood.K, ood.PERCENTILE)
    detector = OODDetector.from_threshold_file()
    assert detector.n_reference == info["n_reference"] and detector.threshold == info["threshold"]


def test_from_threshold_file_rejects_changed_embeddings(tmp_path):
    info = json.loads(config.OOD_THRESHOLD_JSON.read_text(encoding="utf-8"))
    path = tmp_path / "t.json"
    path.write_text(json.dumps({**info, "embeddings_sha256": "0" * 64}), encoding="utf-8")
    with pytest.raises(ValueError, match="sha256"):
        OODDetector.from_threshold_file(path)


# --- Script'ler ----------------------------------------------------------------------
def test_calibrate_script_never_requests_test_split(monkeypatch, tmp_path):
    requested = []
    real = data.load_split

    def spy(split, *a, **kw):
        requested.append(split)
        if split == "train":  # forbid_splits etkin olmalı
            with pytest.raises(PermissionError):
                real("test")
        return real(split, *a, **kw)

    monkeypatch.setattr(ood, "load_split", spy)
    script = load_script("calibrate_ood")
    monkeypatch.setattr(script, "load_split", spy)
    out = tmp_path / "ood_threshold.json"
    report = script.main(["--out", str(out)])
    assert requested == ["train", "val"]
    saved = ood.load_threshold(out)
    assert saved["threshold"] == report["threshold"]
    assert saved["embeddings_sha256"] == ood.file_sha256(config.embeddings_path())
    assert report["val_false_reject_rate"] <= 0.011


def test_ood_subset_from_filename_prefix():
    assert ood.ood_subset("bitki_01_Apple.jpg") == "Başka bitki yaprağı"
    assert ood.ood_subset("alt/telefon_02.jpg") == "Telefon (oda içi)"
    assert ood.ood_subset("NESNE_ski_coins.png") == "Nesne / sahne"
    assert ood.ood_subset("kedi.jpg") == ood.OTHER_SUBSET


def test_evaluate_rows_and_metrics():
    val = np.arange(1, 21) / 100.0  # 0,01 ... 0,20; %95 persentil 0,1905
    oods = np.array([0.8, 0.9, 0.25, 0.5, 0.19])
    subsets = ["Nesne / sahne", "Telefon (oda içi)", "Başka bitki yaprağı", "Başka bitki yaprağı",
               "Başka bitki yaprağı"]
    table = ood.evaluate(val, oods, subsets, threshold=0.3).set_index("subset")
    assert list(table.index) == ["Telefon (oda içi)", "Başka bitki yaprağı", "Nesne / sahne", "Toplam"]
    assert table.loc["Toplam", "n_ood"] == 5 and table.loc["Başka bitki yaprağı", "n_ood"] == 3
    assert table.loc["Toplam", "capture_rate"] == pytest.approx(3 / 5)
    assert table.loc["Başka bitki yaprağı", "capture_rate"] == pytest.approx(1 / 3)
    assert table.loc["Nesne / sahne", "auroc"] == pytest.approx(1.0)
    assert np.allclose(table["id_false_reject_rate"], 0.0)
    # yalnızca bilgi: eşik val'in 95. persentilinde olsaydı
    assert table["threshold_p95"].iloc[0] == pytest.approx(np.percentile(val, 95))
    assert np.allclose(table["id_false_reject_rate_p95"], 0.05)
    assert table.loc["Başka bitki yaprağı", "capture_rate_p95"] == pytest.approx(2 / 3)
    assert (table["threshold"] == 0.3).all()


def test_wood_table_counts_predicted_classes():
    script = load_script("evaluate_ood")
    preds = pd.DataFrame({
        "file": ["telefon_02.jpg", "telefon_03.jpg", "telefon_04.jpg", "bitki_01.jpg"],
        "subset": ["Telefon (oda içi)"] * 3 + ["Başka bitki yaprağı"],
        "pred_label": ["healthy", "peacock_spot", "healthy", "healthy"],
        "confidence": [0.9, 0.7, 0.8, 0.6], "is_ood": [True, True, False, True],
    })
    wood = script.wood_table(preds, ["telefon_02", "telefon_03"]).set_index("group")
    assert wood.loc["Ahşap yüzey", "n"] == 2 and wood.loc["Ahşap yüzey", "n_healthy"] == 1
    assert wood.loc["Ahşap yüzey", "share_healthy"] == pytest.approx(0.5)
    assert wood.loc["Diğer telefon", "n"] == 1  # bitki_ telefon grubuna girmez
    assert wood.loc["Ahşap yüzey", "mean_confidence"] == pytest.approx(0.8)


def test_evaluate_script_end_to_end(make_bundle, monkeypatch, tmp_path, jpeg_bytes):
    ood_dir = tmp_path / "ood"
    ood_dir.mkdir()
    (ood_dir / "SOURCES.md").write_text("kaynaklar", encoding="utf-8")
    for name in ["telefon_02.jpg", "telefon_07.jpg", "bitki_01.jpg", "nesne_kedi.jpg"]:
        (ood_dir / name).write_bytes(jpeg_bytes)
    (ood_dir / "nesne_bozuk.jpg").write_bytes(b"jpeg degil")
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path / "results")
    # Gerçek eşik dosyası ve referans; omurga rastgele (ağ yok), bu yüzden yalnızca akış ve biçim sınanır.
    out = load_script("evaluate_ood").main(["--ood-dir", str(ood_dir), "--model", str(make_bundle("logreg")),
                                            "--wood", "telefon_02"])
    table = out["eval"].set_index("subset")
    assert list(table.index) == ["Telefon (oda içi)", "Başka bitki yaprağı", "Nesne / sahne", "Toplam"]
    assert table.loc["Toplam", "n_ood"] == 4  # bozuk dosya atlandı, SOURCES.md görüntü değil
    preds = pd.read_csv(tmp_path / "results" / "ood_predictions.csv")
    assert {"file", "subset", "ood_score", "is_ood", "is_ood_p95", "pred_label", "confidence", "model"} <= set(preds)
    assert set(preds["pred_label"]) <= set(config.CLASSES)
    assert out["wood"].set_index("group").loc["Ahşap yüzey", "n"] == 1
    assert (tmp_path / "results" / "figures" / "ood_scores.png").exists()
    assert (tmp_path / "results" / "ood" / "ood_eval.csv").exists()
    assert (tmp_path / "results" / "ood" / "ood_wood.csv").exists()


def test_evaluate_script_exits_on_empty_dir(tmp_path):
    with pytest.raises(SystemExit, match="görüntü yok"):
        load_script("evaluate_ood").main(["--ood-dir", str(tmp_path)])
