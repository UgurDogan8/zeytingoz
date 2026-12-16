"""Holdout script'i: tek kullanım koruması, kuru çalıştırma ve çıktılar (geçici bölme, geçici klasör).

Resmî yol (tek kullanım işareti, --force yok) SENTETİK bölmeyle sınanır: official_synthetic fixture'ı
sentetik bölmeyi "resmî" sayar; gerçek A9 testi hiçbir testte yüklenmez, gerçek işaret dosyasına dokunulmaz.
"""
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from conftest import fake_search_scores, load_script
from zeytingoz import config, data, search
from zeytingoz.data import forbid_splits, load_embeddings, load_split
from zeytingoz.ood import OODDetector

ARGS = ["--model", "logreg", "--params", '{"C": 0.01}', "--no-bundle"]


@pytest.fixture
def holdout():
    return load_script("evaluate_holdout")


def test_dry_run_touches_nothing(holdout, dev_split, capsys):
    assert holdout.main(ARGS + ["--dry-run"]) is None
    out = capsys.readouterr().out
    split = pd.read_csv(dev_split)["split"].value_counts()
    assert "Kuru çalıştırma" in out and f"test: {split['test']} görüntü" in out
    assert f"Eğitim (train+val): {split['train'] + split['val']}" in out
    assert not config.output_dir().exists()  # ne klasör ne log


def test_run_writes_outputs_and_log(holdout, dev_split, isolated_single_use_marker):
    report = holdout.main(ARGS)
    out_dir = Path(report["output_dir"])
    assert report["mode"] == "deneme"
    assert out_dir.parent == config.RESULTS_DIR / "dev" / "holdout_trial"  # deneme -> results/dev, ayrı klasör
    for name in ("metrics.json", "confusion_matrix.png", "roc_curves.png", "test_predictions.csv"):
        assert (out_dir / name).exists(), name

    metrics = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
    assert set(metrics["per_class"]) == set(config.CLASSES)
    assert metrics["metrics"]["f1_macro"] == pytest.approx(report["metrics"]["f1_macro"])

    preds = pd.read_csv(out_dir / "test_predictions.csv")
    assert {"md5", "path", "y_true", "y_pred", "confidence"} <= set(preds.columns)
    assert all(f"proba_{c}" in preds for c in config.CLASSES)
    _, _, idx_te = load_split("test")
    _, _, idx_tr = load_split("train")
    _, _, idx_va = load_split("val")
    assert set(preds["md5"]) == set(idx_te["md5"])  # tahminler yalnızca test görüntüleri
    assert not set(preds["md5"]) & (set(idx_tr["md5"]) | set(idx_va["md5"]))
    official = pd.read_csv(config.DEFAULT_SPLITS_PATH)
    assert not set(preds["md5"]) & set(official.loc[official["split"] == "test", "md5"])

    log = pd.read_csv(config.output_dir("holdout_trial_log.csv"))
    assert len(log) == 1 and log.loc[0, "model"] == "logreg" and len(str(log.loc[0, "git_commit"])) >= 7
    assert log.loc[0, "mode"] == "deneme" and log.loc[0, "output_dir"] == str(out_dir)
    assert not config.output_dir("holdout_log.csv").exists() and not config.output_dir("holdout").exists()
    assert not isolated_single_use_marker.exists()  # deneme modu resmî işarete dokunmaz


def test_force_flag_is_gone(holdout, dev_split):
    with pytest.raises(SystemExit) as exc:
        holdout.main(ARGS + ["--force"])
    assert exc.value.code == 2  # argparse: tanınmayan argüman


def test_trial_runs_repeat_into_separate_folders(holdout, dev_split, capsys):
    first, second = holdout.main(ARGS), holdout.main(ARGS)
    assert first["output_dir"] != second["output_dir"]
    assert Path(first["output_dir"]).exists() and Path(second["output_dir"]).exists()  # hiçbiri üzerine yazılmadı
    log = pd.read_csv(config.output_dir("holdout_trial_log.csv"))
    assert list(log["status"]) == ["tamamlandı", "tamamlandı"] and set(log["mode"]) == {"deneme"}


def test_trial_refuses_split_that_touches_a9_test(holdout, tmp_path, monkeypatch):
    official = pd.read_csv(config.DEFAULT_SPLITS_PATH)
    touching = official.assign(split=official["split"].replace({"test": "val"}))  # A9 testi val'e düşmüş
    path = tmp_path / "touching.csv"
    touching.to_csv(path, index=False)
    monkeypatch.setattr(config, "SPLITS_PATH", path)
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path / "results")
    calls = spy_splits(holdout, monkeypatch)
    with pytest.raises(SystemExit, match="gerçek A9 testine dokunuyor"):
        holdout.main(ARGS + ["--dry-run"])
    assert calls == []  # hiçbir bölme yüklenmeden reddedildi


def test_from_results_refused_on_real_split(holdout, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "SPLITS_PATH", config.DEFAULT_SPLITS_PATH)
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path / "results")
    with pytest.raises(SystemExit, match="yalnızca geçici bölmede"):
        holdout.main(["--from-results", "--no-bundle"])


def test_from_results_picks_best_on_dev_split(holdout, dev_split, tmp_path, monkeypatch, capsys):
    results = tmp_path / "smoke"
    monkeypatch.setattr(search, "evaluate", lambda model, *a, **k: fake_search_scores(0.95 if model == "knn" else 0.9))
    y = np.repeat([0, 1, 2], 30)
    search.run_batch("grid", ["logreg", "knn"], [42], np.zeros((len(y), 3)), y, np.arange(len(y)) // 2,
                     out_dir=results / "grid", max_trials=1)
    holdout.main(["--from-results", "--results-dir", str(results), "--dry-run"])
    out = capsys.readouterr().out
    assert "(knn)" in out and "'n_neighbors': 1" in out


def test_requires_model_or_from_results(holdout, dev_split):
    with pytest.raises(SystemExit):
        holdout.main(["--no-bundle"])


# --- Ön kayıt, kuru çalıştırma ve ön kayıtlı metrikler -------------------------------------
from zeytingoz import holdout as H  # noqa: E402

FINAL_ARGS = ["--model", "logreg", "--params", '{"C": 0.03815823389432584, "class_weight": null}', "--no-bundle"]


@pytest.fixture
def fast_bootstrap(monkeypatch):
    monkeypatch.setattr(H, "BOOTSTRAP_REPEATS", 30)


def spy_splits(module, monkeypatch):
    """Script'in load_split çağrılarını kaydeder."""
    calls, original = [], module.load_split

    def spy(split, *a, **k):
        calls.append(split)
        return original(split, *a, **k)

    monkeypatch.setattr(module, "load_split", spy)
    return calls


def test_dry_run_never_loads_test_labels_or_predictions(holdout, dev_split, monkeypatch, capsys):
    calls = spy_splits(holdout, monkeypatch)
    fitted = []
    monkeypatch.setattr(holdout, "build_model", lambda *a, **k: fitted.append(a) or pytest.fail("model kuruldu"))
    assert holdout.main(FINAL_ARGS + ["--dry-run"]) is None
    assert calls == ["train", "val"] and not fitted
    out = capsys.readouterr().out
    assert "test sınıf dağılımı test yüklenmeden bilinmez" in out
    assert "Sabit eşikler: çekimser kalma" in out and "bootstrap 1000 tekrar (group_id, seed 42" in out


def test_heldout_members_reads_no_labels(holdout, dev_split):
    members = holdout.heldout_members()
    assert list(members.columns) == ["md5", "group_id"]
    split = pd.read_csv(dev_split)
    assert set(members["md5"]) == set(split.loc[split["split"] == "test", "md5"])


def test_run_reports_every_preregistered_metric(holdout, dev_split, fast_bootstrap):
    report = holdout.main(FINAL_ARGS)
    out_dir = Path(report["output_dir"])
    pre = report["preregistered"]
    assert pre["bootstrap"] == {"unit": "group_id", "repeats": 30, "seed": 42, "level": 0.95, "method": "percentile"}
    expected = {"accuracy", "precision_macro", "recall_macro", "f1_macro", "precision_weighted", "recall_weighted",
                "f1_weighted", "roc_auc_ovr", "ece", "abstention_coverage", "abstention_accuracy_answered",
                "ood_false_reject_rate", *(f"specificity_{c}" for c in config.CLASSES)}
    assert set(pre["metrics"]) == expected
    assert pre["metrics"]["f1_macro"]["estimate"] == pytest.approx(report["metrics"]["f1_macro"])
    assert pre["metrics"]["roc_auc_ovr"]["estimate"] == pytest.approx(report["metrics"]["roc_auc_ovr"])

    ci = pd.read_csv(out_dir / "bootstrap_ci.csv").set_index("metric")
    assert set(ci.index) == expected and (ci["n_valid"] == 30).all() and (ci["n_boot"] == 30).all()
    preds = pd.read_csv(out_dir / "test_predictions.csv")
    assert {"group_id", "answered", "ood_score", "is_ood"} <= set(preds.columns)
    t_abs, t_ood = pre["abstention_threshold"], pre["ood_threshold"]
    assert (preds["answered"] == (preds["confidence"] >= t_abs)).all()
    assert ci.loc["abstention_coverage", "estimate"] == pytest.approx(preds["answered"].mean())
    answered = preds[preds["answered"]]
    assert ci.loc["abstention_accuracy_answered", "estimate"] == pytest.approx((answered["y_true"] == answered["y_pred"]).mean())
    assert ci.loc["ood_false_reject_rate", "estimate"] == pytest.approx(preds["is_ood"].mean())
    assert (preds["is_ood"] == (preds["ood_score"] > t_ood)).all()

    log = pd.read_csv(config.output_dir("holdout_trial_log.csv"))
    assert len(log) == 1 and log.loc[0, "status"] == "tamamlandı"


# --- Resmî yol: tek kullanım işareti (sentetik bölme "resmî" sayılır) ------------------------
@pytest.fixture
def official_synthetic(holdout, evaluation_split_file, tmp_path, monkeypatch, isolated_single_use_marker):
    """Resmî akışı gerçek A9 testine dokunmadan sınar: sentetik bölme (A9 testi 'reserved') resmî bölme
    yerine geçer, ön kayıt güncel kod özetleriyle geçici klasöre kopyalanır, işaret geçici klasörde."""
    monkeypatch.setattr(config, "SPLITS_PATH", evaluation_split_file)
    monkeypatch.setattr(config, "DEFAULT_SPLITS_PATH", evaluation_split_file)
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(config, "MODELS_DIR", tmp_path / "models")
    # Gerçek OOD eşik dosyası A9 train'ine bağlı; burada aynı eşikle sentetik train referansı kullanılır.
    monkeypatch.setattr(holdout, "ood_detector", lambda dev, X_tr, threshold: OODDetector(X_tr, k=10, threshold=threshold))
    prereg = json.loads((config.ROOT / "results" / "final" / "preregistration.json").read_text(encoding="utf-8"))
    prereg["hashes"] = {**prereg["hashes"], **H.pinned_hashes()}
    prereg["statistics"]["bootstrap"]["repeats"] = 30  # hız için; ayarın ön kayıttan okunduğu ayrıca sınanır
    path = tmp_path / "preregistration.json"
    path.write_text(json.dumps(prereg), encoding="utf-8")
    assert not config.using_dev_split()
    return SimpleNamespace(marker=isolated_single_use_marker, args=FINAL_ARGS + ["--preregistration", str(path)])


def test_official_dry_run_is_compatible_and_claims_nothing(holdout, official_synthetic, capsys):
    assert holdout.main(official_synthetic.args + ["--dry-run"]) is None
    out = capsys.readouterr().out
    assert "RESMÎ holdout" in out and "Ön kayıtla uyumlu" in out
    assert f"Tek kullanım işareti: {official_synthetic.marker}" in out
    assert not official_synthetic.marker.exists() and not config.output_dir().exists()


def test_official_run_claims_marker_before_test_load_then_refuses_second_run(holdout, official_synthetic,
                                                                            monkeypatch, capsys):
    original, state_at_test_load = holdout.load_split, {}

    def spy(split, *a, **k):
        if split == "test":  # test yüklenirken işaret ve "başladı" satırı ZATEN yazılmış olmalı
            state_at_test_load["marker"] = official_synthetic.marker.exists()
            state_at_test_load["log"] = list(pd.read_csv(config.output_dir("holdout_log.csv"))["status"])
        return original(split, *a, **k)

    monkeypatch.setattr(holdout, "load_split", spy)
    report = holdout.main(official_synthetic.args)
    assert state_at_test_load == {"marker": True, "log": ["başladı"]}
    assert report["mode"] == "resmî" and report["output_dir"] == str(config.output_dir("holdout"))
    record = json.loads(official_synthetic.marker.read_text(encoding="utf-8"))
    assert record["model"] == "logreg" and record["timestamp"] == report["timestamp"]

    capsys.readouterr()
    with pytest.raises(SystemExit, match="zaten kullanılmış"):
        holdout.main(official_synthetic.args)
    log = pd.read_csv(config.output_dir("holdout_log.csv"))
    assert list(log["status"]) == ["tamamlandı"] and list(log["mode"]) == ["resmî"]


def test_marker_alone_blocks_official_run(holdout, official_synthetic, monkeypatch, capsys):
    """Başka bir worktree testi kullandıysa burada ne log ne çıktı klasörü vardır; yalnızca ortak işaret."""
    official_synthetic.marker.write_text("{}", encoding="utf-8")
    calls = spy_splits(holdout, monkeypatch)
    holdout.main(official_synthetic.args + ["--dry-run"])
    assert "daha önce KULLANILMIŞ" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="tek kullanım işareti var"):
        holdout.main(official_synthetic.args)
    assert "test" not in calls and not config.output_dir("holdout_log.csv").exists()


def test_lost_race_on_marker_stops_before_log_and_test(holdout, official_synthetic, monkeypatch):
    """İki çalıştırma denetimi aynı anda geçerse: işareti ikinci oluşturan O_EXCL'e takılır."""
    real_claim = H.claim_single_use

    def other_run_wins(marker, record):
        real_claim(marker, {"other": True})  # rakip çalıştırma bir an önce oluşturdu
        real_claim(marker, record)

    monkeypatch.setattr(H, "claim_single_use", other_run_wins)
    calls = spy_splits(holdout, monkeypatch)
    with pytest.raises(SystemExit, match="başka bir çalıştırma"):
        holdout.main(official_synthetic.args)
    assert "test" not in calls and not config.output_dir("holdout_log.csv").exists()
    assert json.loads(official_synthetic.marker.read_text(encoding="utf-8")) == {"other": True}


def test_crash_after_test_load_still_counts_as_use(holdout, official_synthetic, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("değerlendirme yarıda kaldı")

    original = H.bootstrap_report
    monkeypatch.setattr(H, "bootstrap_report", boom)
    with pytest.raises(RuntimeError):
        holdout.main(official_synthetic.args)
    log = pd.read_csv(config.output_dir("holdout_log.csv"))
    assert len(log) == 1 and log.loc[0, "status"] == "başladı"
    assert not config.output_dir("holdout").exists() and official_synthetic.marker.exists()
    monkeypatch.setattr(H, "bootstrap_report", original)
    with pytest.raises(SystemExit, match="zaten kullanılmış"):
        holdout.main(official_synthetic.args)


def test_claim_single_use_is_exclusive(tmp_path):
    marker = tmp_path / H.SINGLE_USE_MARKER_NAME
    H.claim_single_use(marker, {"run": 1})
    with pytest.raises(FileExistsError):
        H.claim_single_use(marker, {"run": 2})
    assert json.loads(marker.read_text(encoding="utf-8")) == {"run": 1}  # ilk kayıt bozulmadı


REAL_SINGLE_USE_MARKER = H.single_use_marker  # autouse fixture testlerde bunu geçici yola yönlendirir


def test_marker_lives_in_git_common_dir_shared_by_worktrees(tmp_path):
    def git(*args, cwd):
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args], cwd=cwd,
                       check=True, capture_output=True)

    main, linked = tmp_path / "main", tmp_path / "linked"
    main.mkdir()
    git("init", "-q", cwd=main)
    git("commit", "-q", "--allow-empty", "-m", "ilk", cwd=main)
    git("worktree", "add", "-q", str(linked), cwd=main)
    marker = REAL_SINGLE_USE_MARKER(main)
    assert marker == REAL_SINGLE_USE_MARKER(linked)  # iki worktree aynı işareti görür
    assert marker.parent == (main / ".git").resolve() and marker.name == H.SINGLE_USE_MARKER_NAME
    assert REAL_SINGLE_USE_MARKER(config.ROOT).parent == H.git_common_dir(config.ROOT)


# --- Test verisi belleğe girmez (değişiklik 1, madde 1) ---------------------------------------
def record_data_reads(monkeypatch):
    """data modülünün embedding dosyasından eriştiği satırları ve etiketli index satırlarını kaydeder."""
    seen = {"mmap_modes": [], "rows": set(), "labelled_md5": set()}
    real_load, real_read_csv = np.load, pd.read_csv

    class RowRecorder:
        def __init__(self, array):
            self.array = array

        def __len__(self):
            return len(self.array)

        def __getitem__(self, key):
            seen["rows"].update(np.arange(len(self.array))[key].ravel().tolist())
            return self.array[key]

    def load(path, *a, **k):
        array = real_load(path, *a, **k)
        if Path(path) == config.embeddings_path():
            seen["mmap_modes"].append(k.get("mmap_mode"))
            return RowRecorder(array)
        return array

    def read_csv(*a, **k):
        df = real_read_csv(*a, **k)
        if "md5" in df.columns and {"path", "label", "label_id"} & set(df.columns):
            seen["labelled_md5"].update(df["md5"])
        return df

    monkeypatch.setattr(data.np, "load", load)
    monkeypatch.setattr(data.pd, "read_csv", read_csv)
    return seen


@pytest.mark.parametrize("mode", ["deneme", "resmî"])
def test_dry_run_never_touches_test_rows(holdout, mode, request, monkeypatch):
    if mode == "deneme":
        request.getfixturevalue("dev_split")
        args = FINAL_ARGS
    else:
        args = request.getfixturevalue("official_synthetic").args
    md5 = pd.read_csv(config.embeddings_index_path(), usecols=["md5"])["md5"]
    split = pd.read_csv(config.SPLITS_PATH)
    allowed_md5 = set(split.loc[split["split"].isin(["train", "val"]), "md5"])  # sentetik test ve A9 testi hariç
    allowed_rows = set(np.flatnonzero(md5.isin(allowed_md5)))

    seen = record_data_reads(monkeypatch)
    assert holdout.main(args + ["--dry-run"]) is None
    assert seen["mmap_modes"] and set(seen["mmap_modes"]) == {"r"}  # dosya hiç bütün olarak okunmadı
    assert seen["rows"] and seen["rows"] <= allowed_rows
    assert seen["labelled_md5"] and seen["labelled_md5"] <= allowed_md5

    load_split("test")  # kontrol: test yüklenseydi kaydedici yakalardı
    assert not seen["rows"] <= allowed_rows and not seen["labelled_md5"] <= allowed_md5


def test_load_split_matches_full_load(dev_split):
    X_all, y_all, index_all = load_embeddings()
    split = pd.read_csv(dev_split).set_index("md5")["split"]
    for name in ("train", "val", "test"):
        X, y, index = load_split(name)
        mask = (index_all["md5"].map(split) == name).to_numpy()
        assert np.array_equal(X, X_all[mask]) and np.array_equal(y, y_all[mask])
        expected = index_all[mask].reset_index(drop=True).assign(split=name)
        pd.testing.assert_frame_equal(index, expected)
        assert not isinstance(X, np.memmap) and X.flags.owndata  # kopya; dosya eşlemesi açık kalmaz


def test_full_embedding_load_is_refused_inside_forbid_splits():
    with forbid_splits("test"), pytest.raises(PermissionError, match="tüm embedding'ler"):
        load_embeddings()


def test_real_split_requires_preregistration(holdout, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "SPLITS_PATH", config.DEFAULT_SPLITS_PATH)
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path / "results")
    with pytest.raises(SystemExit, match="Ön kayıt yok"):
        holdout.main(FINAL_ARGS + ["--dry-run", "--preregistration", str(tmp_path / "yok.json")])


def test_preregistration_pipeline_on_dev_split(holdout, dev_split, fast_bootstrap, monkeypatch, capsys):
    select = load_script("select_abstention_threshold")
    calls = spy_splits(select, monkeypatch)
    abstention = select.main([])
    assert calls == ["train", "val"]  # test bu adımda hiç yüklenmez
    assert abstention["threshold"] in H.ABSTENTION_THRESHOLDS and abstention["val_accuracy_answered"] >= 0.97
    curve = pd.read_csv(H.final_dir("abstention_curve_val.csv"))
    ok = curve[curve["accuracy"] >= 0.97]
    assert abstention["threshold"] == pytest.approx(ok["threshold"].min())  # kuralı sağlayan EN DÜŞÜK eşik
    assert config.output_dir("figures", "final_coverage_accuracy.png").exists()

    writer = load_script("write_preregistration")
    with pytest.raises(ValueError, match="gerçek bölmeyle"):
        writer.main([])  # geçici bölmenin eşiği ön kayda giremez
    path = H.final_dir("abstention_threshold.json")
    path.write_text(json.dumps({**abstention, "dev_split": False}), encoding="utf-8")
    prereg = writer.main([])
    assert prereg["thresholds"]["abstention"]["threshold"] == abstention["threshold"]
    assert prereg["final_model"]["pipeline"]["classifier_params"]["C"] == 0.03815823389432584
    with pytest.raises(SystemExit, match="zaten var"):
        writer.main([])
    with pytest.raises(SystemExit) as exc:
        writer.main(["--force"])  # --force yok; üzerine yazmanın tek yolu belgelenmiş değişiklik
    assert exc.value.code == 2
    before = H.content_sha256(H.final_dir("preregistration.json"))
    with pytest.raises(SystemExit, match="değişmemesi gereken alanlara") as exc:
        writer.main(["--amend", "078b677"])  # geçici bölmenin eşikleri/eğitim sayıları gerçek ön kayıttan farklı
    assert "thresholds" in str(exc.value) and "training" in str(exc.value)
    assert H.content_sha256(H.final_dir("preregistration.json")) == before  # reddedilen değişiklik yazılmadı

    prereg_path = str(H.final_dir("preregistration.json"))
    holdout.main(FINAL_ARGS + ["--dry-run", "--preregistration", prereg_path])
    assert "Ön kayıtla uyumlu" in capsys.readouterr().out
    other = ["--model", "logreg", "--params", '{"C": 1.0, "class_weight": null}', "--no-bundle"]
    holdout.main(other + ["--dry-run", "--preregistration", prereg_path])
    assert "UYUŞMAZLIK" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="uyuşmazlık"):
        holdout.main(other + ["--preregistration", prereg_path])
    assert not config.output_dir("holdout_trial_log.csv").exists()  # uyuşmazlıkta test hiç kullanılmadı

    report = holdout.main(FINAL_ARGS + ["--preregistration", prereg_path])
    assert report["preregistered"]["abstention_threshold"] == abstention["threshold"]
    assert report["preregistered"]["bootstrap"]["repeats"] == prereg["statistics"]["bootstrap"]["repeats"]
    assert report["preregistered"]["preregistration_sha256"] == H.content_sha256(prereg_path)
