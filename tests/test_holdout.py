"""Holdout script'i: tek kullanım koruması, kuru çalıştırma ve çıktılar (geçici bölme, geçici klasör)."""
import json

import numpy as np
import pandas as pd
import pytest

from conftest import fake_search_scores, load_script
from zeytingoz import config, search
from zeytingoz.data import load_split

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


def test_run_writes_outputs_and_log(holdout, dev_split):
    report = holdout.main(ARGS)
    out_dir = config.output_dir("holdout")
    assert out_dir == config.RESULTS_DIR / "dev" / "holdout"  # geçici bölme -> results/dev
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

    log = pd.read_csv(config.output_dir("holdout_log.csv"))
    assert len(log) == 1 and log.loc[0, "model"] == "logreg" and len(str(log.loc[0, "git_commit"])) >= 7
    assert not log.loc[0, "forced"] and log.loc[0, "dev_split"]


def test_second_run_is_refused_then_forced(holdout, dev_split, capsys):
    holdout.main(ARGS)
    with pytest.raises(SystemExit, match="zaten kullanılmış"):
        holdout.main(ARGS)
    assert "daha önce 1 kez kullanıldı" in capsys.readouterr().out

    holdout.main(ARGS + ["--force"])
    log = pd.read_csv(config.output_dir("holdout_log.csv"))
    assert len(log) == 2 and bool(log.loc[1, "forced"])
    assert list(config.output_dir().glob("holdout_prev_*"))  # eski çıktılar silinmedi, kenara alındı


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
    out_dir = config.output_dir("holdout")
    pre = report["preregistered"]
    assert pre["bootstrap"] == {"unit": "group_id", "repeats": 30, "seed": 42, "level": 0.95, "method": "percentile"}
    expected = {"accuracy", "precision_macro", "recall_macro", "f1_macro", "precision_weighted", "recall_weighted",
                "f1_weighted", "roc_auc_ovr", "ece", "abstention_coverage", "abstention_accuracy_answered",
                "ood_false_reject_rate", *(f"specificity_{c}" for c in config.CLASSES)}
    assert set(pre["metrics"]) == expected
    assert pre["metrics"]["f1_macro"]["estimate"] == pytest.approx(report["metrics"]["f1_macro"])
    assert pre["metrics"]["roc_auc_ovr"]["estimate"] == pytest.approx(report["metrics"]["roc_auc_ovr"])

    ci = pd.read_csv(out_dir / "bootstrap_ci.csv").set_index("metric")
    assert set(ci.index) == expected and (ci["n_valid"] == 30).all()
    preds = pd.read_csv(out_dir / "test_predictions.csv")
    assert {"group_id", "answered", "ood_score", "is_ood"} <= set(preds.columns)
    t_abs, t_ood = pre["abstention_threshold"], pre["ood_threshold"]
    assert (preds["answered"] == (preds["confidence"] >= t_abs)).all()
    assert ci.loc["abstention_coverage", "estimate"] == pytest.approx(preds["answered"].mean())
    answered = preds[preds["answered"]]
    assert ci.loc["abstention_accuracy_answered", "estimate"] == pytest.approx((answered["y_true"] == answered["y_pred"]).mean())
    assert ci.loc["ood_false_reject_rate", "estimate"] == pytest.approx(preds["is_ood"].mean())
    assert (preds["is_ood"] == (preds["ood_score"] > t_ood)).all()

    log = pd.read_csv(config.output_dir("holdout_log.csv"))
    assert len(log) == 1 and log.loc[0, "status"] == "tamamlandı"


def test_crash_after_test_load_still_counts_as_use(holdout, dev_split, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("değerlendirme yarıda kaldı")

    original = H.bootstrap_report
    monkeypatch.setattr(H, "bootstrap_report", boom)
    with pytest.raises(RuntimeError):
        holdout.main(FINAL_ARGS)
    log = pd.read_csv(config.output_dir("holdout_log.csv"))
    assert len(log) == 1 and log.loc[0, "status"] == "başladı"
    assert not config.output_dir("holdout").exists()
    monkeypatch.setattr(H, "bootstrap_report", original)  # undo() dev_split yamalarını da geri alırdı
    with pytest.raises(SystemExit, match="zaten kullanılmış"):
        holdout.main(FINAL_ARGS)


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

    prereg_path = str(H.final_dir("preregistration.json"))
    holdout.main(FINAL_ARGS + ["--dry-run", "--preregistration", prereg_path])
    assert "Ön kayıtla uyumlu" in capsys.readouterr().out
    other = ["--model", "logreg", "--params", '{"C": 1.0, "class_weight": null}', "--no-bundle"]
    holdout.main(other + ["--dry-run", "--preregistration", prereg_path])
    assert "UYUŞMAZLIK" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="uyuşmazlık"):
        holdout.main(other + ["--preregistration", prereg_path])
    assert not config.output_dir("holdout_log.csv").exists()  # uyuşmazlıkta test hiç kullanılmadı

    report = holdout.main(FINAL_ARGS + ["--preregistration", prereg_path])
    assert report["preregistered"]["abstention_threshold"] == abstention["threshold"]
    assert report["preregistered"]["bootstrap"]["repeats"] == prereg["statistics"]["bootstrap"]["repeats"]
    assert report["preregistered"]["preregistration_sha256"] == H.content_sha256(prereg_path)
