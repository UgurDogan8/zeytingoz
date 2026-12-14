"""Fine-tune, val karşılaştırması ve fine-tune holdout yolu (geçici bölme, CPU, ImageNet ağırlıkları olmadan)."""
import json

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from conftest import load_script
from zeytingoz import config
from zeytingoz import finetune as ft
from zeytingoz.features import preprocess

needs_raw = pytest.mark.skipif(not config.RAW_DIR.exists(), reason="data/raw yok (ham görüntüler indirilmemiş)")
FAST = ["--subset", "6", "--epochs", "2", "--no-pretrained", "--device", "cpu", "--batch-size", "3", "--num-workers", "0"]


# --- Model ve dönüşümler -------------------------------------------------------------
def test_only_last_blocks_and_head_are_trainable():
    model = ft.build_model(pretrained=False, unfreeze_blocks=2)
    trainable = {n.split(".")[0] + ("." + n.split(".")[1] if n.startswith("blocks") else "")
                 for n, p in model.named_parameters() if p.requires_grad}
    assert trainable == {"blocks.5", "blocks.6", "conv_head", "bn2", "classifier"}
    assert model.classifier.out_features == len(config.CLASSES)
    assert not any(p.requires_grad for p in model.conv_stem.parameters())


def test_augmentation_only_in_training():
    names = lambda tf: [type(t).__name__ for t in tf.transforms]  # noqa: E731
    assert {"RandomHorizontalFlip", "RandomVerticalFlip", "RandomRotation", "ColorJitter"} <= set(names(ft.train_transform()))
    assert not {"RandomHorizontalFlip", "RandomRotation", "ColorJitter"} & set(names(ft.eval_transform()))
    img = Image.fromarray(np.random.default_rng(0).integers(0, 255, (60, 80, 3), dtype=np.uint8))
    assert torch.equal(ft.eval_transform()(img), preprocess(img))  # val = embedding'le aynı ön işleme


def test_balanced_subset_keeps_columns_and_balances():
    idx = pd.DataFrame({"label_id": np.repeat([0, 1, 2], 10), "path": [f"p{i}" for i in range(30)]})
    sub = ft.balanced_subset(idx, 6, seed=42)
    assert list(sub.columns) == ["label_id", "path"] and sub["label_id"].value_counts().tolist() == [2, 2, 2]


# --- Script'ler ---------------------------------------------------------------------
@needs_raw
def test_finetune_seeds_refit_compare_and_holdout(dev_split, monkeypatch, capsys):
    script = load_script("finetune")
    requested = []
    real = ft.load_split

    def spy(split, *a, **k):
        requested.append(split)
        with pytest.raises(PermissionError):  # her okumada test yasak
            real("test")
        return real(split, *a, **k)

    monkeypatch.setattr(ft, "load_split", spy)
    seen_es = []
    real_train = ft.train
    monkeypatch.setattr(ft, "train", lambda m, tl, el, y_es, *a, **k: seen_es.append(
        (set(tl.dataset.paths), None if el is None else set(el.dataset.paths))) or real_train(m, tl, el, y_es, *a, **k))

    reports = script.main(FAST + ["--seeds", "42", "43", "--run-name", "t"])
    assert set(requested) == {"train", "val"}  # test bölmesi hiç yüklenmedi
    assert [r["seed"] for r in reports] == [42, 43]
    # erken durdurma kümesi train'den gelir, val yolları eğitime/erken durdurmaya hiç girmez
    val_paths = set(ft.load_index("val")["path"])
    train_paths = set(ft.load_index("train")["path"])
    for fit_paths, es_paths in seen_es:
        assert es_paths and es_paths <= train_paths and fit_paths <= train_paths
        assert not (fit_paths | es_paths) & val_paths and not fit_paths & es_paths
    run_dir = config.output_dir("finetune", "t")
    for seed in (42, 43):
        d = run_dir / f"seed{seed}"
        hist = pd.read_csv(d / "history.csv")
        assert {"train_loss", "inner_loss", "inner_f1_macro"} <= set(hist.columns)
        assert not {"val_loss", "val_f1_macro"} & set(hist.columns)  # val epoch'larda ölçülmez
        vm = json.loads((d / "val_metrics.json").read_text(encoding="utf-8"))
        assert 1 <= vm["best_epoch"] <= 2 and "f1_macro" in vm["metrics"]
        assert vm["n_inner"] >= 1 and "iç doğrulama" in vm["early_stopping"]
        assert (config.MODELS_DIR / "dev_finetune" / f"t_seed{seed}.pt").exists()

    # train+val yeniden eğitim: epoch = en iyi epoch'ların medyanı (yukarı)
    best = [r["best_epoch"] for r in reports]
    path = script.main(["--refit-trainval", "--from-run", "t", "--device", "cpu", "--num-workers", "0"])
    model, meta = ft.load_checkpoint(path)
    assert meta["refit"] and meta["epochs"] == int(np.ceil(np.median(best))) and meta["best_epochs"] == best
    assert "test" not in requested
    assert len(seen_es) == 3 and seen_es[-1][1] is None  # refit: erken durdurma kümesi yok (train+val, sabit epoch)

    # aynı val'de karşılaştırma; test yüklenmez
    cmp = load_script("compare_on_val")
    cmp_requested = []
    cmp_real = cmp.load_split
    monkeypatch.setattr(cmp, "load_split", lambda s, *a, **k: cmp_requested.append(s) or cmp_real(s, *a, **k))
    table = cmp.main(["--frozen", "logreg", '{"C": 0.01}', "--runs", "t", "--seeds", "42", "43",
                      "--timing-images", "2", "--warmup", "1"])
    assert cmp_requested == ["train", "val"]
    assert list(table["approach"]) == ["Dondurulmuş", "Fine-tune"] and (table["n_seeds"] == 2).all()
    assert (table["infer_ms_per_image_mean"] > 0).all() and (table["train_seconds_mean"] > 0).all()
    for cls in config.CLASSES:  # sınıf bazlı duyarlılık ve özgüllük her satırda
        assert table[[f"recall_{cls}_mean", f"specificity_{cls}_mean"]].notna().all().all()
    out = config.output_dir("model_selection")
    assert (out / "val_comparison.md").exists() and (out / "val_comparison_per_seed.csv").exists()

    # holdout: aynı tek kullanım koruması (fine-tune için istisna yok)
    holdout = load_script("evaluate_holdout")
    real_h = holdout.load_split

    def small_test(split, *a, **k):  # testte CPU süresi için test bölmesinden 6 görüntü
        X, y, idx = real_h(split, *a, **k)
        if split == "test":
            keep = ft.balanced_subset(idx, 6, 42).index.to_numpy()
            return X[keep], y[keep], idx.loc[keep].reset_index(drop=True)
        return X, y, idx

    monkeypatch.setattr(holdout, "load_split", small_test)
    report = holdout.main(["--finetuned", str(path)])
    assert report["model"] == "finetune_effb0" and report["calibration"] == "none (softmax)"
    assert (config.output_dir("holdout") / "test_predictions.csv").exists()
    with pytest.raises(SystemExit, match="zaten kullanılmış"):
        holdout.main(["--finetuned", str(path)])  # ikinci kez: korumaya takılır
    log = pd.read_csv(config.output_dir("holdout_log.csv"))
    assert list(log["model"]) == ["finetune_effb0"]


@needs_raw
def test_holdout_rejects_weights_from_another_split(dev_split, tmp_path, monkeypatch):
    model = ft.build_model(pretrained=False)
    path = ft.save_checkpoint(tmp_path / "w.pt", model, {"refit": True, "split_md5": "baska-bolme",
                                                         "unfreeze_blocks": 2})
    with pytest.raises(SystemExit, match="başka bir bölme"):
        load_script("evaluate_holdout").main(["--finetuned", str(path), "--dry-run"])


def test_holdout_finetuned_excludes_model_args(dev_split, tmp_path):
    with pytest.raises(SystemExit):
        load_script("evaluate_holdout").main(["--finetuned", str(tmp_path / "w.pt"), "--model", "logreg"])


# --- İç doğrulama ve ham yol kontrolü -------------------------------------------------
def _index(n_groups=40, per_group=2):
    rows = [{"md5": f"m{g}_{k}", "path": f"p{g}_{k}.jpg", "label_id": g % 3, "group_id": g}
            for g in range(n_groups) for k in range(per_group)]
    return pd.DataFrame(rows)


def test_inner_split_is_grouped_stratified_deterministic_and_about_15_percent():
    idx = _index()
    fit, es = ft.inner_split(idx)
    assert not set(fit["group_id"]) & set(es["group_id"])
    assert len(fit) + len(es) == len(idx) and 0.10 <= len(es) / len(idx) <= 0.20
    assert set(es["label_id"]) == {0, 1, 2}
    fit2, es2 = ft.inner_split(idx)
    assert es["md5"].tolist() == es2["md5"].tolist()  # seed sabit


def test_inner_split_small_subset_and_too_few_groups():
    fit, es = ft.inner_split(_index(n_groups=4, per_group=1))  # sınıf başına en fazla 2 -> 2 kat
    assert len(es) >= 1 and len(fit) >= 1 and len(fit) + len(es) == 4
    with pytest.raises(ValueError, match="en az 2 grup"):
        ft.inner_split(_index(n_groups=1))


def test_missing_raw_paths_is_case_sensitive_on_every_os(tmp_path):
    (tmp_path / "Train1" / "Healthy").mkdir(parents=True)
    (tmp_path / "Train1" / "Healthy" / "A1.jpg").write_bytes(b"x")
    paths = ["Train1/Healthy/A1.jpg", "train1/Healthy/A1.jpg", "Train1/healthy/A1.jpg",
             "Train1/Healthy/a1.jpg", "Train1/Healthy/yok.jpg", "Yok/x.jpg"]
    assert ft.missing_raw_paths(paths, tmp_path) == paths[1:]


def test_load_index_forbids_test_even_when_called_directly():
    from zeytingoz import data

    real = data.load_split
    calls = []

    def spy(split, *a, **k):
        calls.append(split)
        if split == "train":
            with pytest.raises(PermissionError):
                real("test")
        return real(split, *a, **k)

    import zeytingoz.finetune as module
    original = module.load_split
    module.load_split = spy
    try:
        assert len(ft.load_index("train")) > 0
        with pytest.raises(PermissionError):
            ft.load_index("test")
    finally:
        module.load_split = original
    assert calls[0] == "train"
