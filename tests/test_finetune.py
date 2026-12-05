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
    real = script.load_split
    monkeypatch.setattr(script, "load_split", lambda s, *a, **k: requested.append(s) or real(s, *a, **k))

    reports = script.main(FAST + ["--seeds", "42", "43", "--run-name", "t"])
    assert "test" not in requested  # test bölmesi hiç yüklenmedi
    assert [r["seed"] for r in reports] == [42, 43]
    run_dir = config.output_dir("finetune", "t")
    for seed in (42, 43):
        d = run_dir / f"seed{seed}"
        hist = pd.read_csv(d / "history.csv")
        assert {"train_loss", "val_loss", "val_f1_macro"} <= set(hist.columns)
        vm = json.loads((d / "val_metrics.json").read_text(encoding="utf-8"))
        assert 1 <= vm["best_epoch"] <= 2 and "f1_macro" in vm["metrics"]
        assert (config.MODELS_DIR / "dev_finetune" / f"t_seed{seed}.pt").exists()

    # train+val yeniden eğitim: epoch = en iyi epoch'ların medyanı (yukarı)
    best = [r["best_epoch"] for r in reports]
    path = script.main(["--refit-trainval", "--from-run", "t", "--device", "cpu", "--num-workers", "0"])
    model, meta = ft.load_checkpoint(path)
    assert meta["refit"] and meta["epochs"] == int(np.ceil(np.median(best))) and meta["best_epochs"] == best
    assert "test" not in requested

    # aynı val'de karşılaştırma; test yüklenmez
    cmp = load_script("compare_on_val")
    cmp_requested = []
    cmp_real = cmp.load_split
    monkeypatch.setattr(cmp, "load_split", lambda s, *a, **k: cmp_requested.append(s) or cmp_real(s, *a, **k))
    table = cmp.main(["--frozen", "logreg", '{"C": 0.01}', "--runs", "t", "--seeds", "42", "43"])
    assert cmp_requested == ["train", "val"]
    assert list(table["approach"]) == ["Dondurulmuş", "Fine-tune"] and (table["n_seeds"] == 2).all()
    assert (config.output_dir("comparison") / "val_comparison.md").exists()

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
