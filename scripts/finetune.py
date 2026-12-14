"""EfficientNet-B0 ince ayarı (fine-tune): ham görüntülerden, Kaggle GPU'su için. TEST KULLANILMAZ.

İki mod:
1. Seçim (varsayılan): TRAIN gruplu olarak (eğitim ~%86, iç doğrulama ~%14; group_id, seed sabit)
   bölünür; erken durdurma ve en iyi epoch iç doğrulamayla seçilir. VAL eğitimde hiç kullanılmaz,
   eğitim bitince bir kez ölçülür. Her seed ayrı klasöre yazar: results/finetune/<run>/seed<s>/
   (history.csv, val_metrics.json, config.json) ve models/finetune/<run>_seed<s>.pt.
   Karşılaştırma: scripts/compare_on_val.py (dondurulmuş modellerle aynı koşulda: val seçimde yok).
2. --refit-trainval --from-run <run>: o çalıştırmanın hiperparametreleriyle TRAIN+VAL üzerinde,
   seed'lerin en iyi epoch'larının MEDYANI kadar (yukarı yuvarlanır) yeniden eğitir ->
   models/finetune/<run>_trainval.pt. Test değerlendirmesi yalnızca bu dosyayla ve yalnızca
   "fine-tune seçildi" kararından sonra: scripts/evaluate_holdout.py --finetuned <dosya>.

Geçici bölmede (ZEYTINGOZ_SPLITS_PATH) çıktılar results/dev/finetune/ ve models/dev_finetune/ altına gider.
Tüm script forbid_splits("test") altında çalışır; bölmeler finetune.load_index ile okunur.

Kullanım:
    python scripts/finetune.py --seeds 42 43 44                       # GPU (Kaggle)
    python scripts/finetune.py --subset 12 --epochs 1 --device cpu    # CPU'da hızlı deneme
    python scripts/finetune.py --refit-trainval --from-run effb0_u2
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from zeytingoz import config  # noqa: E402
from zeytingoz import finetune as ft  # noqa: E402
from zeytingoz.data import forbid_splits  # noqa: E402
from zeytingoz.metrics import compute_metrics, per_class_report  # noqa: E402
from zeytingoz.utils import get_logger, set_seed  # noqa: E402

log = get_logger()
HPARAMS = ["epochs", "batch_size", "lr_head", "lr_backbone", "weight_decay", "patience", "unfreeze_blocks",
           "class_weight", "subset", "pretrained"]


def _git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=config.ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "bilinmiyor"


def _run_dir(run: str) -> Path:
    return config.output_dir("finetune", run)


def _models_dir() -> Path:
    return config.MODELS_DIR / ("dev_finetune" if config.using_dev_split() else "finetune")


def _check_raw(*indexes: pd.DataFrame) -> None:
    """Verilen tüm yollar (train ve val) büyük/küçük harfe duyarlı olarak var olmalı."""
    paths = pd.concat([idx["path"] for idx in indexes]).tolist()
    missing = ft.missing_raw_paths(paths, config.RAW_DIR)
    if missing:
        sys.exit(f"{len(missing)}/{len(paths)} ham görüntü bulunamadı (büyük/küçük harf dahil), ör. {missing[:3]}. "
                 "README'deki 'Veriyi hazırlama' adımını uygulayın.")


def _loaders_for(index: pd.DataFrame, transform, hp: dict, seed: int, shuffle: bool, num_workers: int):
    ds = ft.LeafImages(index["path"].tolist(), index["label_id"].to_numpy(), transform)
    return ft.make_loader(ds, hp["batch_size"], shuffle, seed, num_workers)


def _context(hp: dict, device) -> dict:
    return {
        "hparams": hp, "device": str(device), "dev_split": config.using_dev_split(),
        "split_file": str(config.SPLITS_PATH),
        "split_md5": hashlib.md5(Path(config.SPLITS_PATH).read_bytes()).hexdigest(),
        "git_commit": _git_commit(), "timestamp": datetime.now().isoformat(timespec="seconds"),
        "versions": {"python": platform.python_version(), "torch": torch.__version__, "timm": timm.__version__},
    }


def run_seed(seed: int, hp: dict, run: str, device, num_workers: int) -> dict:
    """Seçim modu: train'in gruplu iç bölmesiyle eğit + erken durdur, sonra val'de bir kez ölç."""
    set_seed(seed)
    idx_tr, idx_va = ft.load_index("train"), ft.load_index("val")  # TEST hiç yüklenmez
    if hp["subset"]:
        idx_tr, idx_va = ft.balanced_subset(idx_tr, hp["subset"], seed), ft.balanced_subset(idx_va, hp["subset"], seed)
    _check_raw(idx_tr, idx_va)
    idx_fit, idx_es = ft.inner_split(idx_tr)
    y_fit, y_es, y_va = (i["label_id"].to_numpy() for i in (idx_fit, idx_es, idx_va))
    train_loader = _loaders_for(idx_fit, ft.train_transform(), hp, seed, True, num_workers)
    es_loader = _loaders_for(idx_es, ft.eval_transform(), hp, seed, False, num_workers)

    model = ft.build_model(pretrained=hp["pretrained"], unfreeze_blocks=hp["unfreeze_blocks"])
    weights = ft.class_weights(y_fit) if hp["class_weight"] == "balanced" else None
    log.info(f"[seed {seed}] eğitim {len(y_fit)}, iç doğrulama {len(y_es)} (train içinden, gruplu), "
             f"val {len(y_va)} (yalnızca sonda) | cihaz {device}")
    model, history, best_epoch = ft.train(model, train_loader, es_loader, y_es, device, hp["epochs"],
                                          hp["lr_head"], hp["lr_backbone"], hp["weight_decay"], hp["patience"],
                                          weights, log=log.info)

    # Val: eğitim ve epoch seçimi bittikten sonra TEK ölçüm (dondurulmuş modellerle aynı koşul).
    val_loader = _loaders_for(idx_va, ft.eval_transform(), hp, seed, False, num_workers)
    proba = ft.predict_proba(model, val_loader, device)
    pred = proba.argmax(axis=1)
    out_dir = _run_dir(run) / f"seed{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)
    report = {"run": run, "seed": seed, "best_epoch": best_epoch, "n_train": int(len(y_fit)),
              "n_inner": int(len(y_es)), "n_val": int(len(y_va)),
              "early_stopping": f"iç doğrulama: train'in StratifiedGroupKFold(group_id, {ft.INNER_SPLITS}, "
                                f"seed {ft.INNER_SEED}) ilk katı; val seçimde kullanılmadı",
              "metrics": compute_metrics(y_va, pred, proba), "per_class": per_class_report(y_va, pred)}
    (out_dir / "val_metrics.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "config.json").write_text(json.dumps({"seed": seed, **_context(hp, device)}, indent=2,
                                                    ensure_ascii=False), encoding="utf-8")
    weights_path = ft.save_checkpoint(_models_dir() / f"{run}_seed{seed}.pt", model,
                                      {"run": run, "seed": seed, "refit": False,
                                       "trained_on": "train (iç doğrulama hariç)",
                                       "best_epoch": best_epoch, "unfreeze_blocks": hp["unfreeze_blocks"],
                                       "val_f1_macro": report["metrics"]["f1_macro"], **_context(hp, device)})
    log.info(f"[seed {seed}] en iyi epoch {best_epoch} | val macro-F1 {report['metrics']['f1_macro']:.4f} | "
             f"{out_dir} | {weights_path}")
    return report


def refit_trainval(run: str, seed: int, device, num_workers: int) -> Path:
    """Seçilen çalıştırmanın hiperparametreleriyle train+val üzerinde, medyan en iyi epoch kadar."""
    seed_dirs = sorted(_run_dir(run).glob("seed*/val_metrics.json"))
    if not seed_dirs:
        sys.exit(f"{_run_dir(run)} altında seed çalıştırması yok. Önce seçim modunu çalıştırın.")
    best_epochs = [json.loads(p.read_text(encoding="utf-8"))["best_epoch"] for p in seed_dirs]
    epochs = int(math.ceil(float(np.median(best_epochs))))
    hp = json.loads((seed_dirs[0].parent / "config.json").read_text(encoding="utf-8"))["hparams"]
    hp = {**hp, "epochs": epochs}

    set_seed(seed)
    idx_tr, idx_va = ft.load_index("train"), ft.load_index("val")
    if hp["subset"]:
        idx_tr, idx_va = ft.balanced_subset(idx_tr, hp["subset"], seed), ft.balanced_subset(idx_va, hp["subset"], seed)
    idx_fit = pd.concat([idx_tr, idx_va], ignore_index=True)
    _check_raw(idx_fit)
    y_fit = idx_fit["label_id"].to_numpy()
    log.info(f"Train+val ile yeniden eğitim: {len(y_fit)} görüntü, {epochs} epoch "
             f"(seed'lerin en iyi epoch'ları {best_epochs}, medyan yukarı yuvarlandı)")
    model = ft.build_model(pretrained=hp["pretrained"], unfreeze_blocks=hp["unfreeze_blocks"])
    weights = ft.class_weights(y_fit) if hp["class_weight"] == "balanced" else None
    model, history, _ = ft.train(model, _loaders_for(idx_fit, ft.train_transform(), hp, seed, True, num_workers),
                                 None, None, device, epochs, hp["lr_head"], hp["lr_backbone"], hp["weight_decay"],
                                 None, weights, log=log.info)
    info = {"run": run, "seed": seed, "refit": True, "trained_on": "train+val", "epochs": epochs,
            "best_epochs": best_epochs, "unfreeze_blocks": hp["unfreeze_blocks"], **_context(hp, device)}
    (_run_dir(run) / "refit_trainval.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    path = ft.save_checkpoint(_models_dir() / f"{run}_trainval.pt", model, info)
    log.info(f"Yazıldı: {path}")
    return path


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", nargs="+", type=int, default=[config.SEED])
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr-head", type=float, default=1e-3)
    parser.add_argument("--lr-backbone", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--unfreeze-blocks", type=int, default=2, help="Eğitilecek son blok sayısı (0-7)")
    parser.add_argument("--class-weight", choices=["none", "balanced"], default="none")
    parser.add_argument("--subset", type=int, default=0, help="Bölme başına sınıf dengeli N görüntü (hızlı deneme)")
    parser.add_argument("--no-pretrained", action="store_true", help="ImageNet ağırlıkları olmadan (yalnızca test)")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--num-workers", type=int, default=0 if platform.system() == "Windows" else 2)
    parser.add_argument("--run-name", default=None, help="Varsayılan: effb0_u<unfreeze-blocks>")
    parser.add_argument("--refit-trainval", action="store_true")
    parser.add_argument("--from-run", default=None, help="--refit-trainval için seçim çalıştırmasının adı")
    args = parser.parse_args(argv)

    if args.refit_trainval and not args.from_run:
        parser.error("--refit-trainval için --from-run verin.")
    with forbid_splits("test"):
        return _run(args)


def _run(args):
    device = ft.get_device(args.device)
    if args.refit_trainval:
        return refit_trainval(args.from_run, args.seeds[0], device, args.num_workers)

    hp = {"epochs": args.epochs, "batch_size": args.batch_size, "lr_head": args.lr_head,
          "lr_backbone": args.lr_backbone, "weight_decay": args.weight_decay, "patience": args.patience,
          "unfreeze_blocks": args.unfreeze_blocks, "class_weight": args.class_weight, "subset": args.subset,
          "pretrained": not args.no_pretrained}
    run = args.run_name or f"effb0_u{args.unfreeze_blocks}"
    note = " [GEÇİCİ bölme]" if config.using_dev_split() else ""
    log.info(f"Fine-tune '{run}'{note} | seed'ler {args.seeds} | {hp}")
    return [run_seed(seed, hp, run, device, args.num_workers) for seed in args.seeds]


if __name__ == "__main__":
    main()
