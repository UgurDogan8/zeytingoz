"""EfficientNet-B0'ı ham görüntülerden ince ayar (fine-tune): model, veri, eğitim ve tahmin.

- Son `unfreeze_blocks` blok + conv_head + bn2 + yeni 3 sınıflı başlık eğitilir; geri kalan donuk.
- Ön işleme features.py ile aynıdır (EXIF, RGB, 224x224 bicubic, kırpma yok, ImageNet normalizasyonu).
  Augmentation YALNIZCA eğitimde: yatay/dikey çevirme, ±15° döndürme, renk değişimi.
- Erken durdurma ve en iyi epoch seçimi, TRAIN içinden ayrılan gruplu bir İÇ doğrulama kümesiyle
  (StratifiedGroupKFold(group_id), 7 katın ilki ≈ %14, seed sabit). Val eğitimde hiç görülmez;
  eğitim bittikten sonra karşılaştırma için bir kez ölçülür (scripts/compare_on_val.py ile adil).
- Bölmeler yalnızca load_index ile okunur: test her zaman yasaktır (forbid_splits("test")).
- Ham görüntü yolları büyük/küçük harfe duyarlı kontrol edilir (Kaggle Linux'ta çalışır).
CLI: scripts/finetune.py. Test değerlendirmesi: scripts/evaluate_holdout.py --finetuned.
"""
from __future__ import annotations

import copy
import os
import random
import time
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd
import timm
import torch
from torch import nn
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from . import config
from .data import forbid_splits, load_split
from .features import build_transform, download_backbone_weights, load_image
from .metrics import compute_metrics

ARCH = "efficientnet_b0_finetune"
ROTATION_DEGREES = 15
# Döndürmede açılan köşeler açık gri ile doldurulur (veri setindeki zeminlerin çoğu açık renk).
ROTATION_FILL = (235, 235, 235)
# İç doğrulama: train'in gruplu 7 katından biri (1/7 ≈ %14). Seed tüm eğitim seed'lerinde sabit.
INNER_SPLITS = 7
INNER_SEED = config.SEED


# --- Model --------------------------------------------------------------------------
def build_model(pretrained: bool = True, unfreeze_blocks: int = 2) -> nn.Module:
    """ImageNet ağırlıklı EfficientNet-B0, 3 sınıflı yeni başlık; yalnızca son bloklar eğitilebilir."""
    model = timm.create_model(config.BACKBONE, pretrained=False, num_classes=len(config.CLASSES))
    if pretrained:
        state = {k: v for k, v in download_backbone_weights().items() if not k.startswith("classifier.")}
        missing, unexpected = model.load_state_dict(state, strict=False)
        if unexpected or set(missing) != {"classifier.weight", "classifier.bias"}:
            raise RuntimeError(f"Beklenmeyen ağırlık uyuşmazlığı: missing={missing}, unexpected={unexpected}")
    if not 0 <= unfreeze_blocks <= len(model.blocks):
        raise ValueError(f"unfreeze_blocks 0..{len(model.blocks)} aralığında olmalı")
    for p in model.parameters():
        p.requires_grad = False
    trainable = [model.conv_head, model.bn2, model.classifier]
    trainable += list(model.blocks[len(model.blocks) - unfreeze_blocks:])
    for module in trainable:
        for p in module.parameters():
            p.requires_grad = True
    return model


def param_groups(model: nn.Module, lr_head: float, lr_backbone: float, weight_decay: float) -> list[dict]:
    head = [p for p in model.classifier.parameters() if p.requires_grad]
    head_ids = {id(p) for p in head}
    body = [p for p in model.parameters() if p.requires_grad and id(p) not in head_ids]
    return [{"params": head, "lr": lr_head, "weight_decay": weight_decay},
            {"params": body, "lr": lr_backbone, "weight_decay": weight_decay}]


# --- Veri ---------------------------------------------------------------------------
def load_index(split: str) -> pd.DataFrame:
    """Fine-tune'un tek bölme okuyucusu (yalnızca index tablosu). Test her zaman yasaktır."""
    with forbid_splits("test"):
        return load_split(split)[2]


def inner_split(index: pd.DataFrame, n_splits: int = INNER_SPLITS, seed: int = INNER_SEED
                ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train'i (eğitim, iç doğrulama) diye böler: StratifiedGroupKFold(group_id)'un ilk katı.

    Küçük alt kümelerde (hızlı deneme) kat sayısı grup sayısına ve en kalabalık sınıfın üye sayısına
    indirilir (sklearn kısıtı); gerçek train'de (yüzlerce grup) hep INNER_SPLITS kullanılır.
    """
    n_groups = index["group_id"].nunique()
    n_splits = min(n_splits, n_groups, int(index["label_id"].value_counts().max()))
    if n_splits < 2:
        raise ValueError(f"İç doğrulama için en az 2 grup gerekli, {n_groups} var.")
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    fit_pos, es_pos = next(sgkf.split(np.zeros(len(index)), index["label_id"], index["group_id"]))
    fit, es = index.iloc[fit_pos].reset_index(drop=True), index.iloc[es_pos].reset_index(drop=True)
    if set(fit["group_id"]) & set(es["group_id"]):
        raise AssertionError("İç doğrulama grupları eğitimle kesişiyor.")
    return fit, es


def missing_raw_paths(paths, raw_dir: Path | None = None) -> list[str]:
    """Bulunamayan görüntü yolları; her parça klasör listesinde BİREBİR aranır.

    Windows'ta Path.exists() büyük/küçük harfe duyarsızdır; Kaggle (Linux) duyarlıdır. Bu kontrol
    iki sistemde de aynı sonucu verir.
    """
    raw_dir = Path(raw_dir or config.RAW_DIR)
    listings: dict[Path, set[str] | None] = {}

    def names(folder: Path) -> set[str] | None:
        if folder not in listings:
            try:
                listings[folder] = set(os.listdir(folder))
            except OSError:
                listings[folder] = None
        return listings[folder]

    missing = []
    for rel in paths:
        folder, found = raw_dir, True
        for part in PurePosixPath(str(rel).replace("\\", "/")).parts:
            entries = names(folder)
            if entries is None or part not in entries:
                found = False
                break
            folder = folder / part
        if not found:
            missing.append(str(rel))
    return missing


def train_transform() -> transforms.Compose:
    """Eğitim augmentation'ı + features.build_transform ile aynı boyutlandırma/normalizasyon."""
    return transforms.Compose([
        transforms.Resize((config.IMG_SIZE, config.IMG_SIZE), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(ROTATION_DEGREES, interpolation=transforms.InterpolationMode.BILINEAR,
                                  fill=ROTATION_FILL),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02),
        transforms.ToTensor(),
        transforms.Normalize(config.IMAGENET_MEAN, config.IMAGENET_STD),
    ])


def eval_transform() -> transforms.Compose:
    return build_transform()  # embedding çıkarmayla birebir aynı


class LeafImages(Dataset):
    def __init__(self, paths: list[str], labels: np.ndarray, transform, raw_dir: Path | None = None):
        self.paths, self.labels, self.transform = list(paths), np.asarray(labels), transform
        self.raw_dir = Path(raw_dir or config.RAW_DIR)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int):
        return self.transform(load_image(self.raw_dir / self.paths[i])), int(self.labels[i])


def balanced_subset(index, n: int, seed: int):
    """Sınıf dengeli en fazla n satır (her sınıftan ~n/3), seed'le sabit."""
    per_class = max(1, n // len(config.CLASSES))
    # groupby().apply pandas 3'te gruplama sütununu düşürüyor; seçim indeks üzerinden yapılır.
    keep = [i for _, g in index.groupby("label_id") for i in g.sample(min(len(g), per_class), random_state=seed).index]
    return index.loc[sorted(keep)]


def _seed_worker(worker_id: int) -> None:
    s = torch.initial_seed() % 2**32
    np.random.seed(s)
    random.seed(s)


def make_loader(ds: Dataset, batch_size: int, shuffle: bool, seed: int, num_workers: int) -> DataLoader:
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
                      worker_init_fn=_seed_worker, generator=g, pin_memory=torch.cuda.is_available())


def class_weights(labels: np.ndarray) -> torch.Tensor:
    """'balanced': n / (k * n_c)."""
    counts = np.bincount(labels, minlength=len(config.CLASSES)).astype(float)
    return torch.tensor(len(labels) / (len(counts) * counts), dtype=torch.float32)


# --- Eğitim ve tahmin --------------------------------------------------------------
@torch.inference_mode()
def predict_proba(model: nn.Module, loader: DataLoader, device) -> np.ndarray:
    model.eval()
    out = []
    for xb, _ in loader:
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            logits = model(xb.to(device, non_blocking=True))
        out.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
    return np.concatenate(out)


def train(
    model: nn.Module,
    train_loader: DataLoader,
    es_loader: DataLoader | None,
    y_es: np.ndarray | None,
    device,
    epochs: int,
    lr_head: float,
    lr_backbone: float,
    weight_decay: float,
    patience: int | None,
    weights: torch.Tensor | None = None,
    log=print,
) -> tuple[nn.Module, list[dict], int]:
    """Eğitir; es_loader (iç doğrulama, train'den) verilirse her epoch macro-F1 ölçer ve erken durdurur.

    Dönen: (en iyi ağırlıklı model, epoch geçmişi, en iyi epoch [1'den]).
    es_loader yoksa (train+val ile yeniden eğitim) tam `epochs` kadar eğitilir, son epoch döner.
    VAL bölmesi buraya verilmemeli: val yalnızca eğitimden sonra, karşılaştırma için ölçülür.
    """
    model.to(device)
    criterion = nn.CrossEntropyLoss(weight=weights.to(device) if weights is not None else None)
    optimizer = torch.optim.AdamW(param_groups(model, lr_head, lr_backbone, weight_decay))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
    history, best_f1, best_epoch, best_state, waited = [], -1.0, 0, None, 0

    for epoch in range(1, epochs + 1):
        model.train()
        start, total, n = time.perf_counter(), 0.0, 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                loss = criterion(model(xb), yb)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total += loss.item() * len(yb)
            n += len(yb)
        scheduler.step()
        row = {"epoch": epoch, "train_loss": total / max(n, 1), "seconds": round(time.perf_counter() - start, 1)}

        if es_loader is not None:
            proba = predict_proba(model, es_loader, device)
            row["inner_loss"] = float(nn.functional.nll_loss(torch.log(torch.tensor(proba).clamp_min(1e-12)),
                                                             torch.tensor(y_es)).item())
            # Yalnızca macro-F1 gerekir; olasılık verilmez ki küçük iç kümede eksik sınıf ROC-AUC'u bozmasın.
            row["inner_f1_macro"] = compute_metrics(y_es, proba.argmax(1))["f1_macro"]
            if row["inner_f1_macro"] > best_f1:
                best_f1, best_epoch, waited = row["inner_f1_macro"], epoch, 0
                best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
            else:
                waited += 1
        history.append(row)
        log(f"  epoch {epoch}/{epochs} | " + " | ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}"
                                                         for k, v in row.items() if k != "epoch"))
        if es_loader is not None and patience is not None and waited >= patience:
            log(f"  erken durdurma: {patience} epoch boyunca iç doğrulama macro-F1 iyileşmedi")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    else:
        best_epoch = len(history)
    return model, history, best_epoch


def save_checkpoint(path: Path, model: nn.Module, meta: dict) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"arch": ARCH, "classes": list(config.CLASSES), "state_dict": model.state_dict(), "meta": meta}, path)
    return path


def load_checkpoint(path: Path, device="cpu") -> tuple[nn.Module, dict]:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if ckpt.get("arch") != ARCH or ckpt.get("classes") != list(config.CLASSES):
        raise ValueError(f"{path} bir ZeytinGöz fine-tune ağırlık dosyası değil.")
    model = build_model(pretrained=False, unfreeze_blocks=ckpt["meta"].get("unfreeze_blocks", 2))
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), ckpt["meta"]


def get_device(name: str = "auto") -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)
