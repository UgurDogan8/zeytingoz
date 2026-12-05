"""Dondurulmuş EfficientNet-B0 ile her tekil görüntünün 1280 boyutlu embedding'ini çıkarır.

Çıktılar (data/processed/):
    embeddings_efficientnet_b0.npy        (N x 1280, float32)
    embeddings_efficientnet_b0_index.csv  (.npy ile aynı sıra: md5, path, label, label_id, group_id)
    embeddings_efficientnet_b0_meta.json  (omurga, boyut, süre, sürümler)

Kullanım:
    python scripts/extract_embeddings.py
    python scripts/extract_embeddings.py --batch-size 32 --num-workers 0
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from zeytingoz import config  # noqa: E402
from zeytingoz.utils import get_device, get_logger, set_seed  # noqa: E402

log = get_logger()


def build_transform() -> transforms.Compose:
    # Kırpma yok: yaprağın kenarındaki lekeler kaybolmasın diye tüm görüntü 224x224'e ölçeklenir.
    return transforms.Compose(
        [
            transforms.Resize((config.IMG_SIZE, config.IMG_SIZE), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize(config.IMAGENET_MEAN, config.IMAGENET_STD),
        ]
    )


class LeafDataset(Dataset):
    def __init__(self, paths: list[str], raw_dir: Path, transform):
        self.paths, self.raw_dir, self.transform = paths, raw_dir, transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int) -> torch.Tensor:
        with Image.open(self.raw_dir / self.paths[i]) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")  # telefon fotoğraflarının yönünü düzelt
            return self.transform(im)


def load_backbone(device: torch.device) -> torch.nn.Module:
    model = timm.create_model(config.BACKBONE, pretrained=False)
    state = torch.hub.load_state_dict_from_url(config.BACKBONE_WEIGHTS_URL, map_location="cpu", progress=True)
    model.load_state_dict(state, strict=True)
    model.reset_classifier(0)  # sınıflandırıcıyı kaldır -> global pooling çıktısı (1280)
    return model.eval().to(device)


def near_duplicate_groups(X: np.ndarray, threshold: float) -> np.ndarray:
    """Kosinüs benzerliği eşiği aşan görüntüleri aynı gruba koyar (bağlı bileşenler).

    Veri setinde aynı yaprağın art arda çekilmiş fotoğrafları var. Bölme bu
    gruplara göre yapılmazsa aynı yaprak hem eğitimde hem testte olur.
    """
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    Xn = X / np.linalg.norm(X, axis=1, keepdims=True)
    sim = Xn @ Xn.T
    np.fill_diagonal(sim, 0)
    _, labels = connected_components(csr_matrix(sim > threshold), directed=False)
    return labels


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw-dir", type=Path, default=config.RAW_DIR)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=0, help="Windows'ta 0 bırakın")
    args = parser.parse_args()

    set_seed(config.SEED)
    if not config.MANIFEST_PATH.exists():
        sys.exit("manifest.csv yok. Önce: python scripts/prepare_data.py")

    manifest = pd.read_csv(config.MANIFEST_PATH)
    index = manifest[manifest["is_primary"]][["md5", "path", "label", "label_id"]].reset_index(drop=True)

    device = get_device()
    log.info(f"Cihaz: {device} | tekil görüntü: {len(index)} | omurga: {config.BACKBONE}")
    model = load_backbone(device)

    loader = DataLoader(
        LeafDataset(index["path"].tolist(), args.raw_dir.resolve(), build_transform()),
        batch_size=args.batch_size,
        shuffle=False,  # sıra index.csv ile birebir aynı kalmalı
        num_workers=args.num_workers,
    )

    feats, start = [], time.perf_counter()
    with torch.inference_mode():
        for b, batch in enumerate(loader, 1):
            feats.append(model(batch.to(device)).float().cpu().numpy())
            if b % 10 == 0 or b == len(loader):
                log.info(f"  {b}/{len(loader)} batch")
    elapsed = time.perf_counter() - start

    X = np.concatenate(feats).astype(np.float32)
    if not np.isfinite(X).all():
        sys.exit("Embedding'lerde NaN/inf var, çıktı yazılmadı.")

    index["group_id"] = near_duplicate_groups(X, config.NEAR_DUP_COS)
    n_grouped = int(index["group_id"].duplicated(keep=False).sum())
    log.info(f"Yakın kopya grupları (cos > {config.NEAR_DUP_COS}): {n_grouped} görüntü, "
             f"{index['group_id'].nunique()} grup")

    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    np.save(config.embeddings_path(), X)
    index.to_csv(config.embeddings_index_path(), index=False)
    meta = {
        "backbone": config.BACKBONE,
        "weights_url": config.BACKBONE_WEIGHTS_URL,
        "img_size": config.IMG_SIZE,
        "n_images": int(X.shape[0]),
        "dim": int(X.shape[1]),
        "seconds": round(elapsed, 1),
        "device": str(device),
        "torch": torch.__version__,
        "timm": timm.__version__,
        "python": platform.python_version(),
    }
    config.embeddings_path().with_name(f"embeddings_{config.BACKBONE}_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    log.info(f"Bitti: {X.shape} | {elapsed:.1f} sn | {config.embeddings_path()}")


if __name__ == "__main__":
    main()
