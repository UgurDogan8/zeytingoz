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
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from zeytingoz import config  # noqa: E402
from zeytingoz.features import build_transform, create_backbone, embed_batch, preprocess  # noqa: E402
from zeytingoz.grouping import apply_manual_group_merges  # noqa: E402
from zeytingoz.utils import get_device, get_logger, set_seed  # noqa: E402

log = get_logger()


class LeafDataset(Dataset):
    def __init__(self, paths: list[str], raw_dir: Path, transform):
        self.paths, self.raw_dir, self.transform = paths, raw_dir, transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int) -> torch.Tensor:
        # Ön işleme (EXIF, RGB, 224x224 bicubic, ImageNet normalizasyonu) uygulamayla ortak.
        return preprocess(self.raw_dir / self.paths[i], self.transform)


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
    model = create_backbone(device=device)

    loader = DataLoader(
        LeafDataset(index["path"].tolist(), args.raw_dir.resolve(), build_transform()),
        batch_size=args.batch_size,
        shuffle=False,  # sıra index.csv ile birebir aynı kalmalı
        num_workers=args.num_workers,
    )

    feats, start = [], time.perf_counter()
    for b, batch in enumerate(loader, 1):
        feats.append(embed_batch(model, batch))
        if b % 10 == 0 or b == len(loader):
            log.info(f"  {b}/{len(loader)} batch")
    elapsed = time.perf_counter() - start

    X = np.concatenate(feats).astype(np.float32)
    if not np.isfinite(X).all():
        sys.exit("Embedding'lerde NaN/inf var, çıktı yazılmadı.")

    index["group_id"] = near_duplicate_groups(X, config.NEAR_DUP_COS)
    index = apply_manual_group_merges(index)
    n_grouped = int(index["group_id"].duplicated(keep=False).sum())
    log.info(f"Yakın kopya grupları (cos > {config.NEAR_DUP_COS} ve manuel MD5 çiftleri): {n_grouped} görüntü, "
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
