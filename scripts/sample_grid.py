"""Örnek görüntü ızgarası: her sınıftan 8 TRAIN görüntüsü, satır başına bir sınıf.

- Seçim config.SEED (42) ile rastgele; her sınıfta görüntüler FARKLI group_id'lerden gelir
  (aynı yaprağın art arda çekilmiş kopyaları yan yana gelmesin).
- Görüntüler EXIF yönü düzeltilerek açılır (features.load_image) ve kırpılmaz: en-boy oranı korunur.
- Satır başlıkları Türkçe (config.CLASS_LABELS_TR).
- Val ve test bölmeleri yüklenmez (forbid_splits("val", "test")). Ham görüntüler data/raw/ altında olmalı.

Çıktı: results/figures/sample_grid.png (300 dpi) ve seçilen dosyaların listesi
results/figures/sample_grid.csv.

Kullanım:
    python scripts/sample_grid.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from zeytingoz import config  # noqa: E402
from zeytingoz.data import forbid_splits, load_split  # noqa: E402
from zeytingoz.features import load_image  # noqa: E402
from zeytingoz.plotting import TEXT, TEXT_2  # noqa: E402
from zeytingoz.utils import get_logger  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402

log = get_logger()
PER_CLASS = 8
DPI = 300
THUMB_PX = 480  # hücre ~1,6 inç x 300 dpi; daha büyüğü dosyayı şişirir, görünürde fark etmez


def select_samples(index: pd.DataFrame, per_class: int = PER_CLASS, seed: int = config.SEED) -> pd.DataFrame:
    """Her sınıftan per_class görüntü, hepsi farklı group_id'den, rastgele (seed'li) sırayla."""
    rng = np.random.default_rng(seed)
    picked = []
    for cls in config.CLASSES:
        sub = index[index["label"] == cls]
        seen: set = set()
        rows = []
        for i in rng.permutation(len(sub)):
            row = sub.iloc[i]
            if row["group_id"] in seen:
                continue
            seen.add(row["group_id"])
            rows.append(row)
            if len(rows) == per_class:
                break
        if len(rows) < per_class:
            raise ValueError(f"{cls}: yalnızca {len(rows)} farklı grup var, {per_class} gerekli.")
        picked += rows
    return pd.DataFrame(picked).reset_index(drop=True)[["md5", "path", "label", "group_id"]]


def plot_grid(samples: pd.DataFrame, raw_dir: Path, path: Path) -> Path:
    # Yerleşim inç cinsinden: 4:3 hücre, satır başlığı hücrelerin hemen üstünde.
    cell_w, cell_h, gap = 1.6, 1.2, 0.08
    margin, title_h, label_h, row_gap, foot_h = 0.15, 0.5, 0.3, 0.12, 0.3
    n_rows, n_cols = len(config.CLASSES), PER_CLASS
    width = 2 * margin + n_cols * cell_w + (n_cols - 1) * gap
    height = title_h + n_rows * (label_h + cell_h) + (n_rows - 1) * row_gap + foot_h
    fig = plt.figure(figsize=(width, height))

    fig.text(margin / width, 1 - 0.3 / height,
             "Train bölmesinden örnek görüntüler (her sınıftan 8, farklı yaprak grupları, seed 42)",
             fontsize=12, color=TEXT, va="center")
    top = height - title_h
    for cls in config.CLASSES:
        part = samples[samples["label"] == cls]
        fig.text(margin / width, (top - label_h / 2) / height, config.CLASS_LABELS_TR[cls],
                 fontsize=11, color=TEXT, va="center", fontweight="bold")
        y0 = top - label_h - cell_h
        for j, (_, row) in enumerate(part.iterrows()):
            x0 = margin + j * (cell_w + gap)
            ax = fig.add_axes((x0 / width, y0 / height, cell_w / width, cell_h / height))
            img = load_image(raw_dir / row["path"])  # EXIF yönü düzeltilir, kırpma yok
            img.thumbnail((THUMB_PX, THUMB_PX))      # en-boy oranı korunur (dikey görüntü hücrede ortalanır)
            ax.imshow(img)
            ax.set_axis_off()
        top = y0 - row_gap
    fig.text(margin / width, 0.12 / height, "Görüntüler kırpılmadan, EXIF yönü düzeltilerek gösterilmiştir.",
             fontsize=8, color=TEXT_2, va="center")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI, facecolor="white")
    plt.close(fig)
    return path


def main(argv: list[str] | None = None) -> pd.DataFrame:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw-dir", type=Path, default=config.RAW_DIR)
    parser.add_argument("--out", type=Path, default=None, help="Varsayılan: results/figures/sample_grid.png")
    args = parser.parse_args(argv)

    with forbid_splits("val", "test"):
        _, _, index = load_split("train")
    samples = select_samples(index)
    out = args.out or config.output_dir("figures") / "sample_grid.png"
    plot_grid(samples, args.raw_dir, out)
    samples.to_csv(out.with_suffix(".csv"), index=False)
    log.info(f"Yazıldı: {out} ({out.stat().st_size / 1e6:.1f} MB), {out.with_suffix('.csv')}")
    return samples


if __name__ == "__main__":
    main()
