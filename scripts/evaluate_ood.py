"""OOD korumasının değerlendirmesi: VAL (gerçek yaprak, ID) ve data/ood/ (yaprak olmayan) skorları.

- Eşik app/ood_threshold.json'dan okunur (scripts/calibrate_ood.py); burada yeniden seçilmez.
- data/ood/ altındaki görüntüler (alt klasörler dahil) dondurulmuş omurgayla embed edilir.
- Raporlanan: AUROC (pozitif = OOD), eşikte OOD yakalama oranı, eşikte ID yanlış red oranı.
  "Başka bitki yaprağı" alt kümesi (dosya adında "bitki" geçenler) ayrı satırdır.
- Yanlış red oranı val'den ölçülür; eşik de val'den seçildiği için ~%1 tanım gereğidir (iyimser).
- TEST bölmesi yüklenmez (forbid_splits("test")).

Çıktılar: results/ood/ood_eval.csv, results/ood/ood_scores.csv, results/figures/ood_scores.png
(data/ood/ git dışıdır; yalnızca sayılar ve grafik repoya girer.)

Kullanım:
    python scripts/evaluate_ood.py
    python scripts/evaluate_ood.py --ood-dir data/ood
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
from zeytingoz.features import create_backbone, embed_batch, preprocess  # noqa: E402
from zeytingoz.ood import OODDetector, evaluate, is_plant_file  # noqa: E402
from zeytingoz.plotting import SERIES_COLORS, TEXT_2, legend, save, style_axes  # noqa: E402
from zeytingoz.utils import get_logger  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402

log = get_logger()
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
BATCH = 32


def list_images(folder: Path) -> list[Path]:
    return sorted(p for p in Path(folder).rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)


def embed_files(paths: list[Path], backbone=None) -> tuple[np.ndarray, list[Path]]:
    """Dondurulmuş omurgayla embedding; açılamayan dosyalar uyarıyla atlanır."""
    backbone = backbone or create_backbone()
    tensors, kept = [], []
    for path in paths:
        try:
            tensors.append(preprocess(path))
            kept.append(path)
        except (OSError, SyntaxError, ValueError) as exc:
            log.warning(f"Atlandı (okunamadı): {path.name} — {exc}")
    if not tensors:
        return np.empty((0, 0), dtype=np.float32), []
    import torch

    chunks = [embed_batch(backbone, torch.stack(tensors[i:i + BATCH])) for i in range(0, len(tensors), BATCH)]
    return np.concatenate(chunks), kept


def plot_scores(val_scores: np.ndarray, ood_scores: np.ndarray, plant: np.ndarray, threshold: float,
                path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(8, 4.6))
    all_scores = np.r_[val_scores, ood_scores]
    bins = np.linspace(0, max(all_scores.max(), threshold) * 1.05, 45)
    ax.hist(val_scores, bins=bins, color=SERIES_COLORS[0], alpha=0.75, density=True,
            label=f"Zeytin yaprağı — val (n={len(val_scores)})")
    if (~plant).any():
        ax.hist(ood_scores[~plant], bins=bins, color=SERIES_COLORS[1], alpha=0.65, density=True,
                label=f"Yaprak olmayan (n={int((~plant).sum())})")
    if plant.any():
        ax.hist(ood_scores[plant], bins=bins, color=SERIES_COLORS[2], alpha=0.65, density=True,
                label=f"Başka bitki yaprağı (n={int(plant.sum())})")
    ax.axvline(threshold, color=TEXT_2, linestyle="--", linewidth=1.2,
               label=f"Eşik {threshold:.3f} (val 99. persentil)".replace(".", ",", 1))
    style_axes(ax, "OOD skoru dağılımı", "En yakın 10 train embedding'ine ortalama kosinüs uzaklığı", "Yoğunluk")
    legend(ax, loc="upper right")
    return save(fig, path)


def main(argv: list[str] | None = None) -> pd.DataFrame:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ood-dir", type=Path, default=config.OOD_DIR)
    parser.add_argument("--threshold-file", type=Path, default=config.OOD_THRESHOLD_JSON)
    args = parser.parse_args(argv)

    paths = list_images(args.ood_dir) if args.ood_dir.exists() else []
    if not paths:
        sys.exit(f"{args.ood_dir} içinde görüntü yok; yaprak olmayan fotoğrafları oraya koyun.")

    with forbid_splits("test"):
        detector = OODDetector.from_threshold_file(args.threshold_file)
        X_va, _, _ = load_split("val")
        val_scores = detector.score(X_va)
        X_ood, kept = embed_files(paths)
    if not kept:
        sys.exit("Hiçbir OOD görüntüsü okunamadı.")
    ood_scores = detector.score(X_ood)
    names = [str(p.relative_to(args.ood_dir)) for p in kept]

    table = evaluate(val_scores, ood_scores, names, detector.threshold)
    out_dir = config.output_dir("ood")
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "ood_eval.csv", index=False)
    pd.DataFrame({"file": names, "plant": [is_plant_file(n) for n in names], "ood_score": ood_scores,
                  "is_ood": detector.is_ood(ood_scores)}).to_csv(out_dir / "ood_scores.csv", index=False)
    plant = np.array([is_plant_file(n) for n in names], dtype=bool)
    fig = plot_scores(val_scores, ood_scores, plant, detector.threshold,
                      config.output_dir("figures") / "ood_scores.png")

    with pd.option_context("display.width", 140, "display.float_format", "{:.4f}".format):
        log.info("\n" + table.to_string(index=False))
    log.info(f"Yazıldı: {out_dir / 'ood_eval.csv'}, {fig}")
    return table


if __name__ == "__main__":
    main()
