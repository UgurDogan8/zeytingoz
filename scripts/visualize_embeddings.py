"""Embedding uzayının görselleştirmesi (ödev maddesi 2.3).

Üretilen grafikler (results/figures/):
    pca_explained_variance.png   PCA birikimli açıklanan varyans eğrisi
    embedding_pca_2d.png         İlk iki temel bileşen, sınıflara göre renkli
    embedding_tsne_2d.png        t-SNE 2B harita (önce PCA-50), sınıflara göre renkli

Bu bir keşif (EDA) adımıdır; tüm tekil görüntüler kullanılır. Model eğitiminde
PCA / ölçekleyici yalnızca eğitim verisine fit edilir (models.py).

Kullanım:
    python scripts/visualize_embeddings.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.manifold import TSNE  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from zeytingoz import config  # noqa: E402
from zeytingoz.data import load_embeddings  # noqa: E402
from zeytingoz.utils import get_logger, set_seed, timer  # noqa: E402

log = get_logger()
FIG_DIR = config.RESULTS_DIR / "figures"
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"


def _style(ax, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, loc="left", fontsize=12, color=TEXT, pad=10)
    ax.set_xlabel(xlabel, color=TEXT_2, fontsize=10)
    ax.set_ylabel(ylabel, color=TEXT_2, fontsize=10)
    ax.tick_params(colors=TEXT_2, labelsize=9, length=0)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)


def _scatter(ax, Z: np.ndarray, labels: np.ndarray) -> None:
    for cls in config.CLASSES:
        m = labels == cls
        ax.scatter(Z[m, 0], Z[m, 1], s=9, alpha=0.65, color=config.CLASS_COLORS[cls],
                   edgecolors="white", linewidths=0.3, label=f"{config.CLASS_LABELS_TR[cls]} (n={m.sum()})")
    ax.legend(frameon=False, fontsize=9, labelcolor=TEXT, markerscale=2.2, loc="best")


def main() -> None:
    set_seed(config.SEED)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    X, _, idx = load_embeddings()
    labels = idx["label"].to_numpy()
    Xs = StandardScaler().fit_transform(X)

    # 1) Açıklanan varyans
    pca = PCA(random_state=config.SEED).fit(Xs)
    cum = np.cumsum(pca.explained_variance_ratio_)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(np.arange(1, len(cum) + 1), cum, color=config.CLASS_COLORS["healthy"], linewidth=2)
    for k in (32, 64, 128, 256):
        ax.scatter([k], [cum[k - 1]], s=28, color=config.CLASS_COLORS["healthy"], zorder=3,
                   edgecolors="white", linewidths=1.5)
        ax.annotate(f"{k} bileşen: %{cum[k - 1] * 100:.0f}", (k, cum[k - 1]), xytext=(8, -14),
                    textcoords="offset points", fontsize=9, color=TEXT)
    ax.set_xscale("log")
    ax.set_ylim(0, 1.02)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    _style(ax, "PCA: birikimli açıklanan varyans", "Bileşen sayısı (log ölçek)", "Açıklanan varyans")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "pca_explained_variance.png", dpi=200)
    plt.close(fig)
    log.info("PCA varyansı: " + ", ".join(f"{k}→{cum[k - 1]:.2f}" for k in (32, 64, 128, 256)))

    # 2) PCA 2B
    Z = pca.transform(Xs)[:, :2]
    r = pca.explained_variance_ratio_
    fig, ax = plt.subplots(figsize=(7, 5.5))
    _scatter(ax, Z, labels)
    _style(ax, "Embedding'lerin ilk iki temel bileşeni", f"PC1 (%{r[0] * 100:.1f} varyans)",
           f"PC2 (%{r[1] * 100:.1f} varyans)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "embedding_pca_2d.png", dpi=200)
    plt.close(fig)

    # 3) t-SNE 2B
    with timer("t-SNE", log):
        Z50 = PCA(n_components=50, random_state=config.SEED).fit_transform(Xs)
        Zt = TSNE(n_components=2, perplexity=30, init="pca", random_state=config.SEED).fit_transform(Z50)
    fig, ax = plt.subplots(figsize=(7, 5.5))
    _scatter(ax, Zt, labels)
    _style(ax, "t-SNE haritası (PCA-50 → 2B, perplexity 30)", "t-SNE 1", "t-SNE 2")
    ax.set_xticklabels([])
    ax.set_yticklabels([])
    fig.tight_layout()
    fig.savefig(FIG_DIR / "embedding_tsne_2d.png", dpi=200)
    plt.close(fig)
    log.info(f"Grafikler: {FIG_DIR}")


if __name__ == "__main__":
    main()
