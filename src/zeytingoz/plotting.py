"""Tüm grafiklerin ortak stili: renkler, eksen biçimi, kayıt ayarları.

Sınıf renkleri config.CLASS_COLORS'tadır (renk körlüğü testinden geçmiş 3'lü palet).
Sınıf dışı seriler (eğitim / doğrulama, arama yöntemleri) aynı paletten SERIES_COLORS'u kullanır.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from . import config  # noqa: E402

TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
DPI = 200
SERIES_COLORS = list(config.CLASS_COLORS.values())  # mavi, turuncu, yeşil
# Karmaşıklık matrisi gibi ısı haritaları için beyazdan paletin mavisine.
SEQUENTIAL_CMAP = LinearSegmentedColormap.from_list("zeytingoz_blue", ["#ffffff", SERIES_COLORS[0]])


def style_axes(ax, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, loc="left", fontsize=12, color=TEXT, pad=10)
    ax.set_xlabel(xlabel, color=TEXT_2, fontsize=10)
    ax.set_ylabel(ylabel, color=TEXT_2, fontsize=10)
    ax.tick_params(colors=TEXT_2, labelsize=9, length=0)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)


def legend(ax, **kw) -> None:
    ax.legend(frameon=False, fontsize=9, labelcolor=TEXT, **{"loc": "best", **kw})


def save(fig, path: Path, tight_layout: bool = True) -> Path:
    """tight_layout=False: renk çubuğu gibi uyumsuz eksenli figürler; kenarlar bbox ile kırpılır."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if tight_layout:
        fig.tight_layout()
        fig.savefig(path, dpi=DPI)
    else:
        fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return path
