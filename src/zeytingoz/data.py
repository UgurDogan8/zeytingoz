"""Embedding'leri ve bölmeleri tek yerden yükleyen yardımcılar.

Ekip içi sözleşme:
- manifest.csv            : her görüntü için bir satır (kopyalar dahil).
- embeddings_<bb>.npy     : yalnızca TEKİL görüntülerin vektörleri (N x D).
- embeddings_<bb>_index.csv: .npy ile aynı sırada; md5, path, label, label_id, group_id.
- splits.csv              : md5, split  (split ∈ {train, val, test}).
  Birebir kopyalar zaten tek satıra indirildi. Aynı yaprağın art arda çekilmiş
  fotoğrafları ise aynı group_id'yi taşır: bölme ve CV, group_id'ye göre
  yapılmalı (StratifiedGroupKFold), yoksa aynı yaprak iki tarafa düşer.
"""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import numpy as np
import pandas as pd

from . import config

_FORBIDDEN_SPLITS: set[str] = set()


@contextmanager
def forbid_splits(*splits: str) -> Iterator[None]:
    """Blok içinde bu bölmelerin load_split ile yüklenmesini yasaklar.

    Ör. scripts/post_search.py tüm adımları forbid_splits("test") içinde çalıştırır;
    bir adım test bölmesini isterse PermissionError ile durur.
    """
    added = set(splits) - _FORBIDDEN_SPLITS
    _FORBIDDEN_SPLITS.update(added)
    try:
        yield
    finally:
        _FORBIDDEN_SPLITS.difference_update(added)


def load_embeddings(backbone: str = config.BACKBONE) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Tüm tekil görüntülerin embedding'lerini döndürür: X, y, index."""
    X = np.load(config.embeddings_path(backbone))
    index = pd.read_csv(config.embeddings_index_path(backbone))
    if len(index) != len(X):
        raise ValueError(f"Embedding ({len(X)}) ve index ({len(index)}) satır sayısı uyuşmuyor.")
    y = index["label_id"].to_numpy()
    return X, y, index


def load_split(split: str, backbone: str = config.BACKBONE) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """splits.csv'ye göre tek bir bölmeyi (train / val / test) döndürür."""
    if split in _FORBIDDEN_SPLITS:
        raise PermissionError(f"'{split}' bölmesinin yüklenmesi bu çalışmada yasak (data.forbid_splits).")
    if not config.SPLITS_PATH.exists():
        raise FileNotFoundError(
            f"{config.SPLITS_PATH} yok. Önce train/val/test bölmesini üretin (md5, split sütunları)."
        )
    X, y, index = load_embeddings(backbone)
    splits = pd.read_csv(config.SPLITS_PATH)
    merged = index.merge(splits[["md5", "split"]], on="md5", how="left", validate="one_to_one")
    if merged["split"].isna().any():
        missing = int(merged["split"].isna().sum())
        raise ValueError(f"splits.csv'de karşılığı olmayan {missing} görüntü var.")
    mask = (merged["split"] == split).to_numpy()
    return X[mask], y[mask], merged.loc[mask].reset_index(drop=True)
