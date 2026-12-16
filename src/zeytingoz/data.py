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
    """Tüm tekil görüntülerin embedding'lerini döndürür: X, y, index.

    Hepsini (test dahil) yüklediği için forbid_splits bloğunda kullanılamaz; orada load_split kullanın.
    """
    if _FORBIDDEN_SPLITS:
        raise PermissionError(f"forbid_splits{tuple(sorted(_FORBIDDEN_SPLITS))} içinde tüm embedding'ler "
                              "yüklenemez; load_split ile yalnızca gereken bölmeyi yükleyin.")
    X = np.load(config.embeddings_path(backbone))
    index = pd.read_csv(config.embeddings_index_path(backbone))
    if len(index) != len(X):
        raise ValueError(f"Embedding ({len(X)}) ve index ({len(index)}) satır sayısı uyuşmuyor.")
    y = index["label_id"].to_numpy()
    return X, y, index


def split_rows(split: str, backbone: str = config.BACKBONE) -> tuple[np.ndarray, pd.Series]:
    """İstenen bölmenin satır numaraları (embedding ve index sırası) ve TÜM satırların md5'i.

    Yalnızca index'in md5 sütunu ile splits.csv'nin md5/split sütunları okunur: etiket ve yol
    (yol sınıf klasörünü içerir) bu adımda hiçbir satır için okunmaz.
    """
    if not config.SPLITS_PATH.exists():
        raise FileNotFoundError(
            f"{config.SPLITS_PATH} yok. Önce train/val/test bölmesini üretin (md5, split sütunları)."
        )
    md5 = pd.read_csv(config.embeddings_index_path(backbone), usecols=["md5"])["md5"]
    splits = pd.read_csv(config.SPLITS_PATH, usecols=["md5", "split"])
    merged = md5.to_frame().merge(splits, on="md5", how="left", validate="one_to_one")  # sol sıra korunur
    if merged["split"].isna().any():
        missing = int(merged["split"].isna().sum())
        raise ValueError(f"splits.csv'de karşılığı olmayan {missing} görüntü var.")
    return np.flatnonzero((merged["split"] == split).to_numpy()), md5


def load_split(split: str, backbone: str = config.BACKBONE) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """splits.csv'ye göre tek bir bölmeyi (train / val / test) döndürür.

    Diğer bölmelerin verisi belleğe alınmaz: embedding dosyası mmap_mode="r" ile açılır ve yalnızca
    istenen satırlar kopyalanır; index'in etiketli sütunları da yalnızca bu satırlar için okunur.
    """
    if split in _FORBIDDEN_SPLITS:
        raise PermissionError(f"'{split}' bölmesinin yüklenmesi bu çalışmada yasak (data.forbid_splits).")
    rows, md5 = split_rows(split, backbone)

    embeddings = np.load(config.embeddings_path(backbone), mmap_mode="r")
    if len(embeddings) != len(md5):
        raise ValueError(f"Embedding ({len(embeddings)}) ve index ({len(md5)}) satır sayısı uyuşmuyor.")
    X = np.array(embeddings[rows])  # yalnızca istenen satırların kopyası; eşleme hemen bırakılır
    del embeddings

    keep = set((rows + 1).tolist())  # +1: CSV başlık satırı
    index = pd.read_csv(config.embeddings_index_path(backbone), skiprows=lambda i: i != 0 and i not in keep)
    if not index["md5"].equals(md5.iloc[rows].reset_index(drop=True)):
        raise ValueError("Index satırları beklenen sırayla okunamadı.")
    index["split"] = split
    return X, index["label_id"].to_numpy(), index
