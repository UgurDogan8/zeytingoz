"""A9: 20 gruplu katın 0–2'si test, 3–5'i val, 6–19'u train.

Yeniden üretimi kontrol etmek için --out ile ayrı bir çıktı yolu verin.
Varsayılan çıktı config.DEFAULT_SPLITS_PATH'tir; ZEYTINGOZ_SPLITS_PATH
çıktı yolunu değiştirmez. Var olan hiçbir dosyanın üzerine yazılmaz.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from zeytingoz import config  # noqa: E402
from zeytingoz.data import load_embeddings  # noqa: E402


def make_split(X: np.ndarray, y: np.ndarray, index: pd.DataFrame) -> pd.DataFrame:
    """Girdi sırasını koruyarak yalnızca md5/split sütunlarını üretir."""
    required = {"md5", "group_id", "label", "label_id"}
    if not required.issubset(index.columns):
        raise ValueError(f"Eksik sütunlar: {sorted(required - set(index.columns))}")
    if X.ndim != 2 or y.ndim != 1 or not len(index) or len(X) != len(index) or len(y) != len(index):
        raise ValueError("Embedding, label ve index boyutları uyuşmalı ve boş olmamalı.")
    if not np.isfinite(X).all():
        raise ValueError("Embedding içinde NaN/Inf var.")
    for column in required:
        if index[column].isna().any() or index[column].astype(str).str.strip().eq("").any():
            raise ValueError(f"Eksik değer: {column}")
    md5 = index["md5"].astype(str)
    if not md5.str.fullmatch(r"[0-9a-fA-F]{32}").all():
        raise ValueError("Geçersiz MD5 biçimi.")
    if md5.str.lower().duplicated().any():
        raise ValueError("Yinelenen MD5 var.")
    expected = index["label"].map(config.CLASS_TO_ID)
    if (expected.isna().any() or not np.array_equal(expected.to_numpy(), y)
            or not np.array_equal(index["label_id"].to_numpy(), y)):
        raise ValueError("Geçersiz etiket veya label/label_id/y uyumsuzluğu.")
    if set(y) != set(config.CLASS_TO_ID.values()):
        raise ValueError("Bütün sınıflar girdide bulunmalı.")
    if index["group_id"].nunique() < 20:
        raise ValueError("20-fold A9 için en az 20 group_id gerekli.")

    sgkf = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=config.SEED)
    fold = np.full(len(index), -1, dtype=int)
    assigned = np.zeros(len(index), dtype=int)
    for k, (_, te) in enumerate(sgkf.split(X, y, groups=index["group_id"])):
        fold[te] = k
        assigned[te] += 1
    if not np.all(assigned == 1):
        raise ValueError("Her görüntü tam olarak bir kata atanmalı.")
    split = np.where(fold < 3, "test", np.where(fold < 6, "val", "train"))
    result = pd.DataFrame({"md5": md5.to_numpy(), "split": split})
    grouped = pd.DataFrame({"group_id": index["group_id"].to_numpy(), "split": split})
    if grouped.groupby("group_id")["split"].nunique().gt(1).any():
        raise ValueError("Bölmeler arasında grup çakışması var.")
    if set(split) != {"train", "val", "test"}:
        raise ValueError("Train, val ve test boş olmamalı.")
    return result


def main(argv: list[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=config.DEFAULT_SPLITS_PATH)
    args = parser.parse_args(argv)
    if args.out.exists():
        parser.error(f"Dosya zaten var; üzerine yazılmaz: {args.out}")
    X, y, index = load_embeddings()
    result = make_split(X, y, index)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive create, eşzamanlı başka bir üreticinin dosyasını da korur.
    try:
        with args.out.open("x", encoding="utf-8", newline="") as handle:
            result.to_csv(handle, index=False, lineterminator="\n")
    except FileExistsError:
        parser.error(f"Dosya zaten var; üzerine yazılmaz: {args.out}")
    print(f"Yazıldı: {args.out}")
    print(f"SHA-256: {hashlib.sha256(args.out.read_bytes()).hexdigest()}")
    print(result["split"].value_counts().to_string())
    print((100 * result["split"].value_counts(normalize=True)).round(4).to_string())
    joined = index.merge(result, on="md5", validate="one_to_one")
    print(pd.crosstab(joined["split"], joined["label"]).to_string())
    print("Birden fazla bölmeye düşen grup: 0; kayıp görüntü: 0; yinelenen MD5: 0")
    return args.out


if __name__ == "__main__":
    main()
