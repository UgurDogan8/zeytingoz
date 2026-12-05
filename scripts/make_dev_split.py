"""GEÇİCİ train/val/test bölmesi: gerçek splits.csv gelmeden script'leri denemek için.

Bölme kodu docs/Ömer_Görev_Rehberi.md'deki A9 koduyla BİREBİR aynıdır; tek fark çıktının
git dışındaki .cache/dev_splits.csv'ye yazılmasıdır. data/processed/splits.csv Ömer'in
görevidir; bu script oraya yazmayı reddeder.

Bu bölmeyle üretilen hiçbir sayı rapora girmez. Kullanım:
    python scripts/make_dev_split.py
    $env:ZEYTINGOZ_SPLITS_PATH = ".cache/dev_splits.csv"     # PowerShell; sonra script'leri çalıştırın
    export ZEYTINGOZ_SPLITS_PATH=.cache/dev_splits.csv        # bash
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from zeytingoz import config  # noqa: E402
from zeytingoz.data import load_embeddings  # noqa: E402


def make_split() -> pd.DataFrame:
    # --- A9 kodu (docs/Ömer_Görev_Rehberi.md), değiştirilmeden ---
    X, y, idx = load_embeddings()
    sgkf = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=config.SEED)
    fold = np.empty(len(idx), dtype=int)
    for k, (_, te) in enumerate(sgkf.split(X, y, groups=idx["group_id"])):
        fold[te] = k
    split = np.where(fold < 3, "test", np.where(fold < 6, "val", "train"))  # 3/20 test, 3/20 val
    # --- A9 sonu ---
    return pd.DataFrame({"md5": idx["md5"], "split": split, "label": idx["label"], "group_id": idx["group_id"]})


def main(argv: list[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=config.DEV_SPLITS_PATH)
    args = parser.parse_args(argv)

    if args.out.resolve() == config.DEFAULT_SPLITS_PATH.resolve():
        sys.exit("data/processed/splits.csv Ömer'in görevi; geçici bölme oraya yazılmaz.")

    df = make_split()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df[["md5", "split"]].to_csv(args.out, index=False)

    print(f"GEÇİCİ bölme yazıldı: {args.out}  (rapora girmez)")
    print("\nBölme oranları:")
    print(df["split"].value_counts(normalize=True).round(3).to_string())
    print("\nBölme x sınıf:")
    print(pd.crosstab(df["split"], df["label"], margins=True).to_string())
    leaked = int((df.groupby("group_id")["split"].nunique() > 1).sum())
    print(f"\nBirden fazla bölmeye düşen grup: {leaked}")
    return args.out


if __name__ == "__main__":
    main()
