"""Yakın kopya gruplarını sürümlenmiş MD5 çiftleriyle birleştirir."""
from __future__ import annotations

import csv
import re
from pathlib import Path

import pandas as pd

from . import config

MANUAL_GROUP_MERGES_PATH = config.DATA_DIR / "manual_group_merges.csv"
MD5_PATTERN = re.compile(r"[0-9a-fA-F]{32}")


def apply_manual_group_merges(
    index: pd.DataFrame, merges_path: Path = MANUAL_GROUP_MERGES_PATH,
) -> pd.DataFrame:
    """Her çiftin mevcut gruplarını CSV sırasıyla keep_md5 grubunda birleştirir."""
    md5 = index["md5"].astype("string")
    if not md5.str.fullmatch(MD5_PATTERN, na=False).all():
        raise ValueError("Index'te eksik veya geçersiz MD5 var.")
    md5 = md5.str.lower()
    if not md5.is_unique:
        raise ValueError("Index'te yinelenen MD5 var.")

    groups = index.set_index(md5)["group_id"].copy()
    if groups.isna().any():
        raise ValueError("Index'te eksik group_id var.")

    with merges_path.open(encoding="utf-8", newline="") as handle:
        rows = csv.reader(handle)
        header = next(rows, None)
        md5_columns = ["keep_md5", "merge_md5"]
        if header not in (md5_columns, [*md5_columns, "reason"]):
            raise ValueError(f"{merges_path}: keep_md5,merge_md5[,reason] başlığı bekleniyor.")
        for row in rows:
            pair = row[:2]
            if len(row) != len(header) or not all(MD5_PATTERN.fullmatch(value) for value in pair):
                raise ValueError(f"{merges_path}:{rows.line_num}: Eksik veya geçersiz MD5 çifti.")
            keep, merge = (value.lower() for value in pair)
            if keep == merge:
                raise ValueError(f"{merges_path}:{rows.line_num}: İki farklı MD5 bekleniyor.")
            for value in (keep, merge):
                if value not in groups.index:
                    raise ValueError(f"{merges_path}:{rows.line_num}: MD5 index'te yok: {value}")
            keep_group, merge_group = groups.at[keep], groups.at[merge]
            if keep_group != merge_group:
                groups.loc[groups.eq(merge_group)] = keep_group

    return index.assign(group_id=groups.array)
