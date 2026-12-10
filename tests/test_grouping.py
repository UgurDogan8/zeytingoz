"""MD5 birleştirme kuralı ve A9 grup bütünlüğü."""
import hashlib

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from conftest import load_script
from zeytingoz import config
from zeytingoz.grouping import apply_manual_group_merges

KEEP_MD5 = "ced8c0aee2b92191968f621a3145e13c"
MERGE_MD5 = "c82eb7cbeae1409c4fc6db3c3c7f8543"
UNRELATED_MD5 = "a" * 32


@pytest.fixture
def index():
    return pd.DataFrame({
        "md5": [MERGE_MD5, UNRELATED_MD5, KEEP_MD5],
        "path": ["second.jpg", "other.jpg", "first.jpg"],
        "label": ["healthy", "aculus_olearius", "peacock_spot"],
        "label_id": [0, 1, 2],
        "group_id": [37, 18, 91],
    }, index=[20, 10, 30])


def test_registered_merge_follows_md5_and_preserves_other_values(index):
    original = index.copy(deep=True)
    expected = index.assign(group_id=[91, 18, 91])
    merged = apply_manual_group_merges(index)
    assert_frame_equal(expected, merged)
    assert_frame_equal(original, index)
    assert_frame_equal(merged, apply_manual_group_merges(index))
    assert_frame_equal(merged, apply_manual_group_merges(merged))


def test_merge_keeps_automatic_components_intact(index):
    index.loc[10, "group_id"] = index.loc[20, "group_id"]
    merged = apply_manual_group_merges(index)
    assert_frame_equal(merged, index.assign(group_id=[91, 91, 91]))


@pytest.mark.parametrize(("row", "message"), [
    (f"{KEEP_MD5},invalid", "geçersiz MD5"),
    (f"{KEEP_MD5},", "Eksik"),
    (f"{KEEP_MD5}", "Eksik"),
    (f"{KEEP_MD5},{'f' * 32}", "MD5 index'te yok"),
    (f"{KEEP_MD5},{KEEP_MD5.upper()}", "İki farklı MD5"),
])
def test_rejects_invalid_registry_without_mutating_index(index, tmp_path, row, message):
    rules = tmp_path / "merges.csv"
    rules.write_text(f"keep_md5,merge_md5\n{KEEP_MD5},{MERGE_MD5}\n{row}\n", encoding="utf-8")
    original = index.copy(deep=True)
    with pytest.raises(ValueError, match=message):
        apply_manual_group_merges(index, rules)
    assert_frame_equal(index, original)


@pytest.mark.parametrize("value", [None, "invalid", KEEP_MD5.upper()])
def test_rejects_missing_invalid_or_ambiguous_index_md5(index, value):
    index.loc[20, "md5"] = value
    with pytest.raises(ValueError, match="MD5"):
        apply_manual_group_merges(index)


def test_a9_split_keeps_merged_pair_and_other_groups_together():
    y = np.repeat(np.arange(3), 80)
    md5 = [hashlib.md5(str(i).encode()).hexdigest() for i in range(len(y))]
    md5[0], md5[2] = KEEP_MD5, MERGE_MD5
    index = pd.DataFrame({
        "md5": md5,
        "label": [config.CLASSES[label] for label in y],
        "label_id": y,
        "group_id": np.arange(len(y)) // 2,
    })
    corrected = apply_manual_group_merges(index)
    X = np.ones((len(y), 4), dtype=np.float32)
    split = load_script("make_splits").make_split(X, y, corrected)
    joined = corrected.merge(split, on="md5", validate="one_to_one")
    assert joined.groupby("group_id")["split"].nunique().eq(1).all()
    assert joined.loc[joined["md5"].isin([KEEP_MD5, MERGE_MD5]), "split"].nunique() == 1
