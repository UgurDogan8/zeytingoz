"""G09A sunum grafiklerini mevcut veri ve denetim kayıtlarından üretir."""

import argparse
import hashlib
from itertools import combinations
import json
from pathlib import Path
import sys

from matplotlib.figure import Figure
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from zeytingoz import config  # noqa: E402
from zeytingoz.data import load_embeddings  # noqa: E402

DATA = ROOT / "results" / "data_review"
FIGURES = ROOT / "results" / "figures" / "data_review"


def class_distribution(manifest):
    counts = pd.DataFrame({
        "raw_count": manifest["label"].value_counts(),
        "unique_count": manifest.loc[manifest["is_primary"], "label"].value_counts(),
    }).reindex(config.CLASSES)
    counts["unique_percent"] = counts["unique_count"] / counts["unique_count"].sum() * 100
    return counts.rename_axis("label")


def class_figure(counts):
    figure = Figure(figsize=(8, 4.6), layout="constrained")
    ax = figure.subplots()
    labels = [config.CLASS_LABELS_TR[label] for label in counts.index]
    bars = ax.bar(labels, counts["unique_count"], color=[config.CLASS_COLORS[label] for label in counts.index])
    annotations = []
    for count, percent in zip(counts["unique_count"], counts["unique_percent"]):
        count_tr = f"{count:,}".replace(",", ".")
        percent_tr = f"{percent:.2f}".replace(".", ",")
        annotations.append(f"{count_tr}  (%{percent_tr})")
    ax.bar_label(bars, labels=annotations, padding=5)
    ax.set(title="Tekil zeytin yapraklarının sınıf dağılımı", ylabel="Görüntü sayısı",
           ylim=(0, counts["unique_count"].max() * 1.15))
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    return figure


def draw_photo(ax, raw_dir, path, md5):
    source = raw_dir / path
    if hashlib.md5(source.read_bytes()).hexdigest() != md5:
        raise ValueError(f"Ham dosya MD5 doğrulaması başarısız: {path}")
    with Image.open(source) as image:
        ax.imshow(ImageOps.exif_transpose(image).convert("RGB"))
    ax.set_axis_off()


def extreme_figure(audit, stats, raw_dir):
    figure = Figure(figsize=(14, 8), layout="constrained")
    figure.get_layout_engine().set(hspace=0.17, h_pad=0.09)
    figure.suptitle("Görüntü ölçümlerindeki uç örnekler", fontsize=17, fontweight="bold")
    labels = [
        ("darkest", "En karanlık 5", "Parlaklık"),
        ("brightest", "En parlak 5", "Parlaklık"),
        ("blurriest", "En düşük keskinlik skorlu 5", "Kenar varyansı"),
    ]
    class_by_md5 = stats.set_index("md5")["label"]
    for (key, title, metric), axes in zip(labels, figure.subplots(3, 5)):
        for position, (ax, row) in enumerate(zip(axes, audit["a6"]["extremes"][key])):
            draw_photo(ax, raw_dir, row["path"], row["md5"])
            if position == 0:
                ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
            label = config.CLASS_LABELS_TR[class_by_md5[row["md5"]]]
            value = f'{row["value"]:.2f}'.replace(".", ",")
            ax.text(0.5, -0.04, f'{label} · {row["md5"][:8]}\n{metric} {value}',
                    transform=ax.transAxes, ha="center", va="top", fontsize=9)
    return figure


def duplicate_examples(manifest, stats, embeddings):
    exact, near = [], []
    cross_split = manifest.groupby("md5")["orig_split"].transform("nunique").eq(2)
    for label in ("healthy", "aculus_olearius"):
        rows = manifest.loc[cross_split & manifest["label"].eq(label)].sort_values(["md5", "path"])
        md5s = rows["md5"].drop_duplicates().iloc[:2]
        for md5 in md5s:
            pair = rows.loc[rows["md5"].eq(md5)].drop_duplicates("orig_split").set_index("orig_split")
            exact.append({"label": label, "md5": md5, "train_path": pair.at["train", "path"],
                          "test_path": pair.at["test", "path"]})

    pure_groups = stats.groupby("group_id")["label"].transform("nunique").eq(1)
    multi_groups = stats["group_id"].duplicated(keep=False)
    for label in config.CLASSES:
        candidates = stats.loc[pure_groups & multi_groups & stats["label"].eq(label)]
        group = candidates.loc[candidates["group_id"].eq(candidates["group_id"].min())]
        pairs = []
        for left, right in combinations(group.itertuples(), 2):
            first, second = embeddings[left.Index], embeddings[right.Index]
            cosine = float(np.dot(first, second) / (np.linalg.norm(first) * np.linalg.norm(second)))
            pairs.append((cosine, left, right))
        cosine, left, right = max(pairs, key=lambda pair: pair[0])
        if cosine <= config.NEAR_DUP_COS:
            raise ValueError(f"Örnek çift otomatik gruplama eşiğini aşmıyor: {left.group_id}")
        near.append({"label": label, "group_id": left.group_id, "cosine_similarity": cosine,
                     "left_md5": left.md5, "right_md5": right.md5,
                     "left_path": left.path, "right_path": right.path})
    return pd.DataFrame(exact), pd.DataFrame(near)


def duplicate_figure(examples, raw_dir, *, exact):
    figure = Figure(figsize=(8.2, len(examples) * 2.65), layout="constrained")
    heading = "Orijinal train/test arşivlerindeki birebir kopyalar" if exact else "Otomatik gruplamadan yakın kopya örnekleri"
    figure.suptitle(heading, fontsize=15, fontweight="bold")
    for axes, row in zip(figure.subplots(len(examples), 2, squeeze=False), examples.itertuples()):
        label = config.CLASS_LABELS_TR[row.label]
        if exact:
            photos = [(row.train_path, row.md5, "Kaynak train"), (row.test_path, row.md5, "Kaynak test")]
            description = f"{label} · Ortak MD5 {row.md5[:8]}"
        else:
            photos = [(row.left_path, row.left_md5, "Sol"), (row.right_path, row.right_md5, "Sağ")]
            cosine = f"{row.cosine_similarity:.4f}".replace(".", ",")
            description = f"{label} · Grup {row.group_id} · Kosinüs {cosine}"
        axes[0].set_title(description, loc="left", fontweight="bold", fontsize=10)
        for ax, (path, md5, side) in zip(axes, photos):
            draw_photo(ax, raw_dir, path, md5)
            ax.text(0.5, -0.04, f"{side} · {Path(path).name}\n{md5[:8]}",
                    transform=ax.transAxes, ha="center", va="top", fontsize=9)
    return figure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=config.RAW_DIR)
    args = parser.parse_args()
    manifest = pd.read_csv(config.MANIFEST_PATH)
    stats = pd.read_csv(DATA / "image_statistics.csv")
    embeddings, _, index = load_embeddings()
    pd.testing.assert_series_equal(stats["md5"], index["md5"])
    audit = json.loads((DATA / "raw_data_audit.json").read_text(encoding="utf-8"))

    counts = class_distribution(manifest)
    exact, near = duplicate_examples(manifest, stats, embeddings)
    figures = {
        "class_distribution": class_figure(counts),
        "extreme_images_contact_sheet": extreme_figure(audit, stats, args.raw_dir),
        "exact_duplicates": duplicate_figure(exact, args.raw_dir, exact=True),
        "near_duplicates": duplicate_figure(near, args.raw_dir, exact=False),
    }
    counts.to_csv(DATA / "class_distribution.csv", float_format="%.6f")
    exact.to_csv(DATA / "exact_duplicate_examples.csv", index=False)
    near.to_csv(DATA / "near_duplicate_examples.csv", index=False, float_format="%.8f")
    for name, figure in figures.items():
        figure.savefig(FIGURES / f"{name}.png", dpi=130, facecolor="white")


if __name__ == "__main__":
    main()
