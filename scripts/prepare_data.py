"""Ham görüntüleri tarar, etiketler, kopyaları bulur ve data/processed/manifest.csv yazar.

Kullanım:
    python scripts/prepare_data.py                 # varsayılan: data/raw
    python scripts/prepare_data.py --raw-dir D:/zeytin/raw

Veri setindeki klasör → sınıf eşlemesi (sinanuguz/CNN_olive_dataset):
    Train1/Healthy, test/Healthy                 -> healthy
    Train2/aculus_olearius, test/aculus_olearius -> aculus_olearius
    train3/, train4/, test/olive_peacock_spot    -> peacock_spot
train3 ve train4 klasörlerinin adında sınıf geçmiyor; veri setinin 3. sınıfı
(halkalı leke) olarak kabul edilir.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from zeytingoz import config  # noqa: E402
from zeytingoz.utils import get_logger  # noqa: E402

IMAGE_EXTS = {".jpg", ".jpeg", ".png"}
log = get_logger()


def infer_label(rel_path: Path) -> str | None:
    parts = [p.lower() for p in rel_path.parts[:-1]]
    joined = "/".join(parts)
    if "healthy" in joined:
        return "healthy"
    if "aculus" in joined:
        return "aculus_olearius"
    if "peacock" in joined or any(p in {"train3", "train4"} for p in parts):
        return "peacock_spot"
    return None


def md5_of(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw-dir", type=Path, default=config.RAW_DIR)
    parser.add_argument("--out", type=Path, default=config.MANIFEST_PATH)
    args = parser.parse_args()

    raw_dir: Path = args.raw_dir.resolve()
    # Sıralama metin üzerinden: Windows'ta Path karşılaştırması büyük/küçük harfe duyarsız
    # ("test" < "Train1"), Linux'ta duyarlı. Path ile sıralarsak kopyalardan hangisinin
    # is_primary olacağı işletim sistemine göre değişir.
    files = sorted(
        (p for p in raw_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS),
        key=lambda p: p.relative_to(raw_dir).as_posix(),
    )
    if not files:
        sys.exit(f"{raw_dir} altında görüntü bulunamadı. README'deki 'Veriyi hazırlama' adımına bakın.")

    rows, skipped, broken = [], [], []
    for p in files:
        rel = p.relative_to(raw_dir)
        label = infer_label(rel)
        if label is None:
            skipped.append(rel.as_posix())
            continue
        try:
            with Image.open(p) as im:
                im.verify()
        except Exception:  # bozuk dosya
            broken.append(rel.as_posix())
            continue
        rows.append(
            {
                "path": rel.as_posix(),
                "label": label,
                "label_id": config.CLASS_TO_ID[label],
                "md5": md5_of(p),
                "orig_split": "test" if "test" in [q.lower() for q in rel.parts[:-1]] else "train",
            }
        )

    df = pd.DataFrame(rows)

    # Aynı içerik farklı etiketle geldiyse veri setinde tutarsızlık vardır: dur.
    conflicts = df.groupby("md5")["label"].nunique()
    if (conflicts > 1).any():
        bad = df[df["md5"].isin(conflicts[conflicts > 1].index)]
        sys.exit(f"Aynı görüntü farklı etiketlerle bulundu:\n{bad.to_string()}")

    df["n_copies"] = df.groupby("md5")["md5"].transform("size")
    df["is_primary"] = ~df.duplicated("md5", keep="first")  # her içerikten ilk kopya

    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)

    uniq = df[df["is_primary"]]
    cross = df.groupby("md5")["orig_split"].nunique().gt(1).sum()
    log.info(f"Toplam dosya: {len(df)} | tekil görüntü: {len(uniq)} | fazladan kopya: {len(df) - len(uniq)}")
    log.info(f"Orijinal train ile test arasında ortak olan görüntü: {cross}")
    log.info("Tekil görüntülerin sınıf dağılımı:\n" + uniq["label"].value_counts().to_string())
    if skipped:
        log.warning(f"Sınıfı anlaşılamayan {len(skipped)} dosya atlandı (ilk 5): {skipped[:5]}")
    if broken:
        log.warning(f"Açılamayan {len(broken)} dosya atlandı: {broken[:5]}")
    log.info(f"Yazıldı: {args.out}")


if __name__ == "__main__":
    main()
