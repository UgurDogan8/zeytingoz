"""Streamlit'in "Örnek görüntüyle dene" görüntülerini TEST bölmesinden seçer: her sınıftan bir tane.

Son model test görüntülerini eğitimde görmediği için demo dürüst olur. Model kullanılmaz;
yalnızca görüntülerin zemini ölçülür (test bölmesinde değerlendirme yapılmaz).

Seçim kuralı (sabit, önceden belirlenmiş):
1. Zemin, görüntünün dış %8'lik çerçevesindeki piksellerin medyan HSV değerinden bulunur:
   - beyaz : doygunluk < 0,08 ve parlaklık >= 0,70  (beyaz / açık gri kâğıt)
   - ahşap : doygunluk >= 0,12 ve ton 10–60°       (ahşap masa)
   - diğer : geri kalan (ör. gölgeli gri zemin)
   Tüm veride "ahşap" kuralı 202 görüntü verir, %91'i sağlıklı: docs/on_isleme.md'deki
   ahşap masa kümesiyle (206 görüntü, %91 sağlıklı) örtüşür.
2. Öncelik beyaz > diğer. Ahşap zemin HİÇ seçilmez (arka plan kısayolu: "ahşap = sağlıklı").
3. Aynı öncelikteki adaylar md5'e göre sıralanır, seed (varsayılan config.SEED) ile biri seçilir.
   Belirtisi görünmeyen bir seçim --exclude <md5> ile atlanır; atlananlar da JSON'a yazılır.

Çıktı: <sınıf>.jpg dosyaları (ham dosyanın birebir kopyası, md5 doğrulanır) ve selection.json
(seçilen md5'ler, kural, eşikler, zemin sayıları). Hepsi hesaplanmadan hiçbir dosya yazılmaz.

Varsayılan klasör app/examples/. Geçici bölmede (ZEYTINGOZ_SPLITS_PATH) varsayılan
results/dev/app_examples/'tır ve app/examples/'a yazmak reddedilir.

Kullanım (gerçek splits.csv gelince):
    python scripts/select_app_examples.py
    python scripts/select_app_examples.py --exclude 72a78fe7964e90203040118b93e53e3d   # bu md5'i atla
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from zeytingoz import config  # noqa: E402
from zeytingoz.data import load_split  # noqa: E402
from zeytingoz.utils import get_logger  # noqa: E402

log = get_logger()
APP_EXAMPLES_DIR = config.ROOT / "app" / "examples"
SELECTION_JSON = "selection.json"

# Zemin sınıflaması (bkz. modül açıklaması). Eşikler tüm verideki kenar istatistiklerinden seçildi.
BORDER_FRAC = 0.08   # kenar çerçevesinin kalınlığı (kısa kenarın oranı)
THUMB_SIZE = 128     # hız için küçültülmüş görüntüde ölçülür
WHITE_MAX_SAT = 0.08
WHITE_MIN_VAL = 0.70
WOOD_MIN_SAT = 0.12
WOOD_HUE = (10.0, 60.0)  # derece
PREFERENCE = ["white", "other"]  # "wood" hiç seçilmez
BACKGROUND_TR = {"white": "beyaz", "other": "diğer", "wood": "ahşap"}

RULE_TEXT = (
    "Her sınıftan test bölmesinde bir görüntü. Zemin, dış %8'lik çerçevenin medyan HSV'sinden: "
    f"beyaz (doygunluk < {WHITE_MAX_SAT} ve parlaklık >= {WHITE_MIN_VAL}), "
    f"ahşap (doygunluk >= {WOOD_MIN_SAT} ve ton {WOOD_HUE[0]:g}-{WOOD_HUE[1]:g} derece), diğer. "
    "Öncelik beyaz > diğer; ahşap zemin hiç seçilmez. Aynı öncelikteki adaylar md5'e göre "
    "sıralanıp seed ile rastgele seçilir; --exclude ile verilen md5'ler atlanır."
)


def border_stats(path: Path) -> dict[str, float]:
    """Kenar çerçevesindeki piksellerin medyan tonu (derece), doygunluğu ve parlaklığı (0-1)."""
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        im.thumbnail((THUMB_SIZE, THUMB_SIZE))
        hsv = np.asarray(im.convert("HSV"), dtype=np.float32) / 255.0  # Pillow'da ton 0-255 = 0-360°
    h, w, _ = hsv.shape
    b = max(2, int(round(min(h, w) * BORDER_FRAC)))
    mask = np.zeros((h, w), dtype=bool)
    mask[:b], mask[-b:], mask[:, :b], mask[:, -b:] = True, True, True, True
    hue, sat, val = np.median(hsv[mask], axis=0)
    return {"hue": float(hue) * 360.0, "sat": float(sat), "val": float(val)}


def classify_background(hue: float, sat: float, val: float) -> str:
    if sat >= WOOD_MIN_SAT and WOOD_HUE[0] <= hue <= WOOD_HUE[1]:
        return "wood"
    if sat < WHITE_MAX_SAT and val >= WHITE_MIN_VAL:
        return "white"
    return "other"


def file_md5(path: Path) -> str:
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def measure(idx: pd.DataFrame, raw_dir: Path) -> pd.DataFrame:
    """Her aday için kenar istatistikleri ve zemin sınıfı."""
    missing = [p for p in idx["path"] if not (raw_dir / p).exists()]
    if missing:
        sys.exit(f"{raw_dir} altında {len(missing)} ham görüntü yok (ör. {missing[:3]}). "
                 "Önce prepare_data.py ile arşivleri çıkarın ya da --raw-dir verin.")
    stats = pd.DataFrame([border_stats(raw_dir / p) for p in idx["path"]], index=idx.index)
    out = pd.concat([idx, stats], axis=1)
    out["background"] = [classify_background(h, s, v) for h, s, v in zip(out["hue"], out["sat"], out["val"])]
    return out


def choose(candidates: pd.DataFrame, seed: int, exclude: set[str]) -> tuple[dict | None, int]:
    """Bir sınıfın adaylarından kurala göre seçim: (seçilen satır ya da None, kullanılan öncelik sırası)."""
    pool = candidates[~candidates["md5"].isin(exclude)].sort_values("md5")
    for rank, background in enumerate(PREFERENCE):
        tier = pool[pool["background"] == background]
        if len(tier):
            rng = np.random.default_rng(seed)
            return tier.iloc[int(rng.integers(len(tier)))].to_dict(), rank
    return None, -1


def _git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=config.ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "bilinmiyor"


def _inside(path: Path, parent: Path) -> bool:
    path, parent = Path(path).resolve(), Path(parent).resolve()
    return path == parent or parent in path.parents


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", type=Path, default=None,
                        help="Varsayılan app/examples/ (geçici bölmede results/dev/app_examples/)")
    parser.add_argument("--raw-dir", type=Path, default=config.RAW_DIR)
    parser.add_argument("--seed", type=int, default=config.SEED)
    parser.add_argument("--exclude", nargs="+", default=[], metavar="MD5",
                        help="Seçilmeyecek md5'ler (ör. belirtisi görünmeyen bir görüntü)")
    args = parser.parse_args(argv)

    dev = config.using_dev_split()
    out_dir = args.out_dir or (config.output_dir("app_examples") if dev else APP_EXAMPLES_DIR)
    if dev and _inside(out_dir, APP_EXAMPLES_DIR):
        sys.exit("Geçici bölmeyle app/examples/'a yazılmaz: örnekler gerçek test bölmesinden seçilmeli. "
                 "--out-dir vermeyin (varsayılan results/dev/app_examples/).")

    _, _, idx = load_split("test")  # yalnızca md5 / yol / sınıf; model değerlendirmesi yok
    exclude = set(args.exclude)
    unknown = exclude - set(idx["md5"])
    if unknown:
        log.warning(f"--exclude içindeki şu md5'ler test bölmesinde yok: {sorted(unknown)}")
    log.info(f"Test bölmesi: {len(idx)} görüntü; kenar zemini ölçülüyor{' [GEÇİCİ bölme]' if dev else ''}")
    measured = measure(idx, args.raw_dir)

    examples, counts, problems = {}, {}, []
    for cls in config.CLASSES:
        cand = measured[measured["label"] == cls]
        counts[cls] = {bg: int((cand["background"] == bg).sum()) for bg in BACKGROUND_TR}
        row, rank = choose(cand, args.seed, exclude)
        if row is None:
            problems.append(f"{cls}: beyaz ya da diğer zeminli aday yok ({counts[cls]}, atlanan: "
                            f"{len(exclude & set(cand['md5']))})")
            continue
        src = args.raw_dir / row["path"]
        if file_md5(src) != row["md5"]:
            problems.append(f"{cls}: {src} dosyasının md5'i index'teki {row['md5']} ile uyuşmuyor")
            continue
        examples[cls] = {
            "file": f"{cls}.jpg", "md5": row["md5"], "path": row["path"], "group_id": int(row["group_id"]),
            "background": row["background"], "fallback": rank > 0,
            "border_hue": round(row["hue"], 1), "border_sat": round(row["sat"], 3), "border_val": round(row["val"], 3),
        }
    if problems:
        sys.exit("Seçim tamamlanamadı; hiçbir dosya yazılmadı:\n  " + "\n  ".join(problems))

    out_dir.mkdir(parents=True, exist_ok=True)
    for cls, ex in examples.items():
        shutil.copyfile(args.raw_dir / ex["path"], out_dir / ex["file"])
    report = {
        "rule": RULE_TEXT,
        "thresholds": {"border_frac": BORDER_FRAC, "thumb_size": THUMB_SIZE, "white_max_sat": WHITE_MAX_SAT,
                       "white_min_val": WHITE_MIN_VAL, "wood_min_sat": WOOD_MIN_SAT, "wood_hue": list(WOOD_HUE)},
        "preference": PREFERENCE, "seed": args.seed, "excluded": sorted(exclude),
        "examples": examples, "background_counts": counts,
        "dev_split": dev, "split_file": str(config.SPLITS_PATH),
        "split_md5": file_md5(config.SPLITS_PATH),
        "git_commit": _git_commit(), "timestamp": datetime.now().isoformat(timespec="seconds"),
    }
    path = out_dir / SELECTION_JSON
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    for cls, ex in examples.items():
        note = " (beyaz aday yoktu)" if ex["fallback"] else ""
        log.info(f"{cls:16s} {ex['md5']}  {BACKGROUND_TR[ex['background']]} zemin{note}  {ex['path']}")
    log.info(f"Yazıldı: {out_dir} ({len(examples)} görüntü + {SELECTION_JSON})")
    if not dev:
        log.info("Görüntülere bakın: belirtisi görünmeyen olursa --exclude <md5> ile yeniden çalıştırın. "
                 "Sonra app/examples/README.md'deki tabloyu güncelleyin.")
    return report


if __name__ == "__main__":
    main()
