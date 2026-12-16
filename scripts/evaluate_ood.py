"""OOD korumasının değerlendirmesi: VAL (gerçek yaprak, ID) ve data/ood/ (yaprak olmayan) skorları.

- Eşik app/ood_threshold.json'dan okunur (scripts/calibrate_ood.py); burada yeniden SEÇİLMEZ.
  OOD seti eşik seçiminde kullanılmaz. Val'in 95. persentili yalnızca bilgi için raporlanır.
- Alt kümeler dosya adı önekinden: telefon_, bitki_, nesne_ (data/ood/SOURCES.md); ayrıca toplam.
- Her OOD görüntüsü uygulamadaki yoldan geçer (Predictor.predict): ood_score, is_ood ve
  sınıflandırıcının tahmini + güveni. Sınıflandırıcı varsayılan model paketidir (ZEYTINGOZ_MODEL
  ya da final paket, model-v1); OOD skoru modelden bağımsızdır, tahmin sütunları değildir.
  Holdout'tan sonra final paketle üretilen tahmin sütunları KEŞİFSELDİR (ön kayıt dışı).
- --wood ile verilen görüntülerde (ahşap yüzey) tahmin edilen sınıf dağılımı ayrıca raporlanır:
  EDA'daki "ahşap masa -> ~%91 sağlıklı" arka plan kısayolunun kontrolü.
- Yanlış red oranı val'den ölçülür; seçili eşikte ~%1 tanım gereğidir (iyimser).
- TEST bölmesi yüklenmez (forbid_splits("test")).

Çıktılar (data/ood/ git dışıdır; yalnızca sayılar ve grafik repoya girer):
    results/ood/ood_eval.csv        alt küme başına AUROC, yakalama, yanlış red (+ p95 bilgi sütunları)
    results/ood/ood_wood.csv        ahşap yüzey vs diğer telefon fotoğraflarında sınıf dağılımı
    results/ood_predictions.csv     görüntü başına skor, karar ve sınıflandırıcı tahmini
    results/figures/ood_scores.png  val ve üç alt kümenin skor dağılımı, eşik çizgisiyle

Kullanım:
    python scripts/evaluate_ood.py
    python scripts/evaluate_ood.py --ood-dir data/ood --wood telefon_02 telefon_03 telefon_05 telefon_10
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from zeytingoz import config  # noqa: E402
from zeytingoz.data import forbid_splits, load_split  # noqa: E402
from zeytingoz.inference import Predictor, default_model_source  # noqa: E402
from zeytingoz.ood import INFO_PERCENTILE, OOD_SUBSETS, OODDetector, evaluate, ood_subset  # noqa: E402
from zeytingoz.plotting import GRID, TEXT, TEXT_2, save  # noqa: E402
from zeytingoz.utils import get_logger  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

log = get_logger()
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
WOOD_DEFAULT = ["telefon_02", "telefon_03", "telefon_05", "telefon_10"]
VAL_LABEL = "Zeytin yaprağı (val)"
# Kategorik slotlar sabit sırada (plotting.SERIES_COLORS + 4. slot); validate_palette.js'ten geçti.
PANEL_COLORS = {VAL_LABEL: "#257de0", "Telefon (oda içi)": "#f47230",
                "Başka bitki yaprağı": "#00b894", "Nesne / sahne": "#f2a600"}


def list_images(folder: Path) -> list[Path]:
    return sorted(p for p in Path(folder).rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)


def predict_files(paths: list[Path], predictor: Predictor, root: Path) -> pd.DataFrame:
    """Her görüntü için uygulamadaki tahmin; açılamayan dosyalar uyarıyla atlanır."""
    rows = []
    for path in paths:
        try:
            r = predictor.predict(path)
        except (OSError, SyntaxError, ValueError) as exc:
            log.warning(f"Atlandı (okunamadı): {path.name} — {exc}")
            continue
        rows.append({
            "file": path.relative_to(root).as_posix(),
            "subset": ood_subset(path.name),
            "ood_score": r["ood_score"],
            "is_ood": r["is_ood"],
            "pred_label": r["label"],
            "pred_label_tr": r["label_tr"],
            "confidence": r["confidence"],
            **{f"p_{cls}": r["probabilities"][cls] for cls in config.CLASSES},
        })
    return pd.DataFrame(rows)


def wood_table(preds: pd.DataFrame, wood_stems: list[str]) -> pd.DataFrame:
    """Ahşap yüzey fotoğrafları ile diğer telefon fotoğraflarında tahmin edilen sınıf dağılımı."""
    stems = preds["file"].map(lambda f: Path(f).stem)
    phone = preds["subset"] == OOD_SUBSETS["telefon_"]
    groups = {"Ahşap yüzey": stems.isin(wood_stems), "Diğer telefon": phone & ~stems.isin(wood_stems)}
    rows = []
    for name, mask in groups.items():
        part = preds[mask]
        counts = part["pred_label"].value_counts()
        rows.append({
            "group": name, "n": len(part), "files": " ".join(sorted(stems[mask])),
            **{f"n_{cls}": int(counts.get(cls, 0)) for cls in config.CLASSES},
            "share_healthy": float(counts.get("healthy", 0) / len(part)) if len(part) else np.nan,
            "mean_confidence": float(part["confidence"].mean()) if len(part) else np.nan,
            "n_is_ood": int(part["is_ood"].sum()),
        })
    return pd.DataFrame(rows)


def _tr(x: float, digits: int = 3) -> str:
    return f"{x:.{digits}f}".replace(".", ",")


def plot_scores(val_scores: np.ndarray, preds: pd.DataFrame, threshold: float, info_threshold: float,
                path: Path) -> Path:
    """Küçük çoklu histogram: her grup kendi panelinde, ortak x ekseni, eşik çizgileri her panelde."""
    series = {VAL_LABEL: np.asarray(val_scores)}
    for label in OOD_SUBSETS.values():
        scores = preds.loc[preds["subset"] == label, "ood_score"].to_numpy()
        if len(scores):
            series[label] = scores
    upper = max(max(s.max() for s in series.values()), threshold) * 1.04
    bins = np.linspace(0, upper, 50)
    fig, axes = plt.subplots(len(series), 1, figsize=(8, 1.7 * len(series) + 0.9), sharex=True)
    for ax, (label, scores) in zip(np.atleast_1d(axes), series.items()):
        ax.hist(scores, bins=bins, color=PANEL_COLORS.get(label, TEXT_2), edgecolor="white", linewidth=0.6)
        if label == VAL_LABEL:
            rate = f"%{np.mean(scores > threshold) * 100:.1f} yanlış red"
        else:
            rate = f"%{np.mean(scores > threshold) * 100:.0f} yakalandı"
        ax.set_title(f"{label} — n={len(scores)}, eşikte {rate}".replace(".", ","),
                     loc="left", fontsize=10, color=TEXT, pad=4)
        ax.axvline(threshold, color=TEXT, linewidth=1.3)
        ax.axvline(info_threshold, color=TEXT_2, linewidth=1.0, linestyle=(0, (4, 3)))
        ax.set_ylabel("Görüntü", color=TEXT_2, fontsize=9)
        ax.tick_params(colors=TEXT_2, labelsize=8, length=0)
        ax.grid(True, axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left", "bottom"):
            ax.spines[side].set_visible(False)
    # Çizgilerin açıklaması üst panelin boş sağ tarafında (val histogramının üstüne binmesin).
    handles = [Line2D([], [], color=TEXT, linewidth=1.3, label=f"Seçili eşik {_tr(threshold)} (val %99)"),
               Line2D([], [], color=TEXT_2, linewidth=1.0, linestyle=(0, (4, 3)),
                      label=f"Val %{INFO_PERCENTILE:g}: {_tr(info_threshold)} (yalnızca bilgi)")]
    np.atleast_1d(axes)[0].legend(handles=handles, loc="upper right", frameon=False, fontsize=8, labelcolor=TEXT)
    np.atleast_1d(axes)[-1].set_xlabel("OOD skoru: en yakın 10 train embedding'ine ortalama kosinüs uzaklığı",
                                       color=TEXT_2, fontsize=9)
    fig.suptitle("OOD skoru dağılımı — eşiğin sağı reddedilir", x=0.01, ha="left", fontsize=12, color=TEXT)
    return save(fig, path)


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ood-dir", type=Path, default=config.OOD_DIR)
    parser.add_argument("--threshold-file", type=Path, default=config.OOD_THRESHOLD_JSON)
    parser.add_argument("--model", default=None, help="Model paketi (varsayılan: default_model_source())")
    parser.add_argument("--wood", nargs="*", default=WOOD_DEFAULT, help="Ahşap yüzey görüntülerinin adları (uzantısız)")
    args = parser.parse_args(argv)

    paths = list_images(args.ood_dir) if args.ood_dir.exists() else []
    if not paths:
        sys.exit(f"{args.ood_dir} içinde görüntü yok; yaprak olmayan fotoğrafları oraya koyun.")

    with forbid_splits("test"):
        detector = OODDetector.from_threshold_file(args.threshold_file)
        X_va, _, _ = load_split("val")
        val_scores = detector.score(X_va)
        source = args.model or default_model_source()
        predictor = Predictor.load(source, ood=detector)
        preds = predict_files(paths, predictor, args.ood_dir)
    if preds.empty:
        sys.exit("Hiçbir OOD görüntüsü okunamadı.")
    info_threshold = float(np.percentile(val_scores, INFO_PERCENTILE))
    preds.insert(4, f"is_ood_p{INFO_PERCENTILE:g}", preds["ood_score"] > info_threshold)
    preds["model"] = f"{predictor.model_name} ({predictor.meta.get('purpose')})"

    table = evaluate(val_scores, preds["ood_score"].to_numpy(), preds["subset"].tolist(), detector.threshold)
    wood = wood_table(preds, args.wood)
    out_dir = config.output_dir("ood")
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "ood_eval.csv", index=False)
    wood.to_csv(out_dir / "ood_wood.csv", index=False)
    preds_path = config.output_dir() / "ood_predictions.csv"
    preds.to_csv(preds_path, index=False)
    fig = plot_scores(val_scores, preds, detector.threshold, info_threshold,
                      config.output_dir("figures") / "ood_scores.png")

    with pd.option_context("display.width", 200, "display.max_columns", 30, "display.float_format", "{:.4f}".format):
        log.info(f"Model: {preds['model'].iloc[0]} | eşik {detector.threshold:.4f} | "
                 f"val %{INFO_PERCENTILE:g}: {info_threshold:.4f}\n" + table.to_string(index=False))
        log.info("Ahşap yüzey kontrolü:\n" + wood.to_string(index=False))
    log.info(f"Yazıldı: {out_dir / 'ood_eval.csv'}, {out_dir / 'ood_wood.csv'}, {preds_path}, {fig}")
    return {"eval": table, "wood": wood, "predictions": preds}


if __name__ == "__main__":
    main()
