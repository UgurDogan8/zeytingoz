"""KEŞİFSEL (ön kayıt dışı) hata analizi: resmî holdout'un yanlış ve çekimser test tahminleri.

Holdout sonuçlarına dokunmaz: results/holdout/test_predictions.csv yalnızca OKUNUR. Model yeniden
seçilmez, eşik değişmez; bu çıktılar hiçbir karara girmez.

Girdiler
- results/holdout/test_predictions.csv          resmî holdout tahminleri (tek kullanım çıktısı)
- results/data_review/outlier_review_decisions.csv  EDA arka plan kümesi (A = ahşap masa,
  B = koyu kenarlı gri zemin, boş = ana kütle, açık zemin; docs/on_isleme.md)
- results/data_review/image_statistics.csv      parlaklık (gri ton ortalaması), kontrast, keskinlik
  (FIND_EDGES varyansı; düşük = bulanık)
- data/processed/embeddings_*_index.csv         yakın kopya grubu büyüklüğü (group_id)
- models/final_logreg.joblib + data/raw/        Grad-CAM (final paket, holdout'ta eğitilen model)

Grad-CAM çizilmeden önce final paketin her görüntüde holdout olasılıklarını yeniden ürettiği
denetlenir; uyuşmazsa script durur (başka bir modelin ısı haritası gösterilmez).
Grad-CAM tahmin edilen sınıf içindir. OOD sayılan test görüntülerinde uygulama haritayı gizler;
burada analiz için yine çizilir ve başlıkta "OOD" yazar.

Çıktılar (results/error_analysis/):
    cases.csv                   20 tekil görüntü (17 yanlış ∪ 7 çekimser) ve öznitelikleri
    breakdown.csv               arka plan, parlaklık, keskinlik, grup büyüklüğü ve kaynak klasöre göre
                                hata dağılımı (betimsel; yanlış_grup = hatalı yakın kopya grubu sayısı)
    gallery_errors.png          17 yanlış sınıflanan görüntü: özgün + Grad-CAM
    gallery_abstained.png       7 çekimser görüntü: özgün + Grad-CAM
    peacock_to_healthy.png      halkalı leke -> sağlıklı karışıklığı (8 görüntü)

Kullanım:
    python scripts/error_analysis.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from zeytingoz import config  # noqa: E402
from zeytingoz.plotting import TEXT, TEXT_2, save  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402

PREDICTIONS = config.RESULTS_DIR / "holdout" / "test_predictions.csv"
HOLDOUT_METRICS = config.RESULTS_DIR / "holdout" / "metrics.json"
DECISIONS = config.RESULTS_DIR / "data_review" / "outlier_review_decisions.csv"
IMAGE_STATS = config.RESULTS_DIR / "data_review" / "image_statistics.csv"
OUT_DIR = config.RESULTS_DIR / "error_analysis"
EXPLORATORY = "Keşifsel (ön kayıt dışı)"
BACKGROUND_TR = {"A": "ahşap masa (küme A)", "B": "koyu kenarlı gri (küme B)", None: "açık zemin (ana kütle)"}
TERTILES_TR = ["düşük", "orta", "yüksek"]
PROBA_TOLERANCE = 1e-4


def load_cases(predictions: pd.DataFrame, decisions: pd.DataFrame, stats: pd.DataFrame,
               index: pd.DataFrame) -> pd.DataFrame:
    """Test tahminlerine arka plan, görüntü istatistikleri ve grup büyüklüğünü ekler (497 satır)."""
    group_size = index.groupby("group_id")["md5"].size().rename("group_size")
    df = (predictions
          .merge(decisions[["md5", "background_cluster"]], on="md5", how="left", validate="one_to_one")
          .merge(stats[["md5", "brightness", "contrast", "sharpness"]], on="md5", how="left", validate="one_to_one")
          .merge(group_size, left_on="group_id", right_index=True, how="left"))
    missing = df[["brightness", "sharpness", "group_size"]].isna().any(axis=1)
    if missing.any():
        raise ValueError(f"{int(missing.sum())} test görüntüsünün EDA istatistiği ya da grubu yok.")
    df["background"] = [BACKGROUND_TR[c if isinstance(c, str) else None] for c in df["background_cluster"]]
    df["wrong"] = df["y_true"] != df["y_pred"]
    df["abstained"] = ~df["answered"].astype(bool)
    df["peacock_to_healthy"] = (df["true_label"] == "peacock_spot") & (df["pred_label"] == "healthy")
    df["brightness_level"] = pd.qcut(df["brightness"], 3, labels=TERTILES_TR)
    df["sharpness_level"] = pd.qcut(df["sharpness"], 3, labels=TERTILES_TR)
    # Özgün arşivin üst klasörü (Train1, Train2, train3, train4, test): çekim oturumunun kaba göstergesi.
    df["source_folder"] = df["path"].str.split("/").str[0].str.lower()
    df["group_size_level"] = np.where(df["group_size"] > 1, "yakın kopya grubu (≥ 2)", "tek görüntü")
    return df


def breakdown(df: pd.DataFrame) -> pd.DataFrame:
    """Her faktör düzeyinde test görüntüsü, yanlış ve çekimser sayıları (betimsel; n küçük)."""
    factors = {"Arka plan": "background", "Parlaklık (test üçte biri)": "brightness_level",
               "Keskinlik (test üçte biri; düşük = bulanık)": "sharpness_level",
               "Yakın kopya grubu": "group_size_level",
               "Kaynak arşiv klasörü": "source_folder"}
    rows = []
    for factor, column in factors.items():
        for level, part in df.groupby(column, observed=True, sort=True):
            rows.append({
                "faktör": factor, "düzey": level, "n_test": len(part),
                "gerçek_sağlıklı_oranı": round(float((part["true_label"] == "healthy").mean()), 3),
                "yanlış": int(part["wrong"].sum()),
                # Yakın kopyalar bağımsız değil: aynı gruptaki hatalar tek bir "olay" sayılabilir.
                "yanlış_grup": int(part.loc[part["wrong"], "group_id"].nunique()),
                "hata_oranı": round(float(part["wrong"].mean()), 3),
                "çekimser": int(part["abstained"].sum()),
                "halkalı_leke→sağlıklı": int(part["peacock_to_healthy"].sum()),
            })
    return pd.DataFrame(rows)


def select_cases(df: pd.DataFrame) -> pd.DataFrame:
    """Yanlış ya da çekimser test görüntüleri (birleşim), en düşük güvenden başlayarak."""
    cases = df[df["wrong"] | df["abstained"]].sort_values(["wrong", "confidence"], ascending=[False, True])
    return cases.reset_index(drop=True)


# --- Grad-CAM ve galeriler ------------------------------------------------------------
def compute_heatmaps(cases: pd.DataFrame, bundle: Path, raw_dir: Path) -> dict[str, object]:
    """Final paketle her vakanın Grad-CAM'i; önce olasılıkların holdout'la aynı olduğu denetlenir."""
    from zeytingoz import gradcam
    from zeytingoz.inference import Predictor
    from zeytingoz.ood import OODDetector

    missing = [p for p in cases["path"] if not (raw_dir / p).exists()]
    if missing:
        sys.exit(f"{raw_dir} altında {len(missing)} ham görüntü yok (ör. {missing[:2]}).")
    predictor = Predictor.load(bundle, ood=OODDetector.from_threshold_file())
    if predictor.meta.get("purpose") != "final":
        sys.exit(f"{bundle} final paket değil (purpose={predictor.meta.get('purpose')}).")
    out = {}
    for row in cases.itertuples():
        result = predictor.predict(raw_dir / row.path)
        expected = np.array([getattr(row, f"proba_{c}") for c in config.CLASSES])
        actual = np.array([result["probabilities"][c] for c in config.CLASSES])
        if np.abs(actual - expected).max() > PROBA_TOLERANCE or abs(result["ood_score"] - row.ood_score) > PROBA_TOLERANCE:
            sys.exit(f"{row.path}: final paket holdout olasılıklarını yeniden üretmedi "
                     f"({actual.round(5)} != {expected.round(5)}); Grad-CAM çizilmedi.")
        # Uygulama OOD görüntüde haritayı gizler; analiz için yine de hesaplanır (başlıkta işaretli).
        out[row.md5] = gradcam.explain_gradcam(predictor, raw_dir / row.path, label=row.pred_label, is_ood=False)
    return out


def _title(row) -> str:
    tags = [t for t, on in (("YANLIŞ", row.wrong), ("ÇEKİMSER", row.abstained), ("OOD", row.is_ood)) if on]
    confidence = f"%{row.confidence * 100:.1f}".replace(".", ",")
    ood = f"{row.ood_score:.3f}".replace(".", ",")
    return (f"{' · '.join(tags)}\n"
            f"gerçek: {config.CLASS_LABELS_TR[row.true_label]}\n"
            f"tahmin: {config.CLASS_LABELS_TR[row.pred_label]} ({confidence})\n"
            f"OOD skoru {ood} · {row.background.split(' (')[0]}")


def gallery(cases: pd.DataFrame, heatmaps: dict, raw_dir: Path, title: str, path: Path, per_row: int = 4) -> Path:
    """Her vaka iki panel: özgün görüntü ve tahmin edilen sınıfın Grad-CAM'i."""
    from zeytingoz.features import load_image

    n = len(cases)
    rows = int(np.ceil(n / per_row))
    fig, axes = plt.subplots(rows, per_row * 2, figsize=(per_row * 4.4, rows * 3.3), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for i, row in enumerate(cases.itertuples()):
        r, c = divmod(i, per_row)
        image = load_image(raw_dir / row.path)
        image.thumbnail((320, 320))
        overlay = heatmaps[row.md5].overlay.copy()
        overlay.thumbnail((320, 320))
        axes[r, 2 * c].imshow(image)
        axes[r, 2 * c].set_title(_title(row), fontsize=7.5, color=TEXT, loc="left")
        axes[r, 2 * c + 1].imshow(overlay)
        axes[r, 2 * c + 1].set_title(f"Grad-CAM: {config.CLASS_LABELS_TR[row.pred_label]}\n{Path(row.path).name}",
                                     fontsize=7.5, color=TEXT_2, loc="left")
    fig.suptitle(f"{EXPLORATORY} · {title}", x=0.01, ha="left", fontsize=12, color=TEXT)
    return save(fig, path)


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw-dir", type=Path, default=config.RAW_DIR)
    parser.add_argument("--bundle", type=Path, default=config.FINAL_MODEL_PATH)
    parser.add_argument("--no-figures", action="store_true", help="Yalnızca tablolar (ham görüntü ve paket gerekmez)")
    args = parser.parse_args(argv)

    predictions = pd.read_csv(PREDICTIONS)
    metrics = json.loads(HOLDOUT_METRICS.read_text(encoding="utf-8"))
    if metrics["mode"] != "resmî" or len(predictions) != metrics["n_test"]:
        sys.exit("test_predictions.csv resmî holdout çıktısıyla uyuşmuyor.")
    df = load_cases(predictions, pd.read_csv(DECISIONS), pd.read_csv(IMAGE_STATS),
                    pd.read_csv(config.embeddings_index_path(), usecols=["md5", "group_id"]))
    cases = select_cases(df)
    table = breakdown(df)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    columns = ["md5", "path", "group_id", "group_size", "true_label", "pred_label", "confidence", "wrong",
               "abstained", "peacock_to_healthy", "ood_score", "is_ood", "background", "brightness", "contrast",
               "sharpness", "brightness_level", "sharpness_level", "source_folder"]
    cases[columns].to_csv(OUT_DIR / "cases.csv", index=False)
    table.to_csv(OUT_DIR / "breakdown.csv", index=False)
    print(f"{EXPLORATORY}: {int(df['wrong'].sum())} yanlış, {int(df['abstained'].sum())} çekimser, "
          f"birleşim {len(cases)} görüntü; halkalı leke -> sağlıklı {int(df['peacock_to_healthy'].sum())}")
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(table.to_string(index=False))

    if not args.no_figures:
        heatmaps = compute_heatmaps(cases, args.bundle, args.raw_dir)
        print(f"Final paket {len(cases)} görüntünün holdout olasılıklarını yeniden üretti (tolerans {PROBA_TOLERANCE}).")
        gallery(cases[cases["wrong"]], heatmaps, args.raw_dir,
                f"Yanlış sınıflanan test görüntüleri ({int(cases['wrong'].sum())})",
                OUT_DIR / "gallery_errors.png")
        gallery(cases[cases["abstained"]], heatmaps, args.raw_dir,
                "Çekimser kalınan test görüntüleri (güven < 0,57)", OUT_DIR / "gallery_abstained.png")
        gallery(cases[cases["peacock_to_healthy"]], heatmaps, args.raw_dir,
                f"Halkalı leke → sağlıklı karışıklığı ({int(cases['peacock_to_healthy'].sum())})", OUT_DIR / "peacock_to_healthy.png")
    print(f"Yazıldı: {OUT_DIR}")
    return {"cases": cases, "breakdown": table, "all": df}


if __name__ == "__main__":
    main()
