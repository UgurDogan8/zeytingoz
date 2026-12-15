"""Final modelin çekimser kalma eşiği: TRAIN ile eğitilir, yalnızca VAL'de seçilir. TEST HİÇ YÜKLENMEZ.

Final model: EfficientNet-B0 (dondurulmuş) + Lojistik Regresyon, Bayes seed 43 deneme 5
(parametreler results/g10/cv_plan.json'dan). Olasılıklar LogisticRegression'ın kendi
predict_proba'sıdır; ek kalibrasyon katmanı yoktur.

Önceden belirlenen kural: cevap verilen görüntülerde doğruluk >= 0,97 olan EN DÜŞÜK güven eşiği
(kuralı sağlayanlar içinde kapsamayı en çok tutan). Eşik adayları 0,40–0,99, adım 0,01.
Güven = en yüksek sınıf olasılığı; güven >= eşik ise cevap verilir.

Çıktılar:
    results/final/abstention_threshold.json      seçilen eşik, o eşikte val kapsama ve doğruluk
    results/final/abstention_curve_val.csv       tüm eşik adaylarında kapsama ve doğruluk
    results/figures/final_coverage_accuracy.png  kapsama–doğruluk grafiği (seçilen nokta işaretli)
Geçici bölmede (ZEYTINGOZ_SPLITS_PATH) aynı dosyalar results/dev/ altına yazılır.

Kullanım:
    python scripts/select_abstention_threshold.py
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from zeytingoz import config  # noqa: E402
from zeytingoz import holdout as H  # noqa: E402
from zeytingoz.calibration import coverage_accuracy, select_threshold  # noqa: E402
from zeytingoz.data import forbid_splits, load_split  # noqa: E402
from zeytingoz.models import MODEL_LABELS, build_model  # noqa: E402
from zeytingoz.plotting import SERIES_COLORS, TEXT_2, legend, save, style_axes  # noqa: E402
from zeytingoz.utils import get_logger, set_seed  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402

log = get_logger()


def _git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=config.ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "bilinmiyor"


def _pct(x: float) -> str:
    return f"%{x * 100:.1f}".replace(".", ",")


def plot_curve(curve: pd.DataFrame, threshold: float, title: str, path: Path) -> Path:
    """Sol: kapsama–doğruluk eğrisi; sağ: iki oran eşiğe göre. Seçilen nokta ikisinde de işaretli."""
    chosen = curve.loc[np.isclose(curve["threshold"], threshold)].iloc[0]
    label = f"Seçilen eşik {threshold:.2f}".replace(".", ",") + \
        f": kapsama {_pct(chosen['coverage'])}, doğruluk {_pct(chosen['accuracy'])}"
    target = f"Hedef doğruluk {_pct(H.ABSTENTION_TARGET)}"
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.6))

    left.plot(curve["coverage"], curve["accuracy"], color=SERIES_COLORS[0], linewidth=2, marker="o",
              markersize=3, label="Eşik adayları (0,40–0,99)")
    left.axhline(H.ABSTENTION_TARGET, color=TEXT_2, linestyle="--", linewidth=1, label=target)
    left.scatter([chosen["coverage"]], [chosen["accuracy"]], s=110, color=SERIES_COLORS[1], zorder=4,
                 edgecolor="white", linewidth=1.5, label=label)
    style_axes(left, "Kapsama–doğruluk (val)", "Kapsama (cevap verilen oran)", "Cevap verilenlerde doğruluk")
    left.invert_xaxis()  # soldan sağa eşik yükselir, kapsama düşer
    legend(left, loc="lower right")

    right.plot(curve["threshold"], curve["coverage"], color=SERIES_COLORS[0], linewidth=2, label="Kapsama")
    right.plot(curve["threshold"], curve["accuracy"], color=SERIES_COLORS[2], linewidth=2,
               label="Cevap verilenlerde doğruluk")
    right.axhline(H.ABSTENTION_TARGET, color=TEXT_2, linestyle="--", linewidth=1, label=target)
    right.axvline(threshold, color=SERIES_COLORS[1], linestyle="--", linewidth=1.2)
    right.scatter([threshold, threshold], [chosen["coverage"], chosen["accuracy"]], s=60,
                  color=SERIES_COLORS[1], zorder=4, label=f"Seçilen eşik {threshold:.2f}".replace(".", ","))
    style_axes(right, "Eşiğe göre kapsama ve doğruluk (val)", "Güven eşiği", "Oran")
    legend(right, loc="lower left")

    fig.suptitle(title, x=0.01, ha="left", fontsize=12)
    return save(fig, path)


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.parse_args(argv)

    set_seed(config.SEED)
    dev = config.using_dev_split()
    model_name, params, source = H.final_config()
    with forbid_splits("test"):  # test bu script'in hiçbir adımında yüklenemez
        X_tr, y_tr, _ = load_split("train")
        X_va, y_va, _ = load_split("val")
    note = " [GEÇİCİ bölme]" if dev else ""
    log.info(f"{MODEL_LABELS[model_name]} {params} | train {len(y_tr)}, val {len(y_va)}{note}")

    model = build_model(model_name, dict(params), seed=config.SEED)  # calibration=None: kendi predict_proba'sı
    model.fit(X_tr, y_tr)
    proba = model.predict_proba(X_va)

    curve = pd.DataFrame(coverage_accuracy(y_va, proba, H.ABSTENTION_THRESHOLDS))
    curve["n_answered"] = (curve["coverage"] * len(y_va)).round().astype(int)
    threshold = select_threshold({k: curve[k].to_numpy() for k in ("threshold", "coverage", "accuracy")},
                                 H.ABSTENTION_RULE, H.ABSTENTION_TARGET)

    out_dir = H.final_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    curve.to_csv(out_dir / "abstention_curve_val.csv", index=False)
    if threshold is None:
        sys.exit(f"Kural ({H.ABSTENTION_RULE_TEXT}) val'de hiçbir eşikte sağlanamadı; eşik yazılmadı.")

    chosen = curve.loc[np.isclose(curve["threshold"], threshold)].iloc[0]
    figure = plot_curve(curve, threshold, f"Çekimser kalma eşiği — {MODEL_LABELS[model_name]} (train'de eğitildi){note}",
                        config.output_dir("figures", "final_coverage_accuracy.png"))
    report = {
        "threshold": threshold,
        "rule": H.ABSTENTION_RULE,
        "target": H.ABSTENTION_TARGET,
        "rule_text": H.ABSTENTION_RULE_TEXT,
        "confidence": "en yüksek sınıf olasılığı; güven >= eşik ise cevap verilir, altındaysa çekimser",
        "candidates": {"start": float(H.ABSTENTION_THRESHOLDS[0]), "stop": float(H.ABSTENTION_THRESHOLDS[-1]),
                       "step": 0.01, "n": int(len(H.ABSTENTION_THRESHOLDS))},
        "val_coverage": float(chosen["coverage"]),
        "val_accuracy_answered": float(chosen["accuracy"]),
        "val_n_answered": int(chosen["n_answered"]),
        "val_n": int(len(y_va)),
        "val_accuracy_all": float((proba.argmax(axis=1) == y_va).mean()),
        "model": model_name, "params": params, "source": source,
        "calibration": f"{H.FINAL_CALIBRATION} (LogisticRegression.predict_proba)",
        "trained_on": "train", "n_train": int(len(y_tr)), "model_seed": config.SEED,
        "test_loaded": False,
        "dev_split": dev,
        "splits_sha256": H.content_sha256(config.SPLITS_PATH),
        "embeddings_sha256": H.content_sha256(config.embeddings_path()),
        "git_commit": _git_commit(),
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "outputs": {"curve": "abstention_curve_val.csv", "figure": "results/figures/final_coverage_accuracy.png"},
    }
    path = out_dir / H.ABSTENTION_NAME
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    log.info(f"Seçilen eşik {threshold:.2f} -> val kapsama {_pct(report['val_coverage'])} "
             f"({report['val_n_answered']}/{report['val_n']}), cevap verilenlerde doğruluk "
             f"{_pct(report['val_accuracy_answered'])}")
    log.info(f"Yazıldı: {path} | {figure}")
    return report


if __name__ == "__main__":
    main()
