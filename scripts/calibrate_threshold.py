"""Olasılık kalibrasyonu ve çekimser kalma eşiği: TRAIN ile eğitir, VAL'de değerlendirir. TEST KULLANILMAZ.

1. Kalibrasyon yöntemleri karşılaştırılır (models.build_model(calibration=...)):
   - none     : kalibrasyon yok. svm'de olasılıklar softmax(decision_function) (kalibre edilmemiş skor).
   - sigmoid  : ham sınıflandırıcıyı (svm'de iç SVC) saran TEK katman Platt kalibrasyonu
   - isotonic : aynı, izotonik regresyonla
   Kalibratörler train üzerinde gruplu CV katlarıyla fit edilir; val yalnızca ölçüm ve seçim içindir.
   Seçim: val'de en düşük ECE; fark 0,005'ten küçükse daha basit yöntem (none < sigmoid < isotonic).
2. Seçilen yöntem için kapsama–doğruluk eğrisi ve önceden belirlenmiş kuralla eşik:
   --rule accuracy --target 0.97  (varsayılan) doğruluk >= %97 olan EN DÜŞÜK eşik
   --rule coverage --target 0.90  kapsama >= %90 olan EN YÜKSEK eşik
3. Eşik ve gerekçesi results/calibration/abstain_threshold.json'a yazılır. Uygulama bu dosyayı OKUMAZ:
   config.ABSTAIN_THRESHOLD ön kayıttaki results/final/abstention_threshold.json'u (0,57) okur. Geçici bölmede çıktılar results/dev/calibration/ altına gider ve uygulamayı etkilemez.

Son model aynı kalibrasyonla paketlenmeli: evaluate_holdout.py --calibration <seçilen yöntem>.

Kullanım:
    python scripts/calibrate_threshold.py --model svm --params '{"C": 10, "gamma": 0.0005}'
    python scripts/calibrate_threshold.py --model svm --params '{"C": 10, "gamma": 0.0005}' --rule coverage --target 0.9
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, log_loss

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from zeytingoz import config  # noqa: E402
from zeytingoz.calibration import (  # noqa: E402
    RULES,
    coverage_accuracy,
    expected_calibration_error,
    multiclass_brier,
    reliability_table,
    select_threshold,
)
from zeytingoz.data import load_split  # noqa: E402
from zeytingoz.models import CALIBRATION_METHODS, MODEL_LABELS, MODEL_NAMES, build_model, group_fit_params  # noqa: E402
from zeytingoz.objective import cv_folds  # noqa: E402
from zeytingoz.plotting import SERIES_COLORS, TEXT_2, legend, save, style_axes  # noqa: E402
from zeytingoz.utils import get_logger, set_seed  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402

log = get_logger()
ECE_TIE = 0.005
METHOD_LABELS = {"none": "Kalibrasyonsuz", "sigmoid": "Sigmoid (Platt)", "isotonic": "İzotonik"}


def _git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=config.ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "bilinmiyor"


def choose_method(summary: dict[str, dict]) -> str:
    """En düşük ECE; ondan en fazla ECE_TIE kötü olan daha basit bir yöntem varsa o."""
    best = min(summary.values(), key=lambda s: s["ece"])["ece"]
    for method in CALIBRATION_METHODS:  # basitten karmaşığa
        if method in summary and summary[method]["ece"] <= best + ECE_TIE:
            return method
    raise AssertionError("ulaşılamaz")


def plot_reliability(results: dict, n_bins: int, title: str, path: Path) -> Path:
    methods = list(results)
    fig, axes = plt.subplots(2, len(methods), figsize=(4.2 * len(methods), 6.2),
                             gridspec_kw={"height_ratios": [3, 1]}, squeeze=False)
    for j, method in enumerate(methods):
        r = results[method]
        table = r["reliability"]
        ax = axes[0, j]
        ax.plot([0, 1], [0, 1], color=TEXT_2, linestyle="--", linewidth=1, label="Mükemmel kalibrasyon")
        conf = [b["confidence"] for b in table]
        acc = [b["accuracy"] for b in table]
        ax.plot(conf, acc, color=SERIES_COLORS[0], linewidth=1.5, label="Model")
        # Nokta alanı kutudaki örnek sayısıyla orantılı: az örnekli kutular yanıltmasın
        sizes = [12 + 300 * b["n"] / len(r["confidence"]) for b in table]
        ax.scatter(conf, acc, s=sizes, color=SERIES_COLORS[0], zorder=3)
        ece = f"{r['ece']:.3f}".replace(".", ",")
        style_axes(ax, f"{METHOD_LABELS[method]} — ECE {ece}", "Ortalama güven (nokta boyu = örnek sayısı)", "Doğruluk")
        ax.set_xlim(0.3, 1.0)
        ax.set_ylim(0.0, 1.02)
        legend(ax, loc="upper left")
        hist = axes[1, j]
        hist.hist(r["confidence"], bins=n_bins, range=(0, 1), color=SERIES_COLORS[1], alpha=0.8)
        style_axes(hist, "", "Güven (en yüksek olasılık)", "Örnek")
        hist.set_xlim(0.3, 1.0)
    fig.suptitle(title, x=0.01, ha="left", fontsize=12)
    return save(fig, path)


def plot_coverage(curve: dict, threshold: float | None, method: str, title: str, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(curve["threshold"], curve["coverage"], color=SERIES_COLORS[0], linewidth=2, label="Kapsama (cevap oranı)")
    ax.plot(curve["threshold"], curve["accuracy"], color=SERIES_COLORS[1], linewidth=2,
            label="Cevap verilenlerde doğruluk")
    if threshold is not None:
        i = int(np.argmin(np.abs(curve["threshold"] - threshold)))
        lbl = (f"Seçilen eşik {threshold:.2f}: kapsama %{curve['coverage'][i] * 100:.1f}, "
               f"doğruluk %{curve['accuracy'][i] * 100:.1f}").replace(".", ",")
        ax.axvline(threshold, color=SERIES_COLORS[2], linestyle="--", linewidth=1.2, label=lbl)
    style_axes(ax, f"{title} — {METHOD_LABELS[method]}", "Güven eşiği", "Oran")
    legend(ax, loc="lower left")
    return save(fig, path)


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, choices=MODEL_NAMES)
    parser.add_argument("--params", type=json.loads, default=None)
    parser.add_argument("--methods", nargs="+", default=CALIBRATION_METHODS, choices=CALIBRATION_METHODS)
    parser.add_argument("--rule", default="accuracy", choices=RULES)
    parser.add_argument("--target", type=float, default=0.97)
    parser.add_argument("--bins", type=int, default=15)
    args = parser.parse_args(argv)

    set_seed(config.SEED)
    params = dict(args.params or {})
    dev = config.using_dev_split()
    out_dir = config.output_dir("calibration")
    X_tr, y_tr, idx_tr = load_split("train")
    X_va, y_va, _ = load_split("val")  # TEST bölmesi bu script'te hiç yüklenmez
    groups = idx_tr["group_id"].to_numpy()
    cv_kwargs = {} if args.model == "svm" else {"calibration_cv": cv_folds(y_tr, groups)}
    label = MODEL_LABELS.get(args.model, args.model)
    note = " [GEÇİCİ bölme]" if dev else ""
    log.info(f"{label} {params} | train {len(y_tr)}, val {len(y_va)}{note}")

    results: dict[str, dict] = {}
    for method in args.methods:
        model = build_model(args.model, dict(params), calibration=method, **cv_kwargs)
        model.fit(X_tr, y_tr, **group_fit_params(model, groups))
        proba = model.predict_proba(X_va)
        source = getattr(model.named_steps["clf"], "proba_source", "predict_proba")
        results[method] = {
            "proba_source": source,
            "ece": expected_calibration_error(y_va, proba, args.bins),
            "log_loss": float(log_loss(y_va, proba, labels=list(range(len(config.CLASSES))))),
            "brier": multiclass_brier(y_va, proba),
            "accuracy": float(accuracy_score(y_va, proba.argmax(axis=1))),
            "reliability": reliability_table(y_va, proba, args.bins),
            "confidence": proba.max(axis=1),
            "proba": proba,
        }
        log.info(f"  {method:8s} ECE {results[method]['ece']:.4f} | log-loss {results[method]['log_loss']:.4f} | "
                 f"doğruluk {results[method]['accuracy']:.4f} | olasılık kaynağı: {source}")

    chosen = choose_method(results)
    curve = coverage_accuracy(y_va, results[chosen]["proba"])
    threshold = select_threshold(curve, args.rule, args.target)

    figs = {
        "reliability": plot_reliability(results, args.bins, f"Güvenilirlik diyagramı (val) — {label}{note}",
                                        out_dir / f"reliability_{args.model}.png"),
        "coverage": plot_coverage(curve, threshold, chosen, f"Kapsama–doğruluk (val) — {label}{note}",
                                  out_dir / f"coverage_accuracy_{args.model}.png"),
    }
    pd.DataFrame(curve).to_csv(out_dir / f"coverage_accuracy_{args.model}.csv", index=False)

    if threshold is None:
        sys.exit(f"Kural ({args.rule} >= {args.target}) val'de hiçbir eşikte sağlanamadı; eşik yazılmadı. "
                 f"Grafikler: {out_dir}. Hedefi ya da kuralı gözden geçirin.")

    i = int(np.argmin(np.abs(curve["threshold"] - threshold)))
    report = {
        "threshold": threshold,
        "rule": args.rule,
        "target": args.target,
        "rule_text": ("cevap verilen örneklerde doğruluk >= hedef olan en düşük eşik" if args.rule == "accuracy"
                      else "kapsama >= hedef olan en yüksek eşik"),
        "val_coverage": float(curve["coverage"][i]),
        "val_accuracy_answered": float(curve["accuracy"][i]),
        "calibration": chosen,
        "calibration_choice": f"val'de en düşük ECE (fark < {ECE_TIE} ise daha basit yöntem)",
        "methods": {m: {k: r[k] for k in ("proba_source", "ece", "log_loss", "brier", "accuracy")}
                    for m, r in results.items()},
        "model": args.model, "params": params, "dev_split": dev,
        "split_file": str(config.SPLITS_PATH),
        "split_md5": hashlib.md5(Path(config.SPLITS_PATH).read_bytes()).hexdigest(),
        "n_train": int(len(y_tr)), "n_val": int(len(y_va)),
        "git_commit": _git_commit(), "timestamp": datetime.now().isoformat(timespec="seconds"),
    }
    path = out_dir / "abstain_threshold.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    log.info(f"Seçilen kalibrasyon: {chosen} | eşik {threshold:.2f} -> val kapsama %{report['val_coverage'] * 100:.1f}, "
             f"doğruluk %{report['val_accuracy_answered'] * 100:.1f}")
    log.info(f"Yazıldı: {path} | {', '.join(str(p) for p in figs.values())}")
    log.info(f"Son model aynı kalibrasyonla paketlenmeli: evaluate_holdout.py --calibration {chosen}")
    return report


if __name__ == "__main__":
    main()
