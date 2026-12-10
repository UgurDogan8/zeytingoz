"""Öğrenme eğrisi ve doğrulama eğrisi: YALNIZCA train bölmesinde, 5 katlı gruplu CV ile.

- Öğrenme eğrisi: eğitim kümesi büyüdükçe eğitim ve doğrulama macro-F1'i (± std).
  Eğriler hâlâ yükseliyorsa daha fazla veri faydalı; aralık büyükse aşırı öğrenme var.
- Doğrulama eğrisi: modelin en etkili hiperparametresi tek başına değiştirilir
  (diğerleri --params'ta verildiği gibi sabit). Ezber / yetersiz öğrenme bölgelerini gösterir.

CV katları objective.cv_folds ile aynıdır (aramalarla aynı 5 gruplu kat).
Grafikler results/figures/ altına (geçici bölmede results/dev/figures/), sayısal değerler
aynı adla .csv olarak yanına yazılır.

Kullanım:
    python scripts/learning_curves.py --model svm --params '{"C": 10, "gamma": 0.0005}' --n-jobs 5
    python scripts/learning_curves.py --model logreg --params '{"C": 0.01}' --param C
"""
from __future__ import annotations

import argparse
from inspect import signature
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import learning_curve, validation_curve

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from zeytingoz import config  # noqa: E402
from zeytingoz.data import load_split  # noqa: E402
from zeytingoz.models import MODEL_LABELS, MODEL_NAMES, build_model, group_fit_params  # noqa: E402
from zeytingoz.objective import cv_folds  # noqa: E402
from zeytingoz.plotting import SERIES_COLORS, legend, save, style_axes  # noqa: E402
from zeytingoz.search_spaces import SPACE, Float, Int  # noqa: E402
from zeytingoz.utils import get_logger, set_seed  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402

log = get_logger()

# Her model için doğrulama eğrisinde değiştirilecek hiperparametre ve Pipeline içindeki adı.
VALIDATION_PARAM = {
    "logreg": ("C", "clf__C"),
    "svm": ("C", "clf__estimator__svc__C"),
    "rf": ("max_features", "clf__max_features"),
    "knn": ("n_neighbors", "clf__n_neighbors"),
    "hgb": ("learning_rate", "clf__learning_rate"),
    "mlp": ("alpha", "clf__alpha"),
}


def param_range(model: str, param: str, n: int) -> tuple[np.ndarray, bool]:
    """Arama uzayındaki aralıktan n değer; (değerler, log ölçek mi)."""
    dist = SPACE[model][param]
    if isinstance(dist, Float):
        values = np.geomspace(dist.low, dist.high, n) if dist.log else np.linspace(dist.low, dist.high, n)
        return values, dist.log
    if isinstance(dist, Int):
        raw = np.geomspace(dist.low, dist.high, n) if dist.log else np.linspace(dist.low, dist.high, n)
        return np.unique(np.round(raw).astype(int)), dist.log
    raise ValueError(f"{model}.{param} sayısal değil; doğrulama eğrisi için sayısal bir parametre seçin.")


def _band(ax, x, scores, color, label):
    mean, std = scores.mean(axis=1), scores.std(axis=1)
    ax.plot(x, mean, color=color, linewidth=2, marker="o", markersize=4, label=label)
    ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.15, linewidth=0)


def _curve_frame(x_name, x, train, val) -> pd.DataFrame:
    return pd.DataFrame({x_name: x, "train_f1_mean": train.mean(1), "train_f1_std": train.std(1),
                         "val_f1_mean": val.mean(1), "val_f1_std": val.std(1)})


def _curve_fit_kwargs(curve, model, groups) -> dict:
    fit_params = group_fit_params(model, groups)
    if not fit_params:
        return {}
    # scikit-learn 1.4'te fit_params, sonraki sürümlerde params kullanılır.
    key = "params" if "params" in signature(curve).parameters else "fit_params"
    return {key: fit_params, "error_score": "raise"}


def main(argv: list[str] | None = None) -> dict[str, Path]:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, choices=MODEL_NAMES)
    parser.add_argument("--params", type=json.loads, default=None, help="Sabit tutulacak hiperparametreler (JSON)")
    parser.add_argument("--param", default=None, help="Doğrulama eğrisinin parametresi (varsayılan: modele göre)")
    parser.add_argument("--sizes", type=int, default=8, help="Öğrenme eğrisindeki eğitim boyutu sayısı")
    parser.add_argument("--n-values", type=int, default=9, help="Doğrulama eğrisindeki değer sayısı")
    parser.add_argument("--n-jobs", type=int, default=1)
    args = parser.parse_args(argv)

    set_seed(config.SEED)
    params = dict(args.params or {})
    X, y, idx = load_split("train")  # val ve test KULLANILMAZ
    groups = idx["group_id"].to_numpy()
    folds = cv_folds(y, groups)
    fig_dir = config.output_dir("figures")
    label = MODEL_LABELS.get(args.model, args.model)
    note = " [GEÇİCİ bölme]" if config.using_dev_split() else ""
    log.info(f"{label} {params} | train: {len(y)} görüntü, 5 gruplu kat{note}")

    # --- Öğrenme eğrisi -------------------------------------------------------------
    # shuffle=True: index sırası sınıflara göre kümelendiği için ilk n örnek tek sınıf olabilirdi.
    model = build_model(args.model, dict(params), n_jobs=1)
    sizes, tr, va = learning_curve(
        model, X, y, groups=groups, cv=folds,
        train_sizes=np.linspace(0.1, 1.0, args.sizes), scoring="f1_macro", n_jobs=args.n_jobs,
        shuffle=True, random_state=config.SEED, **_curve_fit_kwargs(learning_curve, model, groups),
    )
    fig, ax = plt.subplots(figsize=(7, 4.5))
    _band(ax, sizes, tr, SERIES_COLORS[0], "Eğitim")
    _band(ax, sizes, va, SERIES_COLORS[1], "Doğrulama (CV)")
    style_axes(ax, f"Öğrenme eğrisi — {label}{note}", "Eğitim örneği sayısı", "Macro-F1")
    legend(ax, loc="lower right")
    out = {"learning_curve": save(fig, fig_dir / f"learning_curve_{args.model}.png")}
    _curve_frame("n_train", sizes, tr, va).to_csv(fig_dir / f"learning_curve_{args.model}.csv", index=False)

    # --- Doğrulama eğrisi -----------------------------------------------------------
    param = args.param or VALIDATION_PARAM[args.model][0]
    _, default_step = VALIDATION_PARAM[args.model]
    step_name = default_step.rsplit("__", 1)[0] + f"__{param}"
    values, log_scale = param_range(args.model, param, args.n_values)
    fixed = {k: v for k, v in params.items() if k != param}
    model = build_model(args.model, fixed, n_jobs=1)
    tr, va = validation_curve(
        model, X, y, param_name=step_name, param_range=values,
        groups=groups, cv=folds, scoring="f1_macro", n_jobs=args.n_jobs,
        **_curve_fit_kwargs(validation_curve, model, groups),
    )
    fig, ax = plt.subplots(figsize=(7, 4.5))
    _band(ax, values, tr, SERIES_COLORS[0], "Eğitim")
    _band(ax, values, va, SERIES_COLORS[1], "Doğrulama (CV)")
    if log_scale:
        ax.set_xscale("log")
    best = values[int(va.mean(axis=1).argmax())]
    ax.axvline(best, color=SERIES_COLORS[2], linestyle="--", linewidth=1, label=f"En iyi {param} = {best:.3g}".replace(".", ","))
    style_axes(ax, f"Doğrulama eğrisi — {label}, {param}{note}", f"{param}{' (log ölçek)' if log_scale else ''}",
               "Macro-F1")
    legend(ax, loc="lower right")
    out["validation_curve"] = save(fig, fig_dir / f"validation_curve_{args.model}_{param}.png")
    _curve_frame(param, values, tr, va).to_csv(fig_dir / f"validation_curve_{args.model}_{param}.csv", index=False)

    for path in out.values():
        log.info(f"Yazıldı: {path}")
    return out


if __name__ == "__main__":
    main()
