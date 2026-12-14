"""Model seçimine veri: val_comparison'daki dondurulmuş adayların kalibrasyonu ve öğrenme eğrileri.

TEST HİÇBİR ADIMDA YÜKLENMEZ. Adaylar compare_on_val.py --best-of ile AYNI yoldan seçilir
(üç yöntemin tüm denemeleri içinde train-CV macro-F1'i en yüksek konfigürasyon) ve
results/model_selection/val_comparison.csv'deki parametre ve kaynakla birebir eşleştiği
doğrulanır; eşleşmezse durur. Model seed'i config.SEED (CV ve compare_on_val ile aynı).

1. Kalibrasyon (forbid_splits("test")): her aday train'de eğitilir, val olasılıklarıyla
   ECE (--bins eşit genişlikte kutu, en yüksek olasılık üzerinden), çok sınıflı Brier skoru
   (sınıflar üzerinden toplam), log-loss ve güvenilirlik diyagramı. Model, compare_on_val'daki
   gibi kurulur (SVM: gruplu sigmoid kalibrasyonu; diğerleri kendi olasılıkları). Ek olarak
   güven eşiğine göre kapsama (cevap verilen oran) ve cevap verilenlerde doğruluk. EŞİK SEÇİLMEZ.
   - results/model_selection/calibration_val.csv, calibration_val_bins.csv,
     coverage_accuracy_val.csv
   - results/figures/calibration_candidates.png, coverage_accuracy_candidates.png
2. Öğrenme eğrileri (forbid_splits("val", "test")): yalnızca train, aramalarla aynı 5 gruplu kat
   (objective.cv_folds) ve aynı eğitim düzeni (model seed'i, tek iş parçacıklı BLAS,
   proba.argmax ile macro-F1). Her katın eğitim kısmından sınıf oranlarını koruyan, iç içe
   (%10 ⊂ %25 ⊂ ...) ve seed'li alt kümeler; örnek sırası korunur. %100 noktası bu yüzden
   aramadaki train-CV skorunu birebir tekrar eder (CSV'de hpo_cv_f1 ile kontrol edilir).
   Eğitim ve CV macro-F1, katlar üzerinden ortalama ± std (ddof=0).
   - results/figures/learning_curves_candidates.png ve .csv

Kullanım:
    python scripts/analyze_candidates.py --models mlp logreg svm --n-jobs 5
    python scripts/analyze_candidates.py --models mlp logreg svm --parts learning --n-jobs 5
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config
from sklearn.metrics import f1_score, log_loss
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from zeytingoz import config  # noqa: E402
from zeytingoz.calibration import (  # noqa: E402
    THRESHOLD_GRID,
    coverage_accuracy,
    expected_calibration_error,
    multiclass_brier,
    reliability_table,
)
from zeytingoz.data import forbid_splits, load_split  # noqa: E402
from zeytingoz.metrics import compute_metrics  # noqa: E402
from zeytingoz.models import MODEL_LABELS, MODEL_NAMES, build_model, group_fit_params  # noqa: E402
from zeytingoz.objective import MODEL_N_JOBS, NATIVE_THREADS, cv_folds  # noqa: E402
from zeytingoz.plotting import SERIES_COLORS, TEXT_2, legend, save, style_axes  # noqa: E402
from zeytingoz.utils import get_logger, set_seed  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402

log = get_logger()
PARTS = ("calibration", "learning")
DEFAULT_FRACTIONS = (0.10, 0.25, 0.50, 0.75, 1.00)
F1_TOLERANCE = 1e-6


def _compare_module():
    spec = importlib.util.spec_from_file_location("analyze_candidates_compare", Path(__file__).with_name("compare_on_val.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _label(model: str) -> str:
    return MODEL_LABELS.get(model, model)


def _comma(x: float, digits: int = 3) -> str:
    return f"{x:.{digits}f}".replace(".", ",")


# --- Adaylar ------------------------------------------------------------------------------------
def load_candidates(models: list[str], max_trials: int | None = None) -> list[dict]:
    """compare_on_val ile aynı seçim; val_comparison.csv'deki satırla parametre ve kaynak aynı olmalı."""
    cmp = _compare_module()
    path = config.output_dir("model_selection") / "val_comparison.csv"
    if not path.exists():
        sys.exit(f"{path} yok. Önce: python scripts/compare_on_val.py --best-of {' '.join(models)}")
    table = pd.read_csv(path).set_index("name")
    candidates = []
    for b in cmp.best_configs(models, max_trials=max_trials).itertuples():
        params = json.loads(b.params)
        name = f"{_label(b.model)} (dondurulmuş)"
        source = f"{b.method} seed {b.seed} deneme {b.trial}"
        params_text = json.dumps(params, ensure_ascii=False, sort_keys=True)
        if name not in table.index:
            sys.exit(f"{path}: '{name}' satırı yok; val karşılaştırmasını bu adaylarla yeniden üretin.")
        row = table.loc[name]
        if row["params"] != params_text or row["source"] != source:
            sys.exit(f"{name}: val_comparison.csv'deki konfigürasyon ({row['source']} {row['params']}) "
                     f"arama sonuçlarındaki en iyiyle ({source} {params_text}) aynı değil.")
        candidates.append({"model": b.model, "name": _label(b.model), "params": params, "source": source,
                           "params_text": params_text, "val_f1_reported": float(row["f1_macro_mean"]),
                           "hpo_cv_f1": float(b.f1_macro_mean)})
    return candidates


# --- 1. Kalibrasyon ve kapsama–doğruluk (val) ---------------------------------------------------
def calibration_part(candidates: list[dict], n_bins: int) -> dict[str, Path]:
    X_tr, y_tr, idx_tr = load_split("train")
    X_va, y_va, _ = load_split("val")
    groups = idx_tr["group_id"].to_numpy()
    rows, bins, curves, results = [], [], [], {}
    for c in candidates:
        pipe = build_model(c["model"], dict(c["params"]), seed=config.SEED)
        pipe.fit(X_tr, y_tr, **group_fit_params(pipe, groups))
        proba = pipe.predict_proba(X_va)
        pred = pipe.classes_[proba.argmax(1)]
        f1 = float(f1_score(y_va, pred, average="macro"))
        if abs(f1 - c["val_f1_reported"]) > F1_TOLERANCE:
            log.warning(f"{c['name']}: val macro-F1 {f1:.6f}, val_comparison.csv'de {c['val_f1_reported']:.6f}; "
                        "model birebir aynı yeniden üretilemedi.")
        conf = proba.max(1)
        clf = pipe.named_steps["clf"]
        rows.append({
            "model": c["model"], "name": c["name"], "source": c["source"], "params": c["params_text"],
            "proba_source": getattr(clf, "proba_source", type(clf).__name__ + ".predict_proba"),
            "n_val": len(y_va), "n_bins": n_bins,
            "ece": expected_calibration_error(y_va, proba, n_bins),
            "brier": multiclass_brier(y_va, proba),
            "log_loss": float(log_loss(y_va, proba, labels=list(range(len(config.CLASSES))))),
            "accuracy": float((pred == y_va).mean()), "f1_macro": f1,
            "mean_confidence": float(conf.mean()),
        })
        table = reliability_table(y_va, proba, n_bins)
        bins += [{"model": c["model"], **b} for b in table]
        curve = coverage_accuracy(y_va, proba, THRESHOLD_GRID)
        curves.append(pd.DataFrame({"model": c["model"], **curve,
                                    "n_answered": [int((conf >= t).sum()) for t in curve["threshold"]]}))
        results[c["model"]] = {"reliability": table, "confidence": conf, "curve": curve, **rows[-1]}
        log.info(f"{c['name']}: ECE {rows[-1]['ece']:.4f} | Brier {rows[-1]['brier']:.4f} | "
                 f"log-loss {rows[-1]['log_loss']:.4f} | doğruluk {rows[-1]['accuracy']:.4f}")

    out = config.output_dir("model_selection")
    out.mkdir(parents=True, exist_ok=True)
    fig_dir = config.output_dir("figures")
    note = " [GEÇİCİ bölme]" if config.using_dev_split() else ""
    paths = {
        "calibration_csv": out / "calibration_val.csv",
        "bins_csv": out / "calibration_val_bins.csv",
        "coverage_csv": out / "coverage_accuracy_val.csv",
    }
    pd.DataFrame(rows).to_csv(paths["calibration_csv"], index=False)
    pd.DataFrame(bins).to_csv(paths["bins_csv"], index=False)
    pd.concat(curves, ignore_index=True).to_csv(paths["coverage_csv"], index=False)
    paths["calibration_png"] = plot_calibration(results, n_bins, len(y_va), note, fig_dir / "calibration_candidates.png")
    paths["coverage_png"] = plot_coverage(results, note, fig_dir / "coverage_accuracy_candidates.png")
    return paths


def plot_calibration(results: dict, n_bins: int, n_val: int, note: str, path: Path) -> Path:
    fig, (ax, hist) = plt.subplots(2, 1, figsize=(7.5, 7.2), gridspec_kw={"height_ratios": [3, 1.3]}, sharex=True)
    ax.plot([0, 1], [0, 1], color=TEXT_2, linestyle="--", linewidth=1, label="Mükemmel kalibrasyon")
    edges = np.linspace(0, 1, n_bins + 1)
    for color, (model, r) in zip(SERIES_COLORS, results.items()):
        conf = [b["confidence"] for b in r["reliability"]]
        acc = [b["accuracy"] for b in r["reliability"]]
        # Az görüntülü kutular (1-5 örnek) 0 ile 1 arasında sıçrar: nokta alanı kutudaki görüntü
        # sayısıyla orantılı, çizgi ince ve soluk; göz büyük kutulara gitsin.
        ax.plot(conf, acc, color=color, linewidth=1.2, alpha=0.5)
        ax.scatter(conf, acc, s=[10 + 400 * b["n"] / n_val for b in r["reliability"]], color=color, zorder=3,
                   edgecolors="white", linewidths=1,
                   label=f"{r['name']} — ECE {_comma(r['ece'])}, Brier {_comma(r['brier'])}")
        hist.hist(r["confidence"], bins=edges, histtype="step", linewidth=2, color=color, label=r["name"])
    style_axes(ax, f"Güvenilirlik diyagramı (val, {n_val} görüntü, {n_bins} kutu){note}",
               "", "Kutudaki doğruluk (nokta alanı = kutudaki görüntü sayısı)")
    ax.set_ylim(0.0, 1.04)
    legend(ax, loc="lower right", markerscale=0.6)
    style_axes(hist, "", "Güven (en yüksek sınıf olasılığı)", "Görüntü (log)")
    hist.set_yscale("log")
    hist.set_xlim(1 / len(config.CLASSES), 1.0)
    return save(fig, path)


def plot_coverage(results: dict, note: str, path: Path) -> Path:
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.3), sharex=True)
    for color, r in zip(SERIES_COLORS, results.values()):
        curve = r["curve"]
        left.plot(curve["threshold"], curve["coverage"], color=color, linewidth=2, label=r["name"])
        right.plot(curve["threshold"], curve["accuracy"], color=color, linewidth=2, label=r["name"])
    style_axes(left, f"Kapsama: cevap verilen görüntü oranı (val){note}", "Güven eşiği", "Kapsama")
    style_axes(right, "Cevap verilen görüntülerde doğruluk (val)", "Güven eşiği", "Doğruluk")
    legend(left, loc="lower left")
    fig.text(0.01, 0.005, "Eşik seçilmedi: seçim model kararından sonra, yalnızca seçilen model için yapılır.",
             color=TEXT_2, fontsize=8)
    return save(fig, path)


# --- 2. Öğrenme eğrileri (yalnızca train) -------------------------------------------------------
def nested_subsets(y_train: np.ndarray, fractions: list[float], seed: int) -> dict[float, np.ndarray]:
    """Katın eğitim kısmı içinde (yerel indeksler) her oran için sınıf oranlarını koruyan, iç içe alt küme.

    Her sınıfın indeksleri seed'le bir kez karıştırılır; oran f için her sınıftan ilk round(f * n_c)
    (en az 1) alınır. Böylece küçük alt küme büyüğün içindedir. Dönen indeksler sıralıdır (örnek sırası
    korunur); f = 1 tüm eğitim kısmıdır.
    """
    rng = np.random.default_rng(seed)
    perms = {c: rng.permutation(np.flatnonzero(y_train == c)) for c in np.unique(y_train)}
    out = {}
    for f in fractions:
        take = [perm[: max(1, int(round(f * len(perm))))] for perm in perms.values()]
        out[f] = np.sort(np.concatenate(take))
    return out


def _fit_subset(model_name, params, X, y, groups, train_idx, test_idx):
    model = build_model(model_name, dict(params), seed=config.SEED, n_jobs=MODEL_N_JOBS)
    model.fit(X[train_idx], y[train_idx], **group_fit_params(model, groups[train_idx]))
    scores = []
    for idx in (train_idx, test_idx):
        proba = model.predict_proba(X[idx])
        scores.append(compute_metrics(y[idx], model.classes_[proba.argmax(axis=1)])["f1_macro"])
    return scores


def learning_part(candidates: list[dict], fractions: list[float], n_jobs: int) -> dict[str, Path]:
    X, y, idx = load_split("train")
    groups = idx["group_id"].to_numpy()
    folds = cv_folds(y, groups)  # aramalarla aynı 5 gruplu kat
    subsets = [{f: tr[local] for f, local in nested_subsets(y[tr], fractions, config.SEED + k).items()}
               for k, (tr, _) in enumerate(folds)]
    frames = []
    for c in candidates:
        jobs = [(f, k, subsets[k][f], te) for f in fractions for k, (_, te) in enumerate(folds)]
        with threadpool_limits(limits=NATIVE_THREADS), parallel_config(backend="loky",
                                                                       inner_max_num_threads=NATIVE_THREADS):
            scores = Parallel(n_jobs=n_jobs)(
                delayed(_fit_subset)(c["model"], c["params"], X, y, groups, sub, te) for _, _, sub, te in jobs)
        res = pd.DataFrame([{"train_fraction": f, "fold": k, "n_train": len(sub), "train_f1": s[0], "cv_f1": s[1]}
                            for (f, k, sub, _), s in zip(jobs, scores)])
        agg = res.groupby("train_fraction").agg(
            n_train=("n_train", "mean"), train_f1_mean=("train_f1", "mean"),
            train_f1_std=("train_f1", lambda v: float(np.std(v))), cv_f1_mean=("cv_f1", "mean"),
            cv_f1_std=("cv_f1", lambda v: float(np.std(v))), n_folds=("fold", "size")).reset_index()
        agg.insert(0, "source", c["source"])
        agg.insert(0, "name", c["name"])
        agg.insert(0, "model", c["model"])
        agg["hpo_cv_f1"] = c["hpo_cv_f1"]
        frames.append(agg)
        full = agg.loc[agg["train_fraction"] == 1.0, "cv_f1_mean"]
        if len(full) and abs(full.iloc[0] - c["hpo_cv_f1"]) > F1_TOLERANCE:
            log.warning(f"{c['name']}: %100 CV macro-F1 {full.iloc[0]:.6f}, aramada {c['hpo_cv_f1']:.6f}; "
                        "arama koşulları birebir yeniden üretilemedi.")
        log.info(f"{c['name']}: CV macro-F1 " + ", ".join(
            f"%{f * 100:.0f} {m:.4f}" for f, m in zip(agg["train_fraction"], agg["cv_f1_mean"]))
            + f" (aramada {c['hpo_cv_f1']:.4f})")
    table = pd.concat(frames, ignore_index=True)
    fig_dir = config.output_dir("figures")
    csv = fig_dir / "learning_curves_candidates.csv"
    fig_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(csv, index=False)
    note = " [GEÇİCİ bölme]" if config.using_dev_split() else ""
    return {"learning_csv": csv, "learning_png": plot_learning(table, len(y), note,
                                                               fig_dir / "learning_curves_candidates.png")}


def plot_learning(table: pd.DataFrame, n_total: int, note: str, path: Path) -> Path:
    models = list(dict.fromkeys(table["model"]))
    fig, axes = plt.subplots(1, len(models), figsize=(4.4 * len(models), 4.4), sharey=True, squeeze=False)
    for ax, model in zip(axes[0], models):
        t = table[table["model"] == model]
        for col, color, label in (("train", SERIES_COLORS[0], "Eğitim"), ("cv", SERIES_COLORS[1], "Doğrulama (gruplu CV)")):
            mean, std = t[f"{col}_f1_mean"].to_numpy(), t[f"{col}_f1_std"].to_numpy()
            ax.plot(t["n_train"], mean, color=color, linewidth=2, marker="o", markersize=5, label=label)
            ax.fill_between(t["n_train"], mean - std, mean + std, color=color, alpha=0.15, linewidth=0)
        last = t.iloc[-1]
        style_axes(ax, f"{t['name'].iloc[0]} — CV {_comma(last['cv_f1_mean'])}", "Eğitim örneği (katın eğitim kısmından)",
                   "Macro-F1" if ax is axes[0][0] else "")
        legend(ax, loc="lower right")
    fig.suptitle(f"Öğrenme eğrileri: yalnızca train ({n_total} görüntü), 5 gruplu kat, ortalama ± std{note}",
                 x=0.01, ha="left", fontsize=12)
    return save(fig, path)


def main(argv: list[str] | None = None) -> dict[str, Path]:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=["mlp", "logreg", "svm"], choices=MODEL_NAMES)
    parser.add_argument("--parts", nargs="+", default=list(PARTS), choices=PARTS)
    parser.add_argument("--bins", type=int, default=15, help="ECE ve güvenilirlik diyagramı kutu sayısı")
    parser.add_argument("--fractions", nargs="+", type=float, default=list(DEFAULT_FRACTIONS),
                        help="Öğrenme eğrisinde katın eğitim kısmından kullanılacak oranlar")
    parser.add_argument("--n-jobs", type=int, default=1, help="Öğrenme eğrisi için paralel iş sayısı")
    parser.add_argument("--max-trials", type=int, default=None,
                        help="Yalnızca geçici bölmede: run_search.py --max-trials ile yapılan smoke aramalar için")
    args = parser.parse_args(argv)
    if args.max_trials is not None and not config.using_dev_split():
        sys.exit("--max-trials yalnızca geçici bölmede kullanılır; gerçek sonuçlar tam bütçeyle kontrol edilir.")
    if any(not 0 < f <= 1 for f in args.fractions):
        parser.error("--fractions değerleri (0, 1] aralığında olmalı.")

    set_seed(config.SEED)
    outputs: dict[str, Path] = {}
    with forbid_splits("test"):
        candidates = load_candidates(args.models, args.max_trials)
        if "calibration" in args.parts:
            outputs |= calibration_part(candidates, args.bins)
    if "learning" in args.parts:
        with forbid_splits("val", "test"):
            outputs |= learning_part(candidates, sorted(args.fractions), args.n_jobs)
    for path in outputs.values():
        log.info(f"Yazıldı: {path}")
    return outputs


if __name__ == "__main__":
    main()
