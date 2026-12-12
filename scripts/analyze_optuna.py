"""Bayes (Optuna TPE) aramasının analiz grafikleri: optuna.db'deki her model için.

- optimization_history_<model>.png : 5 seed'in çalışmaları birlikte (ortalama ± hata çubuğu)
- param_importances_<model>.png   : parametre önemi (fANOVA)
- slice_<model>.png               : parametre–skor ilişkileri
Önem ve slice grafikleri için 5 seed'in denemeleri bellek içi tek bir çalışmada birleştirilir;
tek seed'in 12–24 denemesi önem tahmini için azdır.

Çalışma adları search.py'deki gibi "<model>_seed<seed>".
Varsayılan veri: results/hpo/bayes/optuna.db -> results/figures/optuna/.
Geçici bölmede (ZEYTINGOZ_SPLITS_PATH): results/smoke/bayes/optuna.db -> results/smoke/figures/optuna/.

Kullanım:
    python scripts/analyze_optuna.py
    python scripts/analyze_optuna.py --db results/smoke/bayes/optuna.db --models logreg knn
"""
from __future__ import annotations

import argparse
import re
import sys
import warnings
from collections import defaultdict
from pathlib import Path

import optuna

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from zeytingoz import config  # noqa: E402
from zeytingoz.analysis import inspect_search_results  # noqa: E402
from zeytingoz.search import readonly_storage, results_root  # noqa: E402
from zeytingoz.models import MODEL_LABELS  # noqa: E402
from zeytingoz.plotting import SERIES_COLORS, TEXT, TEXT_2, save, style_axes  # noqa: E402
from zeytingoz.utils import get_logger  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import optuna.visualization.matplotlib as ovm  # noqa: E402
from matplotlib.collections import PolyCollection  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

log = get_logger()
STUDY_NAME = re.compile(r"^(?P<model>[a-z]+)_seed(?P<seed>\d+)$")
TARGET = "Macro-F1 (5 katlı CV)"


def studies_by_model(storage: optuna.storages.RDBStorage) -> dict[str, list[optuna.Study]]:
    out: dict[str, list[optuna.Study]] = defaultdict(list)
    for name in sorted(optuna.get_all_study_names(storage)):
        m = STUDY_NAME.match(name)
        if m:
            out[m["model"]].append(optuna.load_study(study_name=name, storage=storage))
    return dict(out)


def pooled_study(studies: list[optuna.Study]) -> optuna.Study:
    """Seed'lerin tamamlanmış denemelerini bellek içi tek çalışmada birleştirir."""
    pooled = optuna.create_study(direction="maximize")
    pooled.add_trials(t for s in studies for t in s.trials if t.state == optuna.trial.TrialState.COMPLETE)
    return pooled


LEGEND_TR = {"Best Value": "O ana kadarki en iyi", "Objective Value": TARGET}


def _restyle(ax, title: str, xlabel: str | None = None, ylabel: str | None = None) -> None:
    """Optuna'nın ggplot stilini ve İngilizce başlıklarını projenin stiline çevirir."""
    for loc in ("center", "right"):
        ax.set_title("", loc=loc)
    ax.set_facecolor("white")
    style_axes(ax, title, xlabel if xlabel is not None else ax.get_xlabel(),
               ylabel if ylabel is not None else ax.get_ylabel())
    if ax.get_legend():
        handles, labels = ax.get_legend_handles_labels()
        ax.legend(handles, [LEGEND_TR.get(lbl, lbl) for lbl in labels], frameon=False, fontsize=9,
                  labelcolor=TEXT, loc="lower right")


def plot_model(model: str, studies: list[optuna.Study], out_dir: Path, note: str) -> list[Path]:
    label = MODEL_LABELS.get(model, model)
    paths = []

    ax = ovm.plot_optimization_history(studies, target_name=TARGET, error_bar=len(studies) > 1)
    ax.figure.suptitle("")
    for line in ax.lines:  # "Best Value" çizgisi turuncu, deneme noktaları / hata çubukları mavi
        line.set_color(SERIES_COLORS[1] if line.get_label() == "Best Value" else SERIES_COLORS[0])
    for coll in ax.collections:
        coll.set_color(SERIES_COLORS[1] if isinstance(coll, PolyCollection) else SERIES_COLORS[0])
        if isinstance(coll, PolyCollection):
            coll.set_alpha(0.15)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    _restyle(ax, f"Optimizasyon geçmişi — {label} ({len(studies)} seed, ortalama ± std){note}",
             "Deneme (0'dan)", TARGET)
    paths.append(save(ax.figure, out_dir / f"optimization_history_{model}.png"))

    pooled = pooled_study(studies)
    if len(pooled.trials) >= 2 and len(pooled.best_params) >= 2:
        ax = ovm.plot_param_importances(pooled, target_name=TARGET)
        for patch in ax.patches:
            patch.set_color(SERIES_COLORS[0])
        _restyle(ax, f"Parametre önemi — {label}{note}", "Önem (fANOVA)", "Hiperparametre")
        if ax.get_legend():
            ax.get_legend().remove()
        paths.append(save(ax.figure, out_dir / f"param_importances_{model}.png"))
    else:
        log.warning(f"{model}: parametre önemi için en az 2 deneme ve 2 parametre gerekir; atlandı.")

    axes = ovm.plot_slice(pooled, target_name=TARGET)
    axes_list = list(axes.ravel()) if hasattr(axes, "ravel") else [axes]
    for a in axes_list:
        _restyle(a, "", a.get_xlabel(), TARGET if a is axes_list[0] else "")
    fig = axes_list[0].figure
    fig.suptitle(f"Parametre–skor ilişkisi (tüm seed'ler) — {label}{note}", x=0.01, ha="left",
                 fontsize=12, color=TEXT)
    for cb in fig.axes[len(axes_list):]:  # renk çubuğu (deneme numarası)
        cb.tick_params(colors=TEXT_2, labelsize=8)
        cb.set_ylabel("Deneme", color=TEXT_2, fontsize=9)
    paths.append(save(fig, out_dir / f"slice_{model}.png", tight_layout=False))
    return paths


def main(argv: list[str] | None = None) -> list[Path]:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--db", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--models", nargs="+", default=None)
    args = parser.parse_args(argv)

    dev = config.using_dev_split()
    base = results_root() if dev else config.RESULTS_DIR
    db = args.db or results_root() / "bayes" / "optuna.db"
    out_dir = args.out_dir or base / "figures" / "optuna"
    if not db.exists():
        sys.exit(f"{db} yok. Önce Bayes araması: python scripts/run_search.py --method bayes")
    note = " [DENEME]" if dev or "smoke" in db.parts else ""

    warnings.filterwarnings("ignore", category=optuna.exceptions.ExperimentalWarning)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    try:
        verified = inspect_search_results({"bayes": db.parent}, bayes_db=db)
    except ValueError as exc:
        sys.exit(str(exc))
    for warning in verified.warnings:
        log.warning(warning)
    if verified.issues:
        sys.exit("\n".join(verified.issues))
    paths = []
    with readonly_storage(db) as storage:
        by_model = studies_by_model(storage)
        models = args.models or list(by_model)
        missing = [model for model in models if model not in by_model]
        if missing:
            sys.exit(f"{db} içinde şu modellerin çalışması yok: {missing}. Var olanlar: {list(by_model)}")

        for model in models:
            paths += plot_model(model, by_model[model], out_dir, note)
            plt.close("all")
    log.info(f"{len(paths)} grafik yazıldı: {out_dir}")
    return paths


if __name__ == "__main__":
    main()
