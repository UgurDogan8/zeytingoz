"""Arama sonuç CSV'lerini (results/<yöntem>_results.csv) okuyup özetleyen yardımcılar.

Streamlit'teki "Model Karşılaştırma ve HPO Laboratuvarı" sekmesi bunları kullanır.
Satır formatı: objective.RESULT_COLUMNS (her satır bir deneme).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from . import config

METHOD_ORDER = ["grid", "random", "bayes"]


def load_search_results(results_dir: str | Path = config.RESULTS_DIR) -> pd.DataFrame:
    """Tüm *_results.csv dosyalarını birleştirir; hiç yoksa boş DataFrame döner."""
    files = sorted(Path(results_dir).glob("*_results.csv"))
    if not files:
        return pd.DataFrame()
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def best_per_run(df: pd.DataFrame, metric: str = "f1_macro_mean") -> pd.DataFrame:
    """Her (yöntem, model, seed) koşusunun bulduğu en iyi skor."""
    return df.groupby(["method", "model", "seed"], as_index=False)[metric].max()


def summarize_best(df: pd.DataFrame, metric: str = "f1_macro_mean") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Model x yöntem tablosu: en iyi skorun seed'ler üzerinden ortalaması ve std'si.

    Grid tek seed'le koştuğu için std'si 0'dır.
    """
    runs = best_per_run(df, metric)
    stats = runs.groupby(["model", "method"])[metric].agg(["mean", "std"]).fillna(0.0)
    order = [m for m in METHOD_ORDER if m in stats.index.get_level_values("method")]
    return stats["mean"].unstack()[order], stats["std"].unstack()[order]


def best_so_far(df: pd.DataFrame, model: str, metric: str = "f1_macro_mean") -> pd.DataFrame:
    """'O ana kadarki en iyi skor - deneme sayısı' eğrisi; sütunlar yöntem, satırlar deneme (1'den).

    Random ve Bayes için seed'lerin ortalaması alınır. Grid'in eğrisi parametre
    sırasına bağlıdır (raporda belirtilmeli).
    """
    sub = df[df["model"] == model].sort_values(["method", "seed", "trial"])
    sub = sub.assign(best=sub.groupby(["method", "seed"])[metric].cummax())
    curve = sub.groupby(["method", "trial"])["best"].mean().unstack("method")
    curve.index = curve.index + 1
    curve.index.name = "deneme"
    return curve[[m for m in METHOD_ORDER if m in curve.columns]]
