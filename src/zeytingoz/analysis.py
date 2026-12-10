"""Arama sonuçlarının (results/<yöntem>_results.csv) ortak analizi.

Streamlit'teki "Model Karşılaştırma ve HPO Laboratuvarı" sekmesi ve Ömer'in arama
stratejisi karşılaştırması (B3) aynı fonksiyonları kullanır. İstatistiksel testler burada yok.

Grid'in adil gösterimi: Grid noktalarının deneme sırası sabit (parametre sırası), bu yüzden
"o ana kadarki en iyi skor" eğrisi o sıraya bağlıdır. grid_permutations=k verildiğinde mevcut
grid sonuçları config.SEEDS'in ilk k seed'iyle k rastgele sıraya sokulur; her sıranın eğrisi
çıkarılıp Random/Bayes'teki seed'ler gibi ortalama ± std alınır. Yeni deneme yapılmaz.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import config

METHOD_ORDER = ["grid", "random", "bayes"]
METRIC = "f1_macro_mean"


def grid_note(grid_permutations: int) -> str:
    if grid_permutations:
        return f"Grid eğrisi, grid noktalarının {grid_permutations} rastgele sırasının ortalamasıdır."
    return "Grid eğrisi, grid noktalarının sabit (parametre) sırasına bağlıdır."


def load_search_results(results_dir: str | Path = config.RESULTS_DIR) -> pd.DataFrame:
    """Tüm *_results.csv dosyalarını birleştirir; hiç yoksa boş DataFrame döner."""
    files = sorted(Path(results_dir).glob("*_results.csv"))
    if not files:
        return pd.DataFrame()
    results = pd.concat([pd.read_csv(f, dtype={"protocol_hash": str}) for f in files], ignore_index=True)
    if "protocol_hash" in results and (results["protocol_hash"].isna().any() or results["protocol_hash"].nunique() > 1):
        raise ValueError("Arama sonuçları eksik veya farklı protocol_hash değerleri içeriyor.")
    return results


def _ordered(methods) -> list[str]:
    return [m for m in METHOD_ORDER if m in set(methods)] + sorted(set(methods) - set(METHOD_ORDER))


def run_sequences(df: pd.DataFrame, model: str, metric: str = METRIC, grid_permutations: int = 5) -> list[dict]:
    """Her "koşu" için deneme sırasıyla skorlar: [{method, run, scores (np.ndarray)}].

    Random / Bayes: her seed bir koşu (deneme numarasına göre sıralı).
    Grid: grid_permutations > 0 ise sonuçların config.SEEDS[:k] ile k rastgele sırası, yoksa sabit sıra.
    """
    if grid_permutations > len(config.SEEDS):
        raise ValueError(f"grid_permutations en fazla {len(config.SEEDS)} (config.SEEDS) olabilir.")
    runs = []
    sub = df[df["model"] == model]
    for (method, seed), g in sub.groupby(["method", "seed"], sort=False):
        scores = g.sort_values("trial")[metric].to_numpy(dtype=float)
        if method == "grid" and grid_permutations:
            for s in config.SEEDS[:grid_permutations]:
                perm = np.random.default_rng(s).permutation(len(scores))
                runs.append({"method": method, "run": f"perm{s}", "scores": scores[perm]})
        else:
            runs.append({"method": method, "run": f"seed{seed}", "scores": scores})
    return runs


def best_so_far(df: pd.DataFrame, model: str, metric: str = METRIC, grid_permutations: int = 5) -> pd.DataFrame:
    """"O ana kadarki en iyi skor - deneme sayısı" eğrisi, uzun biçimde.

    Sütunlar: method, trial (1'den), mean, std, n_runs. Koşuların ortalaması ve std'si
    (std: ddof=0; tek koşuda 0). Eksik koşular (yarıda kalmış arama) o denemede sayılmaz.
    """
    rows = []
    for r in run_sequences(df, model, metric, grid_permutations):
        for i, best in enumerate(np.maximum.accumulate(r["scores"]), start=1):
            rows.append({"method": r["method"], "run": r["run"], "trial": i, "best": best})
    if not rows:
        return pd.DataFrame(columns=["method", "trial", "mean", "std", "n_runs"])
    long = pd.DataFrame(rows)
    out = (long.groupby(["method", "trial"])["best"].agg(mean="mean", std=lambda s: float(np.std(s)), n_runs="size")
           .reset_index())
    out["method"] = pd.Categorical(out["method"], _ordered(out["method"]), ordered=True)
    return out.sort_values(["method", "trial"]).reset_index(drop=True).assign(method=lambda d: d["method"].astype(str))


def summary_table(df: pd.DataFrame, metric: str = METRIC, grid_permutations: int = 5) -> pd.DataFrame:
    """Yöntem x model özeti. Her satır bir (model, yöntem):

    best_mean / best_std  : koşuların en iyi skorunun ortalaması / std'si
    trials_to_best        : en iyi skora ilk ulaşılan deneme (1'den), koşu ortalaması
                            (grid'de rastgele sıralar üzerinden)
    n_trials              : koşu başına deneme sayısı (bütçe kontrolü)
    fit_seconds / wall_seconds : koşu başına toplam süre, koşu (seed) ortalaması
    n_runs                : seed (grid'de 1) sayısı
    """
    rows = []
    for model in df["model"].unique():
        seqs = run_sequences(df, model, metric, grid_permutations)
        for method in _ordered(df.loc[df["model"] == model, "method"]):
            mseqs = [r["scores"] for r in seqs if r["method"] == method]
            sub = df[(df["model"] == model) & (df["method"] == method)]
            per_seed = sub.groupby("seed").agg(best=(metric, "max"), n=(metric, "size"),
                                               fit=("fit_seconds", "sum"), wall=("wall_seconds", "sum"))
            rows.append({
                "model": model, "method": method,
                "best_mean": float(per_seed["best"].mean()), "best_std": float(np.std(per_seed["best"])),
                "trials_to_best": float(np.mean([int(np.argmax(s)) + 1 for s in mseqs])),
                "n_trials": float(per_seed["n"].mean()),
                "fit_seconds": float(per_seed["fit"].mean()), "wall_seconds": float(per_seed["wall"].mean()),
                "n_runs": int(len(per_seed)),
            })
    return pd.DataFrame(rows)


def best_params(df: pd.DataFrame, model: str, metric: str = METRIC) -> pd.DataFrame:
    """Seçili model için her yöntemin bulduğu en iyi konfigürasyon (tüm seed'ler içinde)."""
    sub = df[df["model"] == model]
    if sub.empty:
        return pd.DataFrame(columns=["method", metric, "seed", "trial", "params"])
    best = sub.loc[sub.groupby("method")[metric].idxmax(), ["method", metric, "seed", "trial", "params"]]
    best["params"] = best["params"].map(lambda p: json.dumps(json.loads(p), ensure_ascii=False, sort_keys=True))
    best["method"] = pd.Categorical(best["method"], _ordered(best["method"]), ordered=True)
    return best.sort_values("method").reset_index(drop=True).assign(method=lambda d: d["method"].astype(str))
