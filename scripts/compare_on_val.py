"""Dondurulmuş embedding modelleri ile fine-tune'u AYNI VAL bölmesinde karşılaştırır. TEST YÜKLENMEZ.

"Dondurulmuş mu, fine-tune mu?" kararı bu tabloyla val üzerinde verilir; test setinde yalnızca
seçilen TEK model değerlendirilir (scripts/evaluate_holdout.py).

- Dondurulmuş: verilen model + parametreler TRAIN embedding'leriyle eğitilir, VAL'de ölçülür;
  her seed için (modelin kendi rastgeleliği, ör. rf/mlp) ayrı. --frozen birden çok kez verilebilir.
- Fine-tune: results/finetune/<çalıştırma>/seed*/val_metrics.json dosyaları okunur
  (finetune.py aynı val bölmesinde, eğitim bittikten sonra bir kez ölçer; erken durdurma train içinden
  gruplu iç doğrulamayla yapıldığı için val iki yaklaşımda da seçimde kullanılmamıştır).
Tüm metrikler seed'ler üzerinden ortalama ± std. Çıktı: results/comparison/val_comparison.csv ve .md
(geçici bölmede results/dev/comparison/).

Kullanım:
    python scripts/compare_on_val.py --frozen svm '{"C": 10, "gamma": 0.0005}' --frozen logreg '{"C": 0.01}'
    python scripts/compare_on_val.py --frozen svm '{"C": 10, "gamma": 0.0005}' --runs effb0_u2 --seeds 42 43 44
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
from zeytingoz.data import load_split  # noqa: E402
from zeytingoz.metrics import METRIC_NAMES, compute_metrics  # noqa: E402
from zeytingoz.models import MODEL_LABELS, MODEL_NAMES, build_model, group_fit_params  # noqa: E402
from zeytingoz.utils import get_logger  # noqa: E402

log = get_logger()


def frozen_rows(specs: list[tuple[str, dict]], seeds: list[int]) -> list[dict]:
    X_tr, y_tr, index = load_split("train")
    X_va, y_va, _ = load_split("val")  # TEST bölmesi bu script'te hiç yüklenmez
    rows = []
    for model, params in specs:
        for seed in seeds:
            pipe = build_model(model, dict(params), seed=seed)
            pipe.fit(X_tr, y_tr, **group_fit_params(pipe, index["group_id"].to_numpy()))
            proba = pipe.predict_proba(X_va)
            rows.append({"approach": "Dondurulmuş", "name": f"{MODEL_LABELS.get(model, model)} {json.dumps(params)}",
                         "seed": seed, "n_val": len(y_va), **compute_metrics(y_va, proba.argmax(1), proba)})
    return rows


def finetune_rows(runs: list[str] | None) -> list[dict]:
    base = config.output_dir("finetune")
    run_dirs = [base / r for r in runs] if runs else sorted(p for p in base.glob("*") if p.is_dir())
    rows = []
    for run_dir in run_dirs:
        files = sorted(run_dir.glob("seed*/val_metrics.json"))
        if not files:
            sys.exit(f"{run_dir} içinde seed*/val_metrics.json yok.")
        for f in files:
            r = json.loads(f.read_text(encoding="utf-8"))
            rows.append({"approach": "Fine-tune", "name": f"EfficientNet-B0 {run_dir.name}", "seed": r["seed"],
                         "n_val": r["n_val"], **r["metrics"]})
    return rows


def summarize(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    agg = df.groupby(["approach", "name"], sort=False).agg(
        n_seeds=("seed", "size"), n_val=("n_val", "first"),
        **{f"{m}_{s}": (m, "mean" if s == "mean" else (lambda v: float(np.std(v)))) for m in METRIC_NAMES
           for s in ("mean", "std")},
    )
    return agg.reset_index()


def to_markdown(table: pd.DataFrame) -> str:
    cols = ["Yaklaşım", "Model", "Seed", "Val örneği"] + METRIC_NAMES
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in table.itertuples():
        cells = [r.approach, r.name, str(r.n_seeds), str(r.n_val)]
        cells += [f"{getattr(r, m + '_mean'):.4f} ± {getattr(r, m + '_std'):.4f}" for m in METRIC_NAMES]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> pd.DataFrame:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--frozen", nargs=2, action="append", metavar=("MODEL", "PARAMS_JSON"), default=[],
                        help="Dondurulmuş model ve parametreleri; birden çok kez verilebilir")
    parser.add_argument("--runs", nargs="+", default=None, help="Fine-tune çalıştırmaları (varsayılan: hepsi)")
    parser.add_argument("--seeds", nargs="+", type=int, default=config.SEEDS[:3])
    parser.add_argument("--no-finetune", action="store_true", help="Yalnızca dondurulmuş modeller")
    args = parser.parse_args(argv)

    specs = []
    for model, params in args.frozen:
        if model not in MODEL_NAMES:
            parser.error(f"Bilinmeyen model: {model}. Seçenekler: {MODEL_NAMES}")
        specs.append((model, json.loads(params)))
    rows = frozen_rows(specs, args.seeds) if specs else []
    if not args.no_finetune:
        rows += finetune_rows(args.runs)
    if not rows:
        parser.error("Karşılaştırılacak bir şey yok: --frozen ve/veya fine-tune çalıştırması gerekli.")

    table = summarize(rows)
    n_vals = set(table["n_val"])
    if len(n_vals) > 1:
        log.warning(f"UYARI: satırlar farklı sayıda val örneğiyle ölçülmüş {sorted(n_vals)} "
                    "(ör. --subset ile yapılan fine-tune denemesi); bu satırlar karşılaştırılamaz.")
    out = config.output_dir("comparison")
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "val_comparison.csv", index=False)
    md = to_markdown(table)
    note = "\n\n> GEÇİCİ bölme: bu sayılar rapora girmez." if config.using_dev_split() else ""
    (out / "val_comparison.md").write_text(f"# Val karşılaştırması (seed ortalaması ± std)\n\n{md}{note}\n",
                                           encoding="utf-8")
    print(md + note)
    log.info(f"Yazıldı: {out / 'val_comparison.csv'} ve .md")
    return table


if __name__ == "__main__":
    main()
