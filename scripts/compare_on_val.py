"""Dondurulmuş embedding modelleri ile fine-tune'u AYNI VAL bölmesinde karşılaştırır. TEST YÜKLENMEZ.

"Dondurulmuş mu, fine-tune mu?" kararı bu tabloyla val üzerinde verilir; test setinde yalnızca
seçilen TEK model değerlendirilir (scripts/evaluate_holdout.py). Script baştan sona
data.forbid_splits("test") içinde çalışır.

Adaylar
- --best-of MODEL...: her model için üç arama yönteminin (grid, random, bayes) TÜM denemeleri
  arasından train-CV macro-F1'i (f1_macro_mean) en yüksek konfigürasyon seçilir; hangi yöntem,
  seed ve denemeden geldiği tabloya yazılır. Eşitlikte yöntem sırası (grid, random, bayes), sonra
  seed ve deneme numarası belirler. Model TRAIN embedding'leriyle, CV'deki gibi model seed'i
  config.SEED ile bir kez eğitilir ve VAL'de bir kez ölçülür. Arama sonuçları önce
  post_search.py'deki kontrolle doğrulanır (eksik deneme veya farklı protokol varsa durur).
- --frozen MODEL PARAMS: elle verilen konfigürasyon, --seeds'teki her model seed'iyle ayrı.
- Fine-tune: results/finetune/<çalıştırma>/seed*/val_metrics.json (finetune.py val'i eğitim
  bittikten sonra bir kez ölçer; erken durdurma train içinden gruplu iç doğrulamayla yapılır,
  yani val iki yaklaşımda da seçimde kullanılmamıştır). Seed'ler üzerinden ortalama ± std.

Süreler
- Eğitim: dondurulmuş modelde sınıflandırıcının train embedding'lerindeki fit süresi (bu
  bilgisayarın CPU'su; embedding çıkarma tek seferlik ve hariç). Fine-tune'da history.csv'deki
  epoch sürelerinin toplamı (eğitimin yapıldığı GPU; checkpoint meta'sından).
- Çıkarım: görüntü başına uçtan uca CPU süresi (deploy CPU'da çalışır), batch 1: dosyayı aç +
  ön işleme + ağ (+ dondurulmuşta sınıflandırıcı). İlk --warmup görüntü sayılmaz; sonraki
  --timing-images val görüntüsünün medyanı raporlanır. Fine-tune ağırlıkları
  models/finetune/<çalıştırma>_seed<seed>.pt'den CPU'ya yüklenir.

std: seed'ler üzerinden ddof=0 (projenin geri kalanıyla aynı); tek ölçümde boş.
Çıktı: results/model_selection/val_comparison.csv ve .md (geçici bölmede results/dev/model_selection/).

Kullanım:
    python scripts/compare_on_val.py --best-of mlp logreg svm --runs effb0_u2
    python scripts/compare_on_val.py --frozen svm '{"C": 10, "gamma": 0.0005}' --runs effb0_u2 --seeds 42 43 44
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from zeytingoz import config  # noqa: E402
from zeytingoz import finetune as ft  # noqa: E402
from zeytingoz.analysis import budget_issues, inspect_search_results, method_directories  # noqa: E402
from zeytingoz.data import forbid_splits, load_split  # noqa: E402
from zeytingoz.features import create_backbone, embed_batch, load_image, preprocess  # noqa: E402
from zeytingoz.metrics import METRIC_NAMES, compute_metrics, per_class_report  # noqa: E402
from zeytingoz.models import MODEL_LABELS, MODEL_NAMES, build_model, group_fit_params  # noqa: E402
from zeytingoz.protocol import METHODS, SCIENTIFIC_HASH, make_manifest  # noqa: E402
from zeytingoz.search import results_root  # noqa: E402
from zeytingoz.utils import get_logger  # noqa: E402

log = get_logger()
CV_METRIC = "f1_macro_mean"
CLASS_METRICS = ("recall", "specificity")
CLASS_COLUMNS = [f"{m}_{c}" for c in config.CLASSES for m in CLASS_METRICS]
VALUE_COLUMNS = [*METRIC_NAMES, *CLASS_COLUMNS, "train_seconds", "infer_ms_per_image"]


# --- Aday seçimi (yalnızca train-CV skorları) -------------------------------------------------
def best_configs(models: list[str], base: Path | None = None, max_trials: int | None = None) -> pd.DataFrame:
    """Her model için üç yöntemin tüm denemeleri içinde train-CV macro-F1'i en yüksek satır."""
    base = base or results_root()
    try:
        results = inspect_search_results(method_directories(base))
    except (OSError, ValueError) as exc:
        sys.exit(f"Arama sonuçları okunamadı: {exc}")
    issues = results.issues + budget_issues(results, models, max_trials)
    if issues:
        sys.exit("Arama sonuçları eksik veya tutarsız; karşılaştırma yapılmadı:\n  " + "\n  ".join(issues))
    with forbid_splits("val", "test"):
        X, y, index = load_split("train")
    if results.scientific_hash != make_manifest(X, y, index["group_id"].to_numpy())[SCIENTIFIC_HASH]:
        sys.exit("Arama manifestleri aktif verilerin ve kodun bilimsel protokolüyle uyuşmuyor.")

    df = results.frame()
    df = df[df["model"].isin(models)].copy()
    df["method_order"] = df["method"].map({m: i for i, m in enumerate(METHODS)})
    df = df.sort_values([CV_METRIC, "method_order", "seed", "trial"], ascending=[False, True, True, True])
    best = df.groupby("model", sort=False).head(1).set_index("model")
    missing = [m for m in models if m not in best.index]
    if missing:
        sys.exit(f"Arama sonuçlarında model yok: {missing}")
    return best.loc[models].reset_index()[["model", "method", "seed", "trial", CV_METRIC, "f1_macro_std", "params"]]


# --- Ölçümler -----------------------------------------------------------------------------
def class_values(y_true, y_pred) -> dict[str, float]:
    report = per_class_report(y_true, y_pred)
    return {f"{m}_{c}": report[c][m] for c in config.CLASSES for m in CLASS_METRICS}


def time_per_image(predict_one, paths: list[str], n: int, warmup: int) -> float:
    """Görüntü başına uçtan uca süre (ms), medyan; n=0 ise NaN."""
    if n <= 0:
        return float("nan")
    paths = list(paths)[: warmup + n]
    if len(paths) <= warmup:
        raise ValueError(f"Süre ölçümü için en az {warmup + 1} görüntü gerekli.")
    times = []
    for i, rel in enumerate(paths):
        start = time.perf_counter()
        predict_one(config.RAW_DIR / rel)
        if i >= warmup:
            times.append((time.perf_counter() - start) * 1000)
    return float(np.median(times))


def frozen_predictor(pipe, backbone):
    def predict_one(path):
        emb = embed_batch(backbone, preprocess(load_image(path)).unsqueeze(0))
        return pipe.predict_proba(emb)
    return predict_one


def finetune_predictor(model):
    transform = ft.eval_transform()

    @torch.inference_mode()
    def predict_one(path):
        return torch.softmax(model(transform(load_image(path)).unsqueeze(0)), dim=1).numpy()
    return predict_one


def frozen_rows(candidates: list[dict], timing: dict) -> list[dict]:
    """candidates: {model, params, model_seed, name, source...} — train'de eğitir, val'de bir kez ölçer."""
    X_tr, y_tr, idx_tr = load_split("train")
    X_va, y_va, idx_va = load_split("val")
    backbone = create_backbone(device="cpu") if timing["n"] > 0 else None
    rows = []
    for cand in candidates:
        pipe = build_model(cand["model"], dict(cand["params"]), seed=cand["model_seed"])
        start = time.perf_counter()
        pipe.fit(X_tr, y_tr, **group_fit_params(pipe, idx_tr["group_id"].to_numpy()))
        train_seconds = time.perf_counter() - start
        proba = pipe.predict_proba(X_va)
        pred = pipe.classes_[proba.argmax(1)]
        infer_ms = time_per_image(frozen_predictor(pipe, backbone), idx_va["path"], timing["n"], timing["warmup"])
        rows.append({**{k: v for k, v in cand.items() if k not in ("model", "params")},
                     "approach": "Dondurulmuş", "params": json.dumps(cand["params"], ensure_ascii=False, sort_keys=True),
                     "seed": cand["model_seed"], "n_val": len(y_va), "train_device": "CPU (bu bilgisayar)",
                     **compute_metrics(y_va, pred, proba), **class_values(y_va, pred),
                     "train_seconds": train_seconds, "infer_ms_per_image": infer_ms})
        log.info(f"{cand['name']}: val macro-F1 {rows[-1]['f1_macro']:.4f} | fit {train_seconds:.1f} sn"
                 f" | {infer_ms:.1f} ms/görüntü")
    return rows


def _md5(path: Path) -> str:
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def finetune_rows(runs: list[str] | None, timing: dict) -> list[dict]:
    base = config.output_dir("finetune")
    models_dir = config.MODELS_DIR / ("dev_finetune" if config.using_dev_split() else "finetune")
    run_dirs = [base / r for r in runs] if runs else sorted(p for p in base.glob("*") if p.is_dir())
    val_paths = ft.load_index("val")["path"] if timing["n"] > 0 else []
    split_md5 = _md5(config.SPLITS_PATH)
    rows = []
    for run_dir in run_dirs:
        files = sorted(run_dir.glob("seed*/val_metrics.json"))
        if not files:
            sys.exit(f"{run_dir} içinde seed*/val_metrics.json yok.")
        for f in files:
            r = json.loads(f.read_text(encoding="utf-8"))
            cfg = json.loads((f.parent / "config.json").read_text(encoding="utf-8"))
            if cfg.get("split_md5") not in (None, split_md5):
                sys.exit(f"{f.parent}: başka bir bölmeyle eğitilmiş (split_md5 {cfg['split_md5']} ≠ {split_md5}).")
            history = pd.read_csv(f.parent / "history.csv")
            infer_ms = float("nan")
            if timing["n"] > 0:
                weights = models_dir / f"{run_dir.name}_seed{r['seed']}.pt"
                if not weights.exists():
                    sys.exit(f"{weights} yok; çıkarım süresi ölçülemez (--timing-images 0 ile atlanabilir).")
                model, _ = ft.load_checkpoint(weights, device="cpu")
                infer_ms = time_per_image(finetune_predictor(model), val_paths, timing["n"], timing["warmup"])
            rows.append({
                "approach": "Fine-tune", "name": f"EfficientNet-B0 fine-tune {run_dir.name}",
                "params": json.dumps(cfg.get("hparams", {}), ensure_ascii=False, sort_keys=True),
                "source": f"finetune.py --run-name {run_dir.name}", "seed": r["seed"], "n_val": r["n_val"],
                "train_device": f"{cfg.get('device', '?')} (epoch süreleri toplamı)",
                **r["metrics"],
                **{f"{m}_{c}": r["per_class"][c][m] for c in config.CLASSES for m in CLASS_METRICS},
                "train_seconds": float(history["seconds"].sum()), "infer_ms_per_image": infer_ms,
            })
            log.info(f"{run_dir.name} seed {r['seed']}: val macro-F1 {r['metrics']['f1_macro']:.4f}"
                     f" | {infer_ms:.1f} ms/görüntü (CPU)")
    return rows


# --- Özet ---------------------------------------------------------------------------------
def summarize(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    keys = ["approach", "name"]
    first = ["params", "source", "cv_f1_macro_mean", "cv_f1_macro_std", "n_val", "train_device"]
    first = [c for c in first if c in df.columns]
    agg = {"n_seeds": ("seed", "size"), "seeds": ("seed", lambda s: " ".join(map(str, s))),
           **{c: (c, "first") for c in first}}
    for col in VALUE_COLUMNS:
        agg[f"{col}_mean"] = (col, "mean")
        agg[f"{col}_std"] = (col, lambda v: float(np.std(v)) if len(v) > 1 else float("nan"))
    return df.groupby(keys, sort=False).agg(**agg).reset_index()


def _pm(row, col: str, digits: int = 4) -> str:
    mean, std = getattr(row, f"{col}_mean"), getattr(row, f"{col}_std")
    if pd.isna(mean):
        return "—"
    return f"{mean:.{digits}f}" + ("" if pd.isna(std) else f" ± {std:.{digits}f}")


def to_markdown(table: pd.DataFrame, timing: dict) -> str:
    short = {"accuracy": "Doğruluk", "precision_macro": "Kesinlik", "recall_macro": "Duyarlılık",
             "specificity_macro": "Özgüllük", "f1_macro": "Macro-F1", "f1_weighted": "Ağırlıklı F1",
             "roc_auc_ovr": "ROC-AUC"}
    lines = ["## Genel metrikler (val)", "",
             "| Model | Model seed'i | " + " | ".join(short[m] for m in METRIC_NAMES) + " |",
             "|" + "---|" * (2 + len(METRIC_NAMES))]
    for r in table.itertuples():
        lines.append(f"| {r.name} | {r.seeds} | " + " | ".join(_pm(r, m) for m in METRIC_NAMES) + " |")

    lines += ["", "## Sınıf bazlı duyarlılık ve özgüllük (val)", "",
              "| Model | " + " | ".join(f"{config.CLASS_LABELS_TR[c]} {'duyarlılık' if m == 'recall' else 'özgüllük'}"
                                       for c in config.CLASSES for m in CLASS_METRICS) + " |",
              "|" + "---|" * (1 + len(CLASS_COLUMNS))]
    for r in table.itertuples():
        lines.append(f"| {r.name} | " + " | ".join(_pm(r, c) for c in CLASS_COLUMNS) + " |")

    lines += ["", "## Süreler ve kaynak", "",
              "| Model | Eğitim (sn) | Eğitim donanımı | Çıkarım (ms/görüntü, CPU) | Train-CV macro-F1 | Kaynak | Parametreler |",
              "|---|---|---|---|---|---|---|"]
    for r in table.itertuples():
        cv = getattr(r, "cv_f1_macro_mean", float("nan"))
        cv_text = "—" if pd.isna(cv) else f"{cv:.4f} ± {r.cv_f1_macro_std:.4f}"
        lines.append(f"| {r.name} | {_pm(r, 'train_seconds', 1)} | {r.train_device} | "
                     f"{_pm(r, 'infer_ms_per_image', 1)} | {cv_text} | {getattr(r, 'source', '') or '—'} | `{r.params}` |")
    lines += ["", f"Çıkarım: {timing['cpu']}, {timing['threads']} iş parçacığı, batch 1, uçtan uca "
              f"(dosya açma + ön işleme + ağ), {timing['warmup']} ısınma sonrası {timing['n']} val görüntüsünün medyanı.",
              "std: seed'ler üzerinden (ddof=0); tek ölçümlü satırlarda yok. Test bölmesi hiçbir adımda yüklenmedi."]
    return "\n".join(lines)


def _run(args, parser) -> pd.DataFrame:
    timing = {"n": args.timing_images, "warmup": args.warmup, "threads": torch.get_num_threads(),
              "cpu": platform.processor() or platform.machine()}
    candidates = []
    if args.best_of:
        best = best_configs(args.best_of, max_trials=args.max_trials)
        for b in best.itertuples():
            params = json.loads(b.params)
            candidates.append({"model": b.model, "params": params, "model_seed": config.SEED,
                               "name": f"{MODEL_LABELS.get(b.model, b.model)} (dondurulmuş)",
                               "source": f"{b.method} seed {b.seed} deneme {b.trial}",
                               "cv_f1_macro_mean": float(getattr(b, CV_METRIC)), "cv_f1_macro_std": float(b.f1_macro_std)})
            log.info(f"{b.model}: en iyi train-CV macro-F1 {getattr(b, CV_METRIC):.4f} -> {b.method} seed {b.seed} "
                     f"deneme {b.trial} {params}")
    for model, params in args.frozen:
        if model not in MODEL_NAMES:
            parser.error(f"Bilinmeyen model: {model}. Seçenekler: {MODEL_NAMES}")
        p = json.loads(params)
        for seed in args.seeds:
            candidates.append({"model": model, "params": p, "model_seed": seed,
                               "name": f"{MODEL_LABELS.get(model, model)} {json.dumps(p, ensure_ascii=False)}",
                               "source": "elle verilen"})
    rows = frozen_rows(candidates, timing) if candidates else []
    if not args.no_finetune:
        rows += finetune_rows(args.runs, timing)
    if not rows:
        parser.error("Karşılaştırılacak bir şey yok: --best-of, --frozen ve/veya fine-tune çalıştırması gerekli.")

    table = summarize(rows)
    if table["n_val"].nunique() > 1:
        log.warning(f"UYARI: satırlar farklı sayıda val örneğiyle ölçülmüş {sorted(set(table['n_val']))} "
                    "(ör. --subset ile yapılan fine-tune denemesi); bu satırlar karşılaştırılamaz.")
    out = args.out_dir or config.output_dir("model_selection")
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "val_comparison.csv", index=False)
    pd.DataFrame(rows).to_csv(out / "val_comparison_per_seed.csv", index=False)
    md = to_markdown(table, timing)
    note = "\n\n> GEÇİCİ bölme: bu sayılar rapora girmez." if config.using_dev_split() else ""
    (out / "val_comparison.md").write_text(f"# Val karşılaştırması\n\n{md}{note}\n", encoding="utf-8")
    print(md + note)
    log.info(f"Yazıldı: {out / 'val_comparison.csv'}, val_comparison_per_seed.csv ve val_comparison.md")
    return table


def main(argv: list[str] | None = None) -> pd.DataFrame:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--best-of", nargs="+", default=[], choices=MODEL_NAMES, metavar="MODEL",
                        help="Bu modellerin üç yöntemdeki en iyi train-CV konfigürasyonu")
    parser.add_argument("--frozen", nargs=2, action="append", metavar=("MODEL", "PARAMS_JSON"), default=[],
                        help="Elle verilen dondurulmuş model ve parametreleri; birden çok kez verilebilir")
    parser.add_argument("--seeds", nargs="+", type=int, default=config.SEEDS[:3], help="--frozen için model seed'leri")
    parser.add_argument("--runs", nargs="+", default=None, help="Fine-tune çalıştırmaları (varsayılan: hepsi)")
    parser.add_argument("--no-finetune", action="store_true", help="Yalnızca dondurulmuş modeller")
    parser.add_argument("--timing-images", type=int, default=50, help="Çıkarım süresi için val görüntüsü (0: ölçme)")
    parser.add_argument("--warmup", type=int, default=5, help="Süreye katılmayan ilk görüntü sayısı")
    parser.add_argument("--max-trials", type=int, default=None,
                        help="Yalnızca geçici bölmede: run_search.py --max-trials ile yapılan smoke aramalar için")
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args(argv)
    if args.max_trials is not None and not config.using_dev_split():
        sys.exit("--max-trials yalnızca geçici bölmede kullanılır; gerçek sonuçlar tam bütçeyle kontrol edilir.")
    with forbid_splits("test"):
        return _run(args, parser)


if __name__ == "__main__":
    main()
