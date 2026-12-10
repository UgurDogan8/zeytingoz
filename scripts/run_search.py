"""Hiperparametre aramasını çalıştırır ve sonuçları results/<yöntem>_results.csv'ye yazar.

Aramalar yalnızca TRAIN bölmesinde, 5 katlı gruplu CV ile yapılır (splits.csv gerekir).
Yarıda kesilirse aynı komutu tekrar çalıştırın; kaldığı yerden devam eder.

Örnekler:
    python scripts/run_search.py --method grid
    python scripts/run_search.py --method random --models svm mlp
    python scripts/run_search.py --method bayes --seeds 42 43 --n-jobs 5
    python scripts/run_search.py --method grid --models logreg --max-trials 2 --out-dir .cache/hpo_smoke

Geçici bölmede (ZEYTINGOZ_SPLITS_PATH) sonuçlar results/smoke/ altına yazılır (git dışı);
results/'a yazmak reddedilir, böylece deneme sonuçları gerçek sonuçlara karışmaz.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from zeytingoz import config  # noqa: E402
from zeytingoz.data import forbid_splits, load_split  # noqa: E402
from zeytingoz.models import MODEL_NAMES  # noqa: E402
from zeytingoz.protocol import method_seeds  # noqa: E402
from zeytingoz.search import METHODS, results_path, run  # noqa: E402
from zeytingoz.search_spaces import budget  # noqa: E402
from zeytingoz.utils import get_logger  # noqa: E402

log = get_logger()


def main(argv: list[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--method", required=True, choices=METHODS)
    parser.add_argument("--models", nargs="+", default=MODEL_NAMES, choices=MODEL_NAMES)
    parser.add_argument("--seeds", nargs="+", type=int, default=None,
                        help="Varsayılan: grid için 42, random/bayes için 42 43 44 45 46")
    parser.add_argument("--n-jobs", type=int, default=1, help="CV katlarını paralel koştur (ör. 5)")
    parser.add_argument("--max-trials", type=int, default=None, help="Yalnızca hızlı deneme için")
    parser.add_argument("--out-dir", type=Path, default=None,
                        help="CSV ve optuna.db klasörü (varsayılan: results/, geçici bölmede results/smoke/)")
    args = parser.parse_args(argv)

    dev = config.using_dev_split()
    out_dir = args.out_dir or (config.RESULTS_DIR / "smoke" if dev else config.RESULTS_DIR)
    if dev and out_dir.resolve() == config.RESULTS_DIR.resolve():
        sys.exit("Geçici bölmeyle results/'a yazılmaz (gerçek sonuçlara karışır). --out-dir results/smoke kullanın.")
    inside_results = out_dir.resolve().is_relative_to(config.RESULTS_DIR.resolve())
    inside_smoke = out_dir.resolve().is_relative_to((config.RESULTS_DIR / "smoke").resolve())
    if dev and inside_results and not inside_smoke and not out_dir.resolve().is_relative_to(config.output_dir().resolve()):
        parser.error("Geçici bölme için results/smoke, results/dev veya results dışında bir --out-dir kullanın.")
    if args.max_trials is not None:
        if args.max_trials < 1:
            parser.error("--max-trials pozitif olmalı.")
        if not dev and (not args.out_dir or inside_results and not inside_smoke):
            parser.error("Resmî split smoke çalışması için ayrı --out-dir verin.")

    seeds = args.seeds or method_seeds(args.method)
    if len(seeds) != len(set(seeds)) or not set(seeds).issubset(method_seeds(args.method)):
        parser.error(f"{args.method} seed'leri {method_seeds(args.method)} içinden tekrarsız seçilmeli.")

    start = time.perf_counter()
    with forbid_splits("val", "test"):
        X, y, idx = load_split("train")
        groups = idx["group_id"].to_numpy()
        per_model = {m: budget(m) if args.max_trials is None else min(budget(m), args.max_trials) for m in args.models}
        total = sum(per_model.values()) * len(seeds)
        log.info(f"Yöntem={args.method} | modeller={args.models} | seed'ler={seeds} | "
                 f"train={X.shape} | toplam deneme={total} | çıktı={results_path(args.method, out_dir)}"
                 f"{' [GEÇİCİ bölme]' if dev else ''}")
        for seed in seeds:
            for model in args.models:
                try:
                    run(args.method, model, seed, X, y, groups, n_jobs=args.n_jobs, max_trials=args.max_trials,
                        out_dir=out_dir)
                except ValueError as exc:
                    parser.exit(1, f"HPO durdu: {exc}\n")
    log.info(f"Bitti: {(time.perf_counter() - start) / 60:.1f} dk")
    return out_dir


if __name__ == "__main__":
    main()
