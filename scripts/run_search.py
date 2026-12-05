"""Hiperparametre aramasını çalıştırır ve sonuçları results/<yöntem>_results.csv'ye yazar.

Aramalar yalnızca TRAIN bölmesinde, 5 katlı gruplu CV ile yapılır (splits.csv gerekir).
Yarıda kesilirse aynı komutu tekrar çalıştırın; kaldığı yerden devam eder.

Örnekler:
    python scripts/run_search.py --method grid
    python scripts/run_search.py --method random --models svm mlp
    python scripts/run_search.py --method bayes --seeds 42 43 --n-jobs 5
    python scripts/run_search.py --method grid --models logreg --max-trials 2   # hızlı deneme
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from zeytingoz import config  # noqa: E402
from zeytingoz.data import load_split  # noqa: E402
from zeytingoz.models import MODEL_NAMES  # noqa: E402
from zeytingoz.search import METHODS, results_path, run  # noqa: E402
from zeytingoz.search_spaces import budget  # noqa: E402
from zeytingoz.utils import get_logger, set_seed  # noqa: E402

log = get_logger()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--method", required=True, choices=METHODS)
    parser.add_argument("--models", nargs="+", default=MODEL_NAMES, choices=MODEL_NAMES)
    parser.add_argument("--seeds", nargs="+", type=int, default=None,
                        help="Varsayılan: grid için 42, random/bayes için 42 43 44 45 46")
    parser.add_argument("--n-jobs", type=int, default=1, help="CV katlarını paralel koştur (ör. 5)")
    parser.add_argument("--max-trials", type=int, default=None, help="Yalnızca hızlı deneme için")
    args = parser.parse_args()

    seeds = args.seeds or ([config.SEED] if args.method == "grid" else config.SEEDS)
    X, y, idx = load_split("train")
    groups = idx["group_id"].to_numpy()
    total = sum(budget(m) for m in args.models) * len(seeds)
    log.info(f"Yöntem={args.method} | modeller={args.models} | seed'ler={seeds} | "
             f"train={X.shape} | toplam deneme={total} | çıktı={results_path(args.method)}")

    start = time.perf_counter()
    for seed in seeds:
        for model in args.models:
            set_seed(seed)
            run(args.method, model, seed, X, y, groups, n_jobs=args.n_jobs, max_trials=args.max_trials)
    log.info(f"Bitti: {(time.perf_counter() - start) / 60:.1f} dk")


if __name__ == "__main__":
    main()
