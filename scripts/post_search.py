"""Aramalar bittikten sonraki adımları sırayla çalıştırır: kontrol -> Optuna analizi ->
öğrenme eğrileri -> kalibrasyon ve çekimser kalma eşiği.

0. Kontrol: results/hpo/{grid,random,bayes}/ içindeki sonuçlar ve bayes/optuna.db var mı, her
   yöntem / model / seed beklenen sayıda deneme içeriyor mu (bütçe: search_spaces.budget;
   seed'ler: grid için config.SEED, random ve bayes için config.SEEDS). Eksik varsa hangi
   yöntem/model/seed'in eksik olduğu yazılır ve hiçbir adım çalışmaz.
1. scripts/analyze_optuna.py
2. scripts/learning_curves.py      --model --params
3. scripts/calibrate_threshold.py  --model --params

Model ve parametreler elle verilir; "en iyi" model otomatik seçilmez (ekip kararı).
--steps ile adımlar seçilebilir: öğrenme eğrisi ve kalibrasyon model seçiminden sonra, yalnızca
seçilen model için çalıştırılır; o zamana kadar `--steps analyze_optuna` yeterlidir ve
--model / --params gerekmez. Val'e dokunan adım (calibrate_threshold) seçilmemişse val de yasaklanır.
Adımlar aynı süreçte, her script'in kendi main(argv)'siyle çalışır. Bir adım hata verirse
durulur. Tüm adımlar data.forbid_splits("test") içinde çalışır (val de, seçilen adımlar ona
ihtiyaç duymuyorsa): bir adım yasak bölmeyi yüklemeye kalkarsa hata verir. Sonunda her
adımın süresi ve yazdığı dosyalar özetlenir.

Geçici bölmede (ZEYTINGOZ_SPLITS_PATH) results/smoke/ kontrol edilir; --max-trials yalnızca
orada kullanılabilir (run_search.py --max-trials ile yapılan smoke aramalar için).

Kullanım:
    python scripts/post_search.py --steps analyze_optuna
    python scripts/post_search.py --model svm --params '{"C": 10, "gamma": 0.0005}' --dry-run
    python scripts/post_search.py --model svm --params '{"C": 10, "gamma": 0.0005}' --n-jobs 5
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import shlex
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from zeytingoz import config  # noqa: E402
from zeytingoz.analysis import budget_issues, expected_trials, inspect_search_results, method_directories  # noqa: E402
from zeytingoz.calibration import RULES  # noqa: E402
from zeytingoz.data import forbid_splits, load_split  # noqa: E402
from zeytingoz.models import MODEL_NAMES  # noqa: E402
from zeytingoz.protocol import METHODS, SCIENTIFIC_HASH, make_manifest, method_seeds  # noqa: E402
from zeytingoz.search import results_path, results_root  # noqa: E402
from zeytingoz.utils import get_logger  # noqa: E402

log = get_logger()
SCRIPTS_DIR = Path(__file__).resolve().parent
STEP_NAMES = ["analyze_optuna", "learning_curves", "calibrate_threshold"]
MODEL_STEPS = {"learning_curves", "calibrate_threshold"}  # --model ve --params ister
VAL_STEPS = {"calibrate_threshold"}  # val bölmesini yükler


def forbidden_splits(steps: list[str]) -> tuple[str, ...]:
    """Adımlar çalışırken yasak bölmeler: test her zaman, val de hiçbir adım ona ihtiyaç duymuyorsa."""
    return ("test",) if VAL_STEPS & set(steps) else ("val", "test")


# --- 0. Kontrol --------------------------------------------------------------------
def check_results(base: Path, models: list[str], max_trials: int | None = None) -> tuple[list[str], list[str]]:
    """(Eksikler, uyarılar). Eksik varsa sonraki adımlar çalıştırılmaz."""
    try:
        results = inspect_search_results(method_directories(base))
        if results.scientific_hash is not None:
            with forbid_splits("val", "test"):
                X, y, index = load_split("train")
                active = make_manifest(X, y, index["group_id"].to_numpy())
            if results.scientific_hash != active[SCIENTIFIC_HASH]:
                raise ValueError("Arama manifestleri aktif verilerin ve kodun bilimsel protokolüyle uyuşmuyor.")
    except (OSError, ValueError) as exc:
        return [str(exc)], []
    return results.issues + budget_issues(results, models, max_trials), results.warnings


# --- 1-3. Adımlar ------------------------------------------------------------------
class StepResult:
    # dataclass değil: script'ler sys.modules'a kaydedilmeden yüklenince (testler) dataclass kırılıyor.
    def __init__(self, name: str, argv: list[str]):
        self.name, self.argv = name, argv
        self.seconds, self.ok, self.error = 0.0, False, ""
        self.outputs: list[Path] = []


def step_argv(name: str, args: argparse.Namespace, base: Path) -> list[str]:
    if name == "analyze_optuna":
        figures_root = config.RESULTS_DIR if base == config.RESULTS_DIR / "hpo" else base
        return ["--models", *args.models, "--db", str(base / "bayes" / "optuna.db"),
                "--out-dir", str(figures_root / "figures" / "optuna")]
    model_args = ["--model", args.model, "--params", json.dumps(args.params, ensure_ascii=False)]
    if name == "learning_curves":
        return [*model_args, "--sizes", str(args.sizes), "--n-values", str(args.n_values), "--n-jobs", str(args.n_jobs)]
    if name == "calibrate_threshold":
        return [*model_args, "--rule", args.rule, "--target", str(args.target)]
    raise ValueError(name)


def load_step(name: str):
    """scripts/<name>.py'yi her seferinde yeniden yükler (main(argv) çağrılabilsin diye)."""
    spec = importlib.util.spec_from_file_location(f"post_search_{name}", SCRIPTS_DIR / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _snapshot(root: Path) -> dict[Path, tuple[int, int]]:
    if not root.exists():
        return {}
    return {p: (p.stat().st_mtime_ns, p.stat().st_size) for p in root.rglob("*") if p.is_file()}


def _rel(path: Path) -> str:
    try:
        return Path(path).resolve().relative_to(config.ROOT).as_posix()
    except ValueError:
        return str(path)


def run_step(name: str, argv: list[str]) -> StepResult:
    result = StepResult(name, argv)
    before = _snapshot(config.RESULTS_DIR)
    start = time.perf_counter()
    try:
        load_step(name).main(argv)
        result.ok = True
    except SystemExit as e:  # script'ler hatayı sys.exit("mesaj") ile bildirir
        result.ok = e.code in (None, 0)
        result.error = "" if result.ok else str(e.code)
    except Exception as e:  # noqa: BLE001 — hatayı özette göstermek için yakalanır, sonra durulur
        result.error = f"{type(e).__name__}: {e}"
        traceback.print_exc()
    result.seconds = time.perf_counter() - start
    after = _snapshot(config.RESULTS_DIR)
    result.outputs = sorted(p for p, sig in after.items() if before.get(p) != sig)
    return result


def _command(name: str, argv: list[str]) -> str:
    return shlex.join(["python", f"scripts/{name}.py", *argv])


def print_plan(base: Path, args: argparse.Namespace, dev: bool) -> None:
    expected = expected_trials(args.models, args.max_trials)
    print("[KURU ÇALIŞTIRMA] Hiçbir şey çalıştırılmadı; sırayla şunlar yapılacak:\n")
    print(f"Bölme: {_rel(config.SPLITS_PATH)}{' [GEÇİCİ]' if dev else ''}")
    print(f"0. Kontrol: {', '.join(_rel(results_path(m, base / m)) for m in METHODS)}, {_rel(base / 'bayes' / 'optuna.db')}")
    for method in METHODS:
        seeds = method_seeds(method)
        total = sum(n for (me, _, _), n in expected.items() if me == method)
        print(f"   {method:6s}: {len(args.models)} model x {len(seeds)} seed {seeds} = {total} deneme")
    for i, name in enumerate(args.steps, 1):
        print(f"{i}. {_command(name, step_argv(name, args, base))}")
    banned = forbidden_splits(args.steps)
    print(f"\nTüm adımlar data.forbid_splits({', '.join(map(repr, banned))}) içinde: "
          f"{' ve '.join(banned)} bölmesi hiçbir adımda yüklenmez.")


def print_summary(results: list[StepResult]) -> None:
    print("\nÖzet")
    for i, r in enumerate(results, 1):
        status = "tamam" if r.ok else "HATA"
        print(f"{i}. {r.name:20s} {r.seconds:8.1f} sn  {status}  {len(r.outputs)} dosya")
        for p in r.outputs:
            print(f"     {_rel(p)}")
        if r.error:
            print(f"     -> {r.error}")
    print(f"Toplam: {sum(r.seconds for r in results):.1f} sn")


def main(argv: list[str] | None = None) -> list[StepResult]:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--steps", nargs="+", default=STEP_NAMES, choices=STEP_NAMES,
                        help="Çalışacak adımlar (sıra korunur; varsayılan: hepsi)")
    parser.add_argument("--model", choices=MODEL_NAMES,
                        help="Öğrenme eğrisi ve kalibrasyonun modeli (ekip kararı; otomatik seçilmez)")
    parser.add_argument("--params", type=json.loads,
                        help="Modelin hiperparametreleri (JSON), ör. '{\"C\": 10}'")
    parser.add_argument("--models", nargs="+", default=MODEL_NAMES, choices=MODEL_NAMES,
                        help="Kontrol edilecek ve Optuna analizine girecek modeller (varsayılan: hepsi)")
    parser.add_argument("--max-trials", type=int, default=None,
                        help="Yalnızca geçici bölmede: run_search.py --max-trials ile yapılan smoke aramalar için")
    parser.add_argument("--results-dir", type=Path, default=None, help="grid, random ve bayes alt dizinlerini içeren HPO kökü")
    parser.add_argument("--n-jobs", type=int, default=1, help="Öğrenme eğrisi için paralel iş sayısı")
    parser.add_argument("--sizes", type=int, default=8, help="learning_curves.py --sizes")
    parser.add_argument("--n-values", type=int, default=9, help="learning_curves.py --n-values")
    parser.add_argument("--rule", default="accuracy", choices=RULES, help="calibrate_threshold.py --rule")
    parser.add_argument("--target", type=float, default=0.97, help="calibrate_threshold.py --target")
    parser.add_argument("--dry-run", action="store_true", help="Yalnızca neyin hangi sırayla çalışacağını göster")
    args = parser.parse_args(argv)
    args.steps = [s for s in STEP_NAMES if s in args.steps]
    needs_model = MODEL_STEPS & set(args.steps)
    if needs_model and (args.model is None or args.params is None):
        parser.error(f"{', '.join(sorted(needs_model))} için --model ve --params gerekli.")
    if args.params is not None and not isinstance(args.params, dict):
        parser.error("--params bir JSON nesnesi olmalı, ör. '{\"C\": 10}'")

    dev = config.using_dev_split()
    if args.max_trials is not None and not dev:
        sys.exit("--max-trials yalnızca geçici bölmede kullanılır; gerçek sonuçlar tam bütçeyle kontrol edilir.")
    base = args.results_dir or results_root()

    if args.dry_run:
        print_plan(base, args, dev)
        return []

    missing, warnings = check_results(base, args.models, args.max_trials)
    for w in warnings:
        log.warning(w)
    if missing:
        sys.exit("Aramalar tamamlanmamış; hiçbir adım çalıştırılmadı. Eksikler:\n  " + "\n  ".join(missing))
    n_total = sum(expected_trials(args.models, args.max_trials).values())
    log.info(f"Kontrol tamam: {_rel(base)} içinde {n_total} deneme ve optuna.db eksiksiz"
             f"{' [GEÇİCİ bölme]' if dev else ''}")

    results: list[StepResult] = []
    with forbid_splits(*forbidden_splits(args.steps)):
        for name in args.steps:
            argv_step = step_argv(name, args, base)
            log.info(f"--- {name}: {_command(name, argv_step)}")
            results.append(run_step(name, argv_step))
            if not results[-1].ok:
                print_summary(results)
                sys.exit(f"'{name}' adımı başarısız oldu; sonraki adımlar çalıştırılmadı.")
    print_summary(results)
    return results


if __name__ == "__main__":
    main()
