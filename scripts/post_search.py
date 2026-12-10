"""Aramalar bittikten sonraki adımları sırayla çalıştırır: kontrol -> Optuna analizi ->
öğrenme eğrileri -> kalibrasyon ve çekimser kalma eşiği.

0. Kontrol: results/{grid,random,bayes}_results.csv ve results/optuna.db var mı, her
   yöntem / model / seed beklenen sayıda deneme içeriyor mu (bütçe: search_spaces.budget;
   seed'ler: grid için config.SEED, random ve bayes için config.SEEDS). Eksik varsa hangi
   yöntem/model/seed'in eksik olduğu yazılır ve hiçbir adım çalışmaz.
1. scripts/analyze_optuna.py
2. scripts/learning_curves.py      --model --params
3. scripts/calibrate_threshold.py  --model --params

Model ve parametreler elle verilir; "en iyi" model otomatik seçilmez (ekip kararı).
Adımlar aynı süreçte, her script'in kendi main(argv)'siyle çalışır. Bir adım hata verirse
durulur. Tüm adımlar data.forbid_splits("test") içinde çalışır: bir adım test bölmesini
yüklemeye kalkarsa hata verir. Sonunda her adımın süresi ve yazdığı dosyalar özetlenir.

Geçici bölmede (ZEYTINGOZ_SPLITS_PATH) results/smoke/ kontrol edilir; --max-trials yalnızca
orada kullanılabilir (run_search.py --max-trials ile yapılan smoke aramalar için).

Kullanım:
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

import optuna

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from zeytingoz import config  # noqa: E402
from zeytingoz.calibration import RULES  # noqa: E402
from zeytingoz.data import forbid_splits  # noqa: E402
from zeytingoz.models import MODEL_NAMES  # noqa: E402
from zeytingoz.protocol import MANIFEST_NAME, data_hashes, method_seeds  # noqa: E402
from zeytingoz.protocol import read_manifest  # noqa: E402
from zeytingoz.search import (  # noqa: E402
    METHODS, check_deterministic_rows, read_result_rows, results_path, same_result_row, storage_url,
    stored_bayes_row, valid_scores,
)
from zeytingoz.search_spaces import budget  # noqa: E402
from zeytingoz.utils import get_logger  # noqa: E402

log = get_logger()
SCRIPTS_DIR = Path(__file__).resolve().parent
STEP_NAMES = ["analyze_optuna", "learning_curves", "calibrate_threshold"]


# --- 0. Kontrol --------------------------------------------------------------------
def expected_trials(models: list[str], max_trials: int | None = None) -> dict[tuple[str, str, int], int]:
    """(yöntem, model, seed) -> beklenen deneme sayısı."""
    out = {}
    for method in METHODS:
        for model in models:
            n = budget(model) if max_trials is None else min(budget(model), max_trials)
            for seed in method_seeds(method):
                out[(method, model, seed)] = n
    return out


def _fmt_trials(trials) -> str:
    trials = sorted(trials)
    return ", ".join(map(str, trials[:10])) + (f" ... (+{len(trials) - 10})" if len(trials) > 10 else "")


def check_results(base: Path, models: list[str], max_trials: int | None = None) -> tuple[list[str], list[str]]:
    """(eksikler, uyarılar). Eksik listesi boş değilse sonraki adımlar çalıştırılmamalı."""
    expected = expected_trials(models, max_trials)
    missing: list[str] = []
    warnings: list[str] = []

    try:
        manifest = read_manifest(base / MANIFEST_NAME)
        identity = manifest["protocol_hash"]
        if any(manifest["protocol"]["data"].get(k) != value for k, value in data_hashes().items()):
            raise ValueError("Arama manifestinin split veya embedding hash'leri aktif verilerle uyuşmuyor.")
    except (KeyError, OSError, ValueError) as exc:
        return [str(exc)], warnings

    bayes_rows = {}
    for method in METHODS:
        path = results_path(method, base)
        if not path.exists():
            missing.append(f"{method}: {_rel(path)} yok (python scripts/run_search.py --method {method})")
            continue
        try:
            rows = read_result_rows(path, method, identity)
            if method != "bayes":
                check_deterministic_rows(rows, method)
        except ValueError as exc:
            missing.append(str(exc))
            continue
        valid = {key: row for key, row in rows.items() if valid_scores(row)}
        if method == "bayes":
            bayes_rows = valid
        for (m, model, seed), n in expected.items():
            if m != method:
                continue
            got = {trial for mo, s, trial in valid if (mo, s) == (model, seed)}
            key = f"{method}/{model}/seed={seed}"
            if method == "bayes":
                if len(got) < n:
                    missing.append(f"{key}: {len(got)}/{n} deneme")
            else:
                lacking = set(range(n)) - got
                if lacking:
                    missing.append(f"{key}: {len(got & set(range(n)))}/{n} deneme; eksik trial: {_fmt_trials(lacking)}")
            if len(got) > n:
                warnings.append(f"{key}: beklenen {n}, bulunan {len(got)} deneme (fazla)")

    db = base / "optuna.db"
    if not db.exists():
        missing.append(f"bayes: {_rel(db)} yok")
    else:
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        storage = storage_url(db)
        names = set(optuna.get_all_study_names(storage))
        for (method, model, seed), n in expected.items():
            if method != "bayes":
                continue
            name = f"{model}_seed{seed}"
            key = f"bayes/{model}/seed={seed}"
            if name not in names:
                missing.append(f"{key}: optuna.db'de '{name}' çalışması yok")
                continue
            study = optuna.load_study(study_name=name, storage=storage)
            if study.user_attrs.get("protocol_hash") != identity:
                missing.append(f"{key}: Optuna protocol_hash değeri yok veya uyuşmuyor.")
                continue
            complete = [trial for trial in study.get_trials(deepcopy=False) if trial.state == optuna.trial.TrialState.COMPLETE]
            if len(complete) < n:
                missing.append(f"{key}: optuna.db'de {len(complete)}/{n} tamamlanmış deneme")
            try:
                recorded = {t.number: stored_bayes_row(t, model, seed, identity) for t in complete}
            except ValueError as exc:
                missing.append(str(exc))
                continue
            csv_rows = {t: row for (mo, s, t), row in bayes_rows.items() if (mo, s) == (model, seed)}
            if recorded.keys() != csv_rows.keys() or any(
                not same_result_row(csv_rows[t], row) for t, row in recorded.items()
            ):
                missing.append(f"{key}: Optuna ve CSV kayıtları uyuşmuyor. Bayes aramasını aynı dizinde sürdürün.")
    return missing, warnings


# --- 1-3. Adımlar ------------------------------------------------------------------
class StepResult:
    # dataclass değil: script'ler sys.modules'a kaydedilmeden yüklenince (testler) dataclass kırılıyor.
    def __init__(self, name: str, argv: list[str]):
        self.name, self.argv = name, argv
        self.seconds, self.ok, self.error = 0.0, False, ""
        self.outputs: list[Path] = []


def step_argv(name: str, args: argparse.Namespace, base: Path) -> list[str]:
    model_args = ["--model", args.model, "--params", json.dumps(args.params, ensure_ascii=False)]
    if name == "analyze_optuna":
        return ["--models", *args.models, "--db", str(base / "optuna.db"),
                "--out-dir", str(base / "figures" / "optuna")]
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
    print(f"0. Kontrol: {', '.join(_rel(results_path(m, base)) for m in METHODS)}, {_rel(base / 'optuna.db')}")
    for method in METHODS:
        seeds = method_seeds(method)
        total = sum(n for (me, _, _), n in expected.items() if me == method)
        print(f"   {method:6s}: {len(args.models)} model x {len(seeds)} seed {seeds} = {total} deneme")
    for i, name in enumerate(STEP_NAMES, 1):
        print(f"{i}. {_command(name, step_argv(name, args, base))}")
    print('\nTüm adımlar data.forbid_splits("test") içinde: test bölmesi hiçbir adımda yüklenmez.')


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
    parser.add_argument("--model", required=True, choices=MODEL_NAMES,
                        help="Öğrenme eğrisi ve kalibrasyonun modeli (ekip kararı; otomatik seçilmez)")
    parser.add_argument("--params", required=True, type=json.loads,
                        help="Modelin hiperparametreleri (JSON), ör. '{\"C\": 10}'")
    parser.add_argument("--models", nargs="+", default=MODEL_NAMES, choices=MODEL_NAMES,
                        help="Kontrol edilecek ve Optuna analizine girecek modeller (varsayılan: hepsi)")
    parser.add_argument("--max-trials", type=int, default=None,
                        help="Yalnızca geçici bölmede: run_search.py --max-trials ile yapılan smoke aramalar için")
    parser.add_argument("--results-dir", type=Path, default=None, help="Arama CSV, manifest ve Optuna DB klasörü")
    parser.add_argument("--n-jobs", type=int, default=1, help="Öğrenme eğrisi için paralel iş sayısı")
    parser.add_argument("--sizes", type=int, default=8, help="learning_curves.py --sizes")
    parser.add_argument("--n-values", type=int, default=9, help="learning_curves.py --n-values")
    parser.add_argument("--rule", default="accuracy", choices=RULES, help="calibrate_threshold.py --rule")
    parser.add_argument("--target", type=float, default=0.97, help="calibrate_threshold.py --target")
    parser.add_argument("--dry-run", action="store_true", help="Yalnızca neyin hangi sırayla çalışacağını göster")
    args = parser.parse_args(argv)
    if not isinstance(args.params, dict):
        parser.error("--params bir JSON nesnesi olmalı, ör. '{\"C\": 10}'")

    dev = config.using_dev_split()
    if args.max_trials is not None and not dev:
        sys.exit("--max-trials yalnızca geçici bölmede kullanılır; gerçek sonuçlar tam bütçeyle kontrol edilir.")
    base = args.results_dir or (config.RESULTS_DIR / "smoke" if dev else config.RESULTS_DIR)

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
    with forbid_splits("test"):
        for name in STEP_NAMES:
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
