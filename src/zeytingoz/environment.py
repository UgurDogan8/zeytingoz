"""Bilimsel kimliğe girmeyen HPO ortam bilgileri ve farkları."""
from __future__ import annotations

import ctypes
import hashlib
import json
import os
import platform
import sqlite3
import subprocess
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from threadpoolctl import threadpool_info

from . import config
from .objective import MODEL_N_JOBS, NATIVE_THREADS
from .protocol import protocol_hash

ENVIRONMENT_NAME = "environment.json"
SOURCE_FILES = ("config.py", "data.py", "metrics.py", "models.py", "objective.py",
                "protocol.py", "search.py", "search_spaces.py", "analysis.py")
SCRIPT_FILES = ("run_search.py", "post_search.py", "analyze_optuna.py")
DEPENDENCIES = (
    "alembic", "cloudpickle", "colorama", "colorlog", "contourpy", "cycler", "filelock", "fonttools",
    "joblib", "kiwisolver", "mako", "markupsafe", "matplotlib", "narwhals", "numpy", "optuna",
    "packaging", "pandas", "pillow", "pyparsing", "python-dateutil", "pyyaml", "scikit-learn", "scipy",
    "sqlalchemy", "threadpoolctl", "tqdm", "typing-extensions", "tzdata",
)
THREAD_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                    "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")


def _version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def _git(*args: str) -> str | None:
    try:
        return subprocess.check_output(["git", "--no-optional-locks", "-C", str(config.ROOT), *args],
                                       stderr=subprocess.DEVNULL, text=True, timeout=5).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def _ram_bytes() -> int | None:
    if platform.system() == "Windows":
        # MEMORYSTATUSEX: two DWORD fields followed by seven DWORDLONG fields.
        class MemoryStatus(ctypes.Structure):
            _fields_ = [("length", ctypes.c_uint32), ("load", ctypes.c_uint32),
                        ("total_physical", ctypes.c_uint64), ("remaining", ctypes.c_uint64 * 6)]

        status = MemoryStatus()
        status.length = ctypes.sizeof(status)
        return int(status.total_physical) if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)) else None
    try:
        return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (AttributeError, OSError, ValueError):
        return None


def _cpu_model() -> str:
    if platform.system() == "Linux":
        try:
            for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
                if line.partition(":")[0].strip() == "model name":
                    return line.partition(":")[2].strip()
        except OSError:
            pass
    return platform.processor() or platform.machine()


def collect_environment(n_jobs: int) -> dict:
    sources = [*(config.ROOT / "src" / "zeytingoz" / name for name in SOURCE_FILES),
               *(config.ROOT / "scripts" / name for name in SCRIPT_FILES)]
    status = _git("status", "--porcelain", "--untracked-files=normal")
    return {
        "python": {"version": platform.python_version(), "implementation": platform.python_implementation()},
        "platform": {"system": platform.system(), "release": platform.release(), "machine": platform.machine(),
                     "description": platform.platform()},
        "packages": {name: _version(name) for name in DEPENDENCIES},
        "sqlite": sqlite3.sqlite_version,
        "code_sha256": {
            source.relative_to(config.ROOT).as_posix():
                hashlib.sha256(source.read_text(encoding="utf-8").encode("utf-8")).hexdigest()
            for source in sources
        },
        "git": {"commit": _git("rev-parse", "HEAD"), "dirty": None if status is None else bool(status)},
        "hardware": {"cpu": _cpu_model(), "logical_cpus": os.cpu_count(), "ram_bytes": _ram_bytes()},
        "threads": {"n_jobs": n_jobs, "estimator_jobs": MODEL_N_JOBS, "native_limit": NATIVE_THREADS,
                    "environment": {key: os.environ.get(key) for key in THREAD_VARIABLES},
                    "native_libraries": sorted(
                        ({key: lib.get(key) for key in ("prefix", "internal_api", "version", "num_threads",
                                                       "threading_layer", "architecture")}
                         for lib in threadpool_info()), key=lambda lib: str(sorted(lib.items())))},
    }


def read_environments(path: Path) -> dict[str, dict]:
    try:
        environments = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(environments, dict) or any(
            not isinstance(value, dict) or protocol_hash(value) != key for key, value in environments.items()
        ):
            raise ValueError("environment_hash doğrulanamadı")
    except (OSError, TypeError, ValueError) as exc:
        raise ValueError(f"{path}: ortam kayıtları okunamadı veya geçersiz. {exc}") from exc
    return environments


def environment_differences(old: dict, new: dict, prefix: str = "") -> list[str]:
    differences = []
    for key in sorted(old.keys() | new.keys()):
        left, right = old.get(key), new.get(key)
        name = f"{prefix}{key}"
        if isinstance(left, dict) and isinstance(right, dict):
            differences.extend(environment_differences(left, right, f"{name}."))
        elif left != right:
            differences.append(f"{name}: {left!r} → {right!r}")
    return differences
