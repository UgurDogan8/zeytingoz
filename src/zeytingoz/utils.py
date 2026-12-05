"""Seed sabitleme, cihaz seçimi ve küçük yardımcılar."""
import logging
import os
import random
import time
from contextlib import contextmanager

import numpy as np


def set_seed(seed: int) -> None:
    """Python, NumPy ve (kuruluysa) PyTorch için seed'i sabitler."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def get_device():
    import torch

    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def get_logger(name: str = "zeytingoz") -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%H:%M:%S"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger


@contextmanager
def timer(label: str, logger: logging.Logger | None = None):
    start = time.perf_counter()
    yield
    elapsed = time.perf_counter() - start
    (logger or get_logger()).info(f"{label}: {elapsed:.1f} sn")
