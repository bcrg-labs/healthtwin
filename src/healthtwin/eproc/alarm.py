from __future__ import annotations

import math
from typing import Sequence

import numpy as np


def mixture_log_e(log_paths: np.ndarray) -> np.ndarray:
    m = log_paths.max(0)
    return m + np.log(np.exp(log_paths - m).mean(0))


def first_alarm(log_paths: np.ndarray, offset: int, first: np.ndarray, alpha: float) -> np.ndarray:
    E = mixture_log_e(log_paths)
    hit = E >= math.log(1 / alpha)
    idx = np.where(hit.any(1), hit.argmax(1) + offset, np.inf)
    return np.minimum(first, idx)


def summarize(first: np.ndarray, horizons: Sequence[int], sub: np.ndarray | None = None) -> dict:
    f = first if sub is None else first[sub]
    out = {f"by_{h}d": round(float(np.mean(f < h)), 4) for h in horizons}
    med = float(np.median(f))
    out["median_day"] = None if not np.isfinite(med) else int(med)
    out["n"] = int(len(f))
    return out


def mixture_daily_multiplier(increments: np.ndarray) -> np.ndarray:
    log_e = mixture_log_e(np.cumsum(increments, axis=2))
    return np.exp(np.diff(log_e, axis=1, prepend=0.0))
