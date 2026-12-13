from __future__ import annotations

import math

import numpy as np

from healthtwin.config import SimParams
from healthtwin.eproc.alarm import first_alarm, mixture_log_e


def pooled_log_e_path(increments: np.ndarray, members: np.ndarray | None = None) -> np.ndarray:
    inc = increments if members is None else increments[:, members]
    return mixture_log_e(np.cumsum(inc.sum(1), axis=1)[:, None, :])[0]


def group_first_alarm(increments: np.ndarray, group_size: int, params: SimParams) -> np.ndarray:
    C, N, T = increments.shape
    G = N // group_size
    glogs = np.zeros((C, G)); gfirst = np.full(G, np.inf)
    for s0 in range(0, T, params.public_refit_days):
        inc = increments[:, :, s0:s0 + params.public_refit_days]
        ginc = inc[:, :G * group_size].reshape(C, G, group_size, -1).sum(2)
        gp = glogs[:, :, None] + np.cumsum(ginc, axis=2)
        gfirst = first_alarm(gp, s0, gfirst, params.alpha)
        glogs = gp[:, :, -1]
    return gfirst


def first_crossing(log_e_path: np.ndarray, alpha: float) -> float:
    hit = log_e_path >= math.log(1 / alpha)
    return float(hit.argmax()) if hit.any() else math.inf
