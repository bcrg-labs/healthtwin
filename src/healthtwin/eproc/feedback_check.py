from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from healthtwin.config import SimParams
from healthtwin.eproc.private import N_U_BINS, PrivateCache, PrivateResult, private_test
from healthtwin.rolling import lag, lag_group_mean, past_mean

TARGETS = {"steps": lambda d: (d["steps"] - 8000) / 2000,
           "sleep": lambda d: (d["sleep"] - 420) / 35}

IU0, IUB = 8, 15
DEFAULT_WINDOW = 35


def feats_feedback(d: dict[str, np.ndarray], target: str, mU: np.ndarray, medU: np.ndarray,
                   groups: Sequence[tuple[int, int]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if target not in TARGETS:
        raise ValueError(f"unknown target {target!r}; expected one of {tuple(TARGETS)}")
    y = TARGETS[target](d)
    other = next(TARGETS[k](d) for k in TARGETS if k != target)
    U = d["U"]
    cols = [np.ones_like(y), lag(y), past_mean(y, 7), lag(other)]
    pub = [d["weekend"], d["season"], d["sseason"], d["W"]]
    ul = [(lag_group_mean(U, a, b) - mU) / 3 for a, b in groups]
    ub = np.clip(U - medU, -6, 6).astype(int) + 6
    ohu = np.zeros(y.shape + (N_U_BINS,)); np.put_along_axis(ohu, ub[..., None], 1.0, axis=2)
    X = np.concatenate([np.stack(cols + pub + ul, axis=2), ohu], axis=2)
    return X.astype(np.float32), ub, y


@dataclass
class FeedbackResult:
    K: int
    first_alarm: np.ndarray
    log_e_path: np.ndarray
    per_target: dict[str, PrivateResult]

    def flagged(self, horizon: int | None = None) -> np.ndarray:
        return np.isfinite(self.first_alarm) if horizon is None else self.first_alarm < horizon


def feedback_check(d: dict[str, np.ndarray], mU: np.ndarray, medU: np.ndarray,
                   streams: Sequence[tuple[np.ndarray, np.ndarray]], params: SimParams,
                   K: int = DEFAULT_WINDOW) -> FeedbackResult:
    per_target = {}
    for target in TARGETS:
        X, ub, y = feats_feedback(d, target, mU, medU, params.lag_groups)
        cache = PrivateCache.from_features(X, ub, IU0, IUB, params, K)
        per_target[target] = private_test(y, cache, streams)
    paths = np.stack([r.log_e_path for r in per_target.values()])
    log_e = np.logaddexp.reduce(paths, axis=0) - math.log(len(per_target))
    hit = log_e >= math.log(1 / params.alpha)
    first = np.where(hit.any(1), hit.argmax(1) + K, np.inf)
    return FeedbackResult(K=K, first_alarm=first, log_e_path=log_e, per_target=per_target)
