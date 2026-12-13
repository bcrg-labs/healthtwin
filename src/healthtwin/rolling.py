from __future__ import annotations

import numpy as np


def lag(x: np.ndarray, k: int = 1) -> np.ndarray:
    if k == 0:
        return x
    return np.concatenate([np.repeat(x[:, :1], k, axis=1), x[:, :-k]], axis=1)


def past_mean(x: np.ndarray, w: int) -> np.ndarray:
    c = np.concatenate([np.zeros((x.shape[0], 1)), np.cumsum(x, axis=1)], axis=1)
    i = np.arange(x.shape[1]); lo = np.maximum(0, i - w)
    out = (c[:, i] - c[:, lo]) / np.maximum(i - lo, 1)
    out[:, 0] = x[:, 0]
    return out


def incl_mean(x: np.ndarray, w: int) -> np.ndarray:
    c = np.concatenate([np.zeros((x.shape[0], 1)), np.cumsum(x, axis=1)], axis=1)
    i = np.arange(x.shape[1]); lo = np.maximum(0, i + 1 - w)
    return (c[:, i + 1] - c[:, lo]) / (i + 1 - lo)


def lag_group_mean(x: np.ndarray, a: int, b: int) -> np.ndarray:
    c = np.concatenate([np.zeros((x.shape[0], 1)), np.cumsum(x, axis=1)], axis=1)
    i = np.arange(x.shape[1])
    hi = np.maximum(i - a + 1, 1); lo = np.clip(i - b + 1, 0, None)
    lo = np.minimum(lo, hi - 1)
    return (c[:, hi] - c[:, lo]) / (hi - lo)
