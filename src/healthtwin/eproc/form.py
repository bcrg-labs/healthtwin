from __future__ import annotations

import numpy as np

LAG_GROUPS = ((0, 0, "today's value"), (1, 1, "yesterday's value (1 day)"),
              (2, 7, "the last week (2 to 7 days)"), (8, 28, "the last month (8 to 28 days)"),
              (29, 120, "older values (29 to 120 days)"))
MAX_LAG = 120


def lag_z_scores(residuals: np.ndarray, zeta: np.ndarray, max_lag: int = MAX_LAG) -> np.ndarray:
    n = residuals.shape[1]
    max_lag = min(max_lag, n - 2)
    z = zeta[:, :n]
    out = np.zeros((residuals.shape[0], max_lag + 1))
    for l in range(max_lag + 1):
        r, e = residuals[:, l:], z[:, :n - l]
        r = r - r.mean(1, keepdims=True); e = e - e.mean(1, keepdims=True)
        denom = np.sqrt((r ** 2).sum(1) * (e ** 2).sum(1))
        corr = np.divide((r * e).sum(1), denom, out=np.zeros(len(r)), where=denom > 0)
        out[:, l] = corr * np.sqrt(n - l)
    return out


def group_scores(lag_z: np.ndarray, groups=LAG_GROUPS) -> np.ndarray:
    cols = []
    for a, b, _ in groups:
        b = min(b, lag_z.shape[1] - 1)
        cols.append(lag_z[:, a:b + 1].sum(1) / np.sqrt(max(b - a + 1, 1)) if a <= b else np.zeros(lag_z.shape[0]))
    return np.stack(cols, axis=1)


def likely_form(scores: np.ndarray, groups=LAG_GROUPS) -> str:
    return groups[int(np.argmax(np.abs(scores)))][2]


def form_scores(residuals: np.ndarray, zeta_audit: np.ndarray) -> np.ndarray:
    return group_scores(lag_z_scores(residuals, zeta_audit))
