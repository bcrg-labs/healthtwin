from __future__ import annotations

import math

import numpy as np
from scipy.signal import lfilter

from healthtwin.rolling import lag

DECLARED_KEYS = ("steps", "sleep")
PUBLIC_KEYS = ("weekend", "season", "sseason", "W")


def ar1(rng: np.random.Generator, R: int, m: int, phi: float, sd: float = 1.0) -> np.ndarray:
    e = rng.normal(size=(R, m)) * sd * math.sqrt(1 - phi ** 2)
    x0 = rng.normal(size=(R, 1)) * sd
    return lfilter([1.0], [1.0, -phi], e, axis=1, zi=phi * x0)[0]


def episodes(rng: np.random.Generator, R: int, m: int, p: float, lo: int, hi: int) -> np.ndarray:
    out = np.zeros((R, m))
    st = np.argwhere(rng.random((R, m)) < p)
    ln = rng.integers(lo, hi + 1, size=len(st))
    for (r, s), L in zip(st, ln):
        out[r, s:s + L] = 1.0
    return out


def generate(rng: np.random.Generator, R: int, m: int, warmup_days: int) -> dict[str, np.ndarray]:
    t = np.arange(m)[None, :]
    doy0 = rng.integers(365, size=(R, 1))
    season = np.cos(2 * np.pi * (doy0 + t) / 365.0)
    sseason = np.sin(2 * np.pi * (doy0 + t) / 365.0)
    weekend = (((t + rng.integers(7, size=(R, 1))) % 7) >= 5).astype(float)
    fit = ar1(rng, R, m, 0.985)
    W = ar1(rng, R, m, 0.7)
    ill = episodes(rng, R, m, 1 / 150, 3, 10)
    bb = np.zeros((R, m))
    for i in np.flatnonzero(rng.random(R) < 0.08):
        bb[i, rng.integers(warmup_days, m - 100):] = 1.0
    steps = np.clip(8000 + 1500 * fit - 1000 * weekend - 400 * season - 3000 * ill - 300 * W
                    + 1800 * ar1(rng, R, m, 0.3), 300, None)
    sleep = 420 + 25 * weekend + 30 * ill + 35 * ar1(rng, R, m, 0.2)
    base = np.clip(62 + 6 * rng.normal(size=(R, 1)), 45, 85)
    amp = np.clip(2.4 + 0.4 * rng.normal(size=(R, 1)), 1.6, 3.4)
    rhr = (base - 1.2 * fit + 1.0 * season + 0.8 * weekend + 0.8 * W + 6.0 * ill
           + 0.4 * (lag(steps) - 8000) / 2000 - 0.4 * (sleep - 420) / 35
           + amp * ar1(rng, R, m, 0.75) - 8.0 * bb)
    U = np.rint(rhr)
    return dict(season=season, sseason=sseason, weekend=weekend, W=W, ill=ill, bb=bb,
                steps=steps, sleep=sleep, rhr=rhr, U=U)


def warmup_stats(U: np.ndarray, warmup_days: int) -> tuple[np.ndarray, np.ndarray]:
    mU = U[:, :warmup_days].mean(1, keepdims=True)
    medU = np.median(U[:, :warmup_days], axis=1, keepdims=True)
    return mU, medU


def population_summary(d: dict[str, np.ndarray], warmup_days: int) -> dict[str, float]:
    U = d["U"]; A0 = warmup_days
    sdU = U[:, 30:A0].std(1)
    return dict(
        rhr_mean=round(float(U[:, :A0].mean()), 2),
        within_sd_median=round(float(np.median(sdU)), 2),
        lag1_autocorr_median=round(float(np.median(
            [np.corrcoef(u[30:A0 - 1], u[31:A0])[0, 1] for u in U])), 3),
        frac_days_ill=round(float(d["ill"].mean()), 3),
        frac_beta_blocker=round(float((d["bb"].max(1) > 0).mean()), 3))
