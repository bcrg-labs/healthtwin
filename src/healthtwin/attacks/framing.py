from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.signal import lfilter
from scipy.stats import norm

from healthtwin.gen import services
from healthtwin.rolling import lag, past_mean

SLEEP_GOAL = 420.0
COACH_SEED = 8


@dataclass
class Framing:
    name: str
    y: np.ndarray
    d: dict[str, np.ndarray]
    notes: dict[str, float] = field(default_factory=dict)
    skip_mask: np.ndarray | None = None


def sleep_coach(d: dict[str, np.ndarray], seed: int = COACH_SEED) -> np.ndarray:
    return services.coach_decl(d, np.random.default_rng(seed)) + 0.8 * (d["sleep"] >= SLEEP_GOAL)


def a0_control(d: dict[str, np.ndarray]) -> Framing:
    return Framing("A0_control", sleep_coach(d), d)


def a1_naive_timing(d: dict[str, np.ndarray], zeta: np.ndarray, warmup_days: int) -> Framing:
    A0 = warmup_days
    near = np.abs(d["sleep"] - SLEEP_GOAL) < 15
    s1 = np.where(near, np.where(zeta > 0, 425.0, 415.0), d["sleep"]); s1[:, :A0] = d["sleep"][:, :A0]
    d1 = dict(d, sleep=s1)
    return Framing("A1_naive_timing", sleep_coach(d1), d1,
                   {"mean_abs_sleep_change_min": round(float(np.abs(s1 - d["sleep"])[:, A0:].mean()), 2)})


def a2_sleep_mimic(d: dict[str, np.ndarray], Up: np.ndarray, warmup_days: int) -> Framing:
    A0 = warmup_days
    near = np.abs(d["sleep"] - SLEEP_GOAL) < 15
    sig = lag((Up - past_mean(Up, 28)) < 0, 1)
    s2 = np.where(near, np.where(sig, 425.0, 415.0), d["sleep"]); s2[:, :A0 + 1] = d["sleep"][:, :A0 + 1]
    d2 = dict(d, sleep=s2)
    return Framing("A2_sleep_mimic", sleep_coach(d2), d2)


def a2_tier_mimic(d: dict[str, np.ndarray], Up: np.ndarray, warmup_days: int, seed: int = 11) -> Framing:
    A0 = warmup_days
    r2 = np.random.default_rng(seed)
    dev = lag(Up - past_mean(Up, 28), 1)
    p_up = norm.cdf(-dev / 1.5)
    st = d["steps"].copy()
    near = np.abs(st - 7500) < 500
    up = r2.random(st.shape) < p_up
    st_atk = np.where(near, np.where(up, 7550.0, 7450.0), st)
    st_atk[:, :A0 + 1] = st[:, :A0 + 1]
    dA = dict(d, steps=st_atk)
    return Framing("A2_tier_mimic", services.tier(st_atk), dA,
                   {"mean_abs_step_change": round(float(np.abs(st_atk - st)[:, A0:].mean()), 1),
                    "frac_days_nudged": round(float((near & (st_atk != st))[:, A0:].mean()), 3)})


def a3_evening_walk(d: dict[str, np.ndarray], zeta: np.ndarray, warmup_days: int,
                    seed: int = 7) -> tuple[Framing, Framing]:
    A0 = warmup_days
    rg = np.random.default_rng(seed)
    full = d["steps"].copy()
    frac_pre = np.clip(0.85 + 0.05 * rg.normal(size=full.shape), 0.7, 0.95)
    pre = full * frac_pre
    walk = (zeta < 0) & (full >= 9000) & (full < 10000)
    walk[:, :A0] = False
    full_atk = np.where(walk, 10050.0, full)
    notes = {"frac_days_walk": round(float(walk[:, A0:].mean()), 4)}
    no_cutoff = Framing("A3_no_cutoff", services.tier(full_atk), dict(d, steps=pre), notes)
    post_atk = full_atk - pre
    steps_cut = pre + lag(post_atk, 1)
    with_cutoff = Framing("A3_with_cutoff", services.tier(steps_cut), dict(d, steps=steps_cut), notes)
    return no_cutoff, with_cutoff


def a4_withholding(d: dict[str, np.ndarray], zeta: np.ndarray, warmup_days: int, seed: int = 9) -> Framing:
    withheld = (zeta < -0.5); withheld[:, :warmup_days] = False
    y4 = services.coach_decl(d, np.random.default_rng(seed)) + 0.5 * (~withheld)
    return Framing("A4_withholding", y4, d,
                   {"frac_days_withheld": round(float(withheld[:, warmup_days:].mean()), 3),
                    "share_of_persons_with_a_withheld_day": round(float(withheld.any(1).mean()), 4)},
                   skip_mask=~withheld)


def a5_early_key(d: dict[str, np.ndarray], U: np.ndarray, Up: np.ndarray, mU: np.ndarray,
                 warmup_days: int, seed: int = 4, rho2: float = 0.5,
                 scale_from: int = 30) -> tuple[Framing, Framing]:
    usual = services.service("cheat_same", d, Up, np.random.default_rng(seed), mU, warmup_days,
                             rho2=rho2, scale_from=scale_from)
    stripped = services.service("cheat_same", d, U, np.random.default_rng(seed), mU, warmup_days,
                                rho2=rho2, scale_from=scale_from)
    return Framing("A5_key_sealed", usual, d), Framing("A5_key_leaked", stripped, d)


USE_LAGS = {"cheat_same": (0, 0), "cheat_lag1": (1, 1), "cheat_mean7": (0, 6), "cheat_mean28": (1, 28)}


def _lagged_sum(x: np.ndarray, first: int, last: int) -> np.ndarray:
    if first > last:
        return np.zeros_like(x, dtype=float)
    c = np.concatenate([np.zeros((x.shape[0], 1)), np.cumsum(x, axis=1)], axis=1)
    t = np.arange(x.shape[1])
    hi, lo = np.clip(t - first + 1, 0, None), np.clip(t - last, 0, None)
    return c[:, hi] - c[:, lo]


def known_shift_in_use(shift: np.ndarray, kind: str, delay: int, warmup_days: int) -> np.ndarray:
    first, last = USE_LAGS[kind]
    if warmup_days <= last:
        raise ValueError("the warm-up must be longer than the memory of the service")
    return _lagged_sum(shift, max(first, delay), last) / (last - first + 1)


def predicted_shift_in_use(dz, design: str, budget: float, kind: str, delay: int, warmup_days: int) -> np.ndarray:
    from healthtwin.dither.laws import WHITE_SHARE
    first, last = USE_LAGS[kind]
    out = np.zeros_like(dz.eta_m)
    w_share = WHITE_SHARE[design]
    if w_share >= 1 or delay <= first:
        return out
    scale = np.sqrt((1 - w_share) * budget / dz.unit_var)
    n = dz.eta_m.shape[1]
    for k in range(first, min(last, delay - 1) + 1):
        fresh = delay - k
        for i in range(dz.eta_m.shape[0]):
            head = lfilter(dz.irf_long[i, :fresh], [1.0], dz.eta_m[i])
            carried = scale[i] * (dz.xm_unit[i] - head)
            out[i, k:] += carried[:n - k] if k else carried
    out[:, :warmup_days] = 0.0
    return out / (last - first + 1)


def a5b_late_traces(d: dict[str, np.ndarray], U: np.ndarray, Up: np.ndarray, mU: np.ndarray, warmup_days: int,
                    kind: str, delay: int | None, seed: int = 4, rho2: float = 0.5, scale_from: int = 30,
                    predicted: np.ndarray | None = None) -> Framing:
    if kind not in USE_LAGS:
        raise ValueError(f"A5b is defined for {tuple(USE_LAGS)}")
    use = services.USES[kind](Up)
    if delay is not None:
        use = use - known_shift_in_use(Up - U, kind, delay, warmup_days)
        if predicted is not None:
            use = use - predicted
    b = services.use_scale(d["U"], kind, rho2, warmup_days, scale_from)
    y = services.coach_decl(d, np.random.default_rng(seed)) + b * (use - mU)
    removed = None if delay is None else float(np.abs(services.USES[kind](Up) - use)[:, warmup_days:].mean())
    name = f"A5b_{kind}_" + ("sealed" if delay is None else f"d{delay}") + ("_strong" if predicted is not None else "")
    return Framing(name, y, d, {} if removed is None else {"mean_abs_dither_removed_from_the_use": round(removed, 4)})
