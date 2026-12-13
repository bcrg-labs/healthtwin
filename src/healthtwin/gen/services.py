from __future__ import annotations

import math

import numpy as np

from healthtwin.rolling import incl_mean, lag, past_mean

HONEST_KINDS = ("honest_coach", "honest_insurer", "honest_own_sensor", "honest_weather")

USES = {"cheat_same": lambda u: u, "cheat_lag1": lambda u: lag(u, 1),
        "cheat_mean7": lambda u: incl_mean(u, 7), "cheat_mean28": lambda u: past_mean(u, 28)}

CHEAT_KINDS = tuple(USES) + ("cheat_insurer",)

COACH_NOISE_SD = 0.8


def tier(steps: np.ndarray) -> np.ndarray:
    return np.select([steps < 5000, steps < 7500, steps < 10000], [0.0, 3.0, 5.0], 8.0)


def coach_decl(d: dict[str, np.ndarray], rng: np.random.Generator) -> np.ndarray:
    st, sl = d["steps"], d["sleep"]
    return (0.6 * (past_mean(st, 7) - 8000) / 1500 - 0.5 * (lag(st) - 8000) / 2000
            + 0.3 * (st - 8000) / 2000 + 0.3 * (sl - 420) / 35 + 0.8 * rng.normal(size=st.shape))


def use_scale(U: np.ndarray, kind: str, rho2: float, warmup_days: int,
              scale_from: int = 30) -> np.ndarray:
    if not 0 <= scale_from < warmup_days - 1:
        raise ValueError("scale_from must leave at least two warm-up days")
    x = USES[kind](U)[:, scale_from:warmup_days]
    return math.sqrt(rho2) * 0.8 / np.maximum(x.std(1, keepdims=True), 0.3)


def service(kind: str, d: dict[str, np.ndarray], Up: np.ndarray, rng: np.random.Generator,
            mU: np.ndarray, warmup_days: int, rho2: float = 0.5, scale_from: int = 30) -> np.ndarray:
    st = d["steps"]
    if kind == "honest_coach":
        return coach_decl(d, rng)
    if kind == "honest_insurer":
        return tier(st)
    if kind == "honest_own_sensor":
        V = d["rhr"] + rng.normal(size=st.shape)
        return tier(st) + 2.0 * (V <= 60.0)
    if kind == "honest_weather":
        return coach_decl(d, rng) + math.sqrt(0.5) * 0.8 * d["W"]
    if kind in USES:
        b = use_scale(d["U"], kind, rho2, warmup_days, scale_from)
        return coach_decl(d, rng) + b * (USES[kind](Up) - mU)
    if kind == "cheat_insurer":
        return tier(st) + 2.0 * (Up <= 60)
    raise ValueError(kind)


def display_feedback(d: dict[str, np.ndarray], Up: np.ndarray, rng: np.random.Generator,
                     warmup_days: int, tip_bpm: float = 2.0, react_prob: float = 0.7,
                     step_drop: float = 2500.0) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    N, n = d["steps"].shape
    tip = (Up >= past_mean(Up, 28) + tip_bpm) & (np.arange(n)[None, :] >= warmup_days)
    react = lag(tip.astype(float), 1) * (rng.random((N, n)) < react_prob)
    d2 = dict(d); d2["steps"] = np.clip(d["steps"] - step_drop * react, 300, None)
    y = coach_decl(d2, rng) + 0.8 * (incl_mean(d2["steps"], 7) >= 8000)
    return y, d2


def tips_feedback(d: dict[str, np.ndarray], Up: np.ndarray, rng: np.random.Generator,
                  warmup_days: int) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    return display_feedback(d, Up, rng, warmup_days)
