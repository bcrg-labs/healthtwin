from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from healthtwin.config import SimParams
from healthtwin.dither import laws
from healthtwin.gen import services, streams
from healthtwin.real import pmdata
from healthtwin.simulate import World, run_audit
from healthtwin.story import Story, person_story

MAX_GAP_DAYS = 2
MIN_DAYS = 80
WARMUP_DAYS = 28
BLOCK_DAYS = 14

REAL_OVERRIDES = dict(warmup_days=WARMUP_DAYS, pad_days=0, fit_start=7, private_window=35,
                      private_windows=(35,), private_primary_window=35, matched_ar_order=1, scale_from_day=7, population="real")


@dataclass
class RealSeries:
    pid: str
    frame: pd.DataFrame
    filled_days: int
    dropped_days: int

    @property
    def n_days(self) -> int:
        return len(self.frame)


def usable_series(frames: dict[str, pd.DataFrame], max_gap: int = MAX_GAP_DAYS,
                  min_days: int = MIN_DAYS) -> dict[str, RealSeries]:
    out = {}
    for pid, df in frames.items():
        a, b = pmdata.longest_complete_run(df, max_gap)
        if b - a < min_days:
            continue
        run = df.iloc[a:b]
        filled = int((~run.notna().all(axis=1)).sum())
        out[pid] = RealSeries(pid=pid, frame=run.ffill(), filled_days=filled, dropped_days=len(df) - (b - a))
    return out


def real_params(n_days: int, seed: int, n_persons: int = 1, **overrides) -> SimParams:
    audit = n_days - WARMUP_DAYS
    kw = dict(REAL_OVERRIDES, horizons=(audit,))
    kw.update(overrides)
    return SimParams(seed=seed, n_persons=n_persons, audit_days=audit, **kw)


def streams_from_frames(frames: list[pd.DataFrame]) -> dict[str, np.ndarray]:
    n = len(frames[0])
    if any(len(f) != n for f in frames):
        raise ValueError("all frames must have the same number of days")
    stack = lambda col: np.stack([f[col].to_numpy(dtype=float) for f in frames])
    doy = np.stack([f.index.day_of_year.to_numpy() - 1 for f in frames])
    rhr = stack("rhr")
    zeros = np.zeros_like(rhr)
    return dict(season=np.cos(2 * np.pi * doy / 365.0), sseason=np.sin(2 * np.pi * doy / 365.0),
                weekend=np.stack([(f.index.day_of_week.to_numpy() >= 5).astype(float) for f in frames]),
                W=zeros.copy(), ill=zeros.copy(), bb=zeros.copy(),
                steps=stack("steps"), sleep=stack("sleep"), rhr=rhr, U=np.rint(rhr))


def world_from_frames(frames: list[pd.DataFrame], seed: int, **overrides) -> World:
    params = real_params(len(frames[0]), seed, n_persons=len(frames), **overrides)
    d = streams_from_frames(frames)
    mU, medU = streams.warmup_stats(d["U"], params.warmup_days)
    dz = laws.Dither.from_rng(np.random.default_rng([seed, 1]), d["U"], params)
    return World(params=params, d=d, mU=mU, medU=medU, dz=dz)


def real_world(series: RealSeries, seed: int) -> World:
    return world_from_frames([series.frame], seed)


def bootstrap_frame(frame: pd.DataFrame, n_days: int, rng: np.random.Generator,
                    block: int = BLOCK_DAYS) -> pd.DataFrame:
    L = len(frame)
    if L < WARMUP_DAYS + block:
        raise ValueError("series too short to resample")
    values = frame.to_numpy(dtype=float)
    weekday = frame.index.day_of_week.to_numpy()
    starts = np.arange(0, L - block + 1)
    out = np.empty((n_days, values.shape[1]))
    out[:WARMUP_DAYS] = values[:WARMUP_DAYS]
    dates = pd.date_range(frame.index[0], periods=n_days, freq="D")
    pos = WARMUP_DAYS
    while pos < n_days:
        ok = starts[weekday[starts] == dates[pos].day_of_week]
        s = int(ok[rng.integers(len(ok))])
        m = min(block, n_days - pos)
        out[pos:pos + m] = values[s:s + m]
        pos += m
    return pd.DataFrame(out, index=dates, columns=frame.columns)


def bootstrap_world(series: dict[str, RealSeries], audit_days: int, seed: int) -> World:
    n = WARMUP_DAYS + audit_days
    frames = [bootstrap_frame(s.frame, n, np.random.default_rng([seed, 2, i]))
              for i, s in enumerate(series.values())]
    return world_from_frames(frames, seed)


def service_output(world: World, kind: str, des, seed: int) -> np.ndarray:
    p = world.params
    return services.service(kind, world.d, des.Up, np.random.default_rng(seed), world.mU,
                            p.warmup_days, rho2=p.rho2_moderate, scale_from=p.scale_from_day)


def stories(world: World, kinds: tuple[str, ...], design: str, budget: float,
            seeds: dict[str, int] | None = None) -> dict[str, list[Story]]:
    des = world.design(design, budget)
    out = {}
    for kind in kinds:
        seed = (seeds or {}).get(kind, 1 if kind.startswith("honest") else 4)
        y = service_output(world, kind, des, seed)
        audit = run_audit(world, y, des, keep_paths=True)
        out[kind] = [person_story(world, audit, y, des, row, kind) for row in range(world.params.n_persons)]
    return out


def pmdata_story_inputs(honest_kind: str, cheat_kind: str, design: str, budget: float,
                        bootstrap_days: int | None = None, seed: int = 20261115):
    from pathlib import Path
    series = usable_series(pmdata.load_all())
    pids = list(series)
    finals = []
    for i, pid in enumerate(pids):
        w = real_world(series[pid], seed + i)
        finals.append(stories(w, (cheat_kind,), design, budget)[cheat_kind][0].log10_e_private[-1])
    row = int(np.argsort(finals, kind="stable")[len(finals) // 2])
    pid = pids[row]; s = series[pid]
    if bootstrap_days is None:
        world = real_world(s, seed + row); person = 0
        length = (f"{s.n_days} recorded days ({s.frame.index[0].date()} to {s.frame.index[-1].date()}), "
                  f"of which {WARMUP_DAYS} are warm-up; {s.filled_days} missing days were filled with the previous value")
        stem = "story_pmdata"
    else:
        world = bootstrap_world(series, bootstrap_days, seed); person = row
        length = (f"RESAMPLED series: {bootstrap_days} audit days built by a block bootstrap of the "
                  f"participant's {s.n_days} recorded days. These are not recorded days")
        stem = "story_pmdata_bootstrap"
    st = stories(world, (honest_kind, cheat_kind), design, budget)
    note = (f"The person's data are real (PMData participant {pid}); the services are simulated. {length}.\n"
            f"{design} dither, budget D = {budget} bpm$^2$, never more than 3 bpm on a day. Real-data rules: "
            "28-day warm-up, one private window of 35 days, both vaults alarm at e = 20.\n"
            "PMData: Thambawita et al., MMSys 2020, doi 10.1145/3339825.3394926, licensed CC BY 4.0; "
            "daily values derived from the Fitbit files.")
    out_dir = Path(__file__).resolve().parents[3] / "demo" / "figures"
    return (st[honest_kind][person], st[cheat_kind][person], f"PMData participant {pid}", note,
            out_dir, stem, "audit day")


def rerandomisation_rates(series: RealSeries, kinds: tuple[str, ...], design: str, budget: float,
                          redraws: int, seed: int) -> dict[str, dict[str, float]]:
    world = world_from_frames([series.frame] * redraws, seed)
    des = world.design(design, budget)
    out = {}
    for kind in kinds:
        first = run_audit(world, service_output(world, kind, des, 1 if kind.startswith("honest") else 4),
                          des).first_alarms()
        out[kind] = {label: round(float(np.isfinite(f).mean()), 4) for label, f in first.items()
                     if label in ("public", "private")}
    return out
