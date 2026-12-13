from __future__ import annotations

import datetime as dt
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from healthtwin.config import ConfigError, SimParams
from healthtwin.gen.streams import ar1
from healthtwin.rolling import lag

_REPO = Path(__file__).resolve().parents[3]
DEFAULT_DATA_DIR = _REPO / "data"
DEFAULT_MAP = _REPO / "configs" / "synthea_map.toml"

PARAMS_FILE = "synthea_params.csv"
EVENTS_FILE = "synthea_events.csv"


@dataclass(frozen=True)
class SyntheaTables:
    persons: pd.DataFrame
    events: pd.DataFrame

    @property
    def n_persons(self) -> int:
        return len(self.persons)


def load_tables(data_dir: str | Path | None = None) -> SyntheaTables:
    folder = Path(data_dir) if data_dir is not None else DEFAULT_DATA_DIR
    for name in (PARAMS_FILE, EVENTS_FILE):
        if not (folder / name).is_file():
            raise ConfigError(f"{name} not found in {folder}; run scripts/build_synthea_params.py")
    persons = pd.read_csv(folder / PARAMS_FILE, comment="#", parse_dates=["birthdate"])
    events = pd.read_csv(folder / EVENTS_FILE, comment="#", parse_dates=["start", "stop"])
    for df, cols in ((persons, ["person", "synthea_id", "birthdate", "gender"]),
                     (events, ["person", "kind", "start", "stop", "value"])):
        missing = [c for c in cols if c not in df.columns]
        if missing:
            raise ConfigError(f"derived table lacks column(s) {missing}")
    if persons["person"].tolist() != list(range(len(persons))):
        raise ConfigError("synthea_params.csv: the person column must be 0, 1, 2, ...")
    return SyntheaTables(persons=persons, events=events)


def load_map(path: str | Path | None = None) -> dict[str, Any]:
    with open(path if path is not None else DEFAULT_MAP, "rb") as f:
        return tomllib.load(f)


@dataclass(frozen=True)
class SimCalendar:
    day0: dt.date
    n_days: int
    warmup_days: int
    audit_days: int

    @classmethod
    def from_params(cls, params: SimParams, audit_end: dt.date) -> "SimCalendar":
        day0 = audit_end - dt.timedelta(days=params.warmup_days + params.audit_days - 1)
        return cls(day0=day0, n_days=params.n_days, warmup_days=params.warmup_days,
                   audit_days=params.audit_days)

    @property
    def dates(self) -> pd.DatetimeIndex:
        return pd.date_range(self.day0, periods=self.n_days, freq="D")

    @property
    def audit_start(self) -> dt.date:
        return self.day0 + dt.timedelta(days=self.warmup_days)

    @property
    def audit_end(self) -> dt.date:
        return self.day0 + dt.timedelta(days=self.warmup_days + self.audit_days - 1)

    def index_of(self, day: Any) -> int:
        return (pd.Timestamp(day).normalize() - pd.Timestamp(self.day0)).days


def select_persons(tables: SyntheaTables, n: int, seed: int) -> np.ndarray:
    if n > tables.n_persons:
        raise ConfigError(f"{n} persons requested, the Synthea cohort has {tables.n_persons}")
    return np.sort(np.random.default_rng([seed, 728]).permutation(tables.n_persons)[:n])


def _active(events: pd.DataFrame, kind: str, chosen: np.ndarray, cal: SimCalendar) -> np.ndarray:
    row_of = {int(p): i for i, p in enumerate(chosen)}
    out = np.zeros((len(chosen), cal.n_days))
    ev = events[(events["kind"] == kind) & events["person"].isin(row_of)]
    for r in ev.itertuples():
        a = max(cal.index_of(r.start), 0)
        b = cal.n_days if pd.isna(r.stop) else min(cal.index_of(r.stop) + 1, cal.n_days)
        if a < b:
            out[row_of[int(r.person)], a:b] = 1.0
    return out


def person_table(tables: SyntheaTables, chosen: np.ndarray, cal: SimCalendar,
                 cfg: dict[str, Any]) -> pd.DataFrame:
    p = tables.persons.set_index("person").loc[chosen].copy()
    start = pd.Timestamp(cal.audit_start)
    p["age"] = (start - p["birthdate"]).dt.days / 365.25
    p["female"] = (p["gender"] == "F").astype(float)
    warm0 = pd.Timestamp(cal.day0)
    bmi = tables.events[(tables.events["kind"] == "bmi") & (tables.events["start"] < warm0)]
    last = bmi.sort_values("start").groupby("person")["value"].last()
    p["bmi"] = last.reindex(chosen).to_numpy()
    p["obese"] = (p["bmi"] >= cfg["obesity"]["bmi_threshold"]).astype(float)
    return p


def generate_synthea(rng: np.random.Generator, tables: SyntheaTables, chosen: np.ndarray,
                     cal: SimCalendar, cfg: dict[str, Any]) -> dict[str, np.ndarray]:
    R, m, A0 = len(chosen), cal.n_days, cal.warmup_days
    ev = tables.events
    person = person_table(tables, chosen, cal, cfg)
    dates = cal.dates
    doy = (dates.day_of_year.to_numpy() - 1)[None, :]
    season = np.repeat(np.cos(2 * np.pi * doy / 365.0), R, axis=0)
    sseason = np.repeat(np.sin(2 * np.pi * doy / 365.0), R, axis=0)
    weekend = np.repeat((dates.day_of_week.to_numpy() >= 5).astype(float)[None, :], R, axis=0)

    cond = cfg["conditions"]
    hyper = _active(ev, "hypertension", chosen, cal)
    copd = _active(ev, "copd", chosen, cal)
    asthma = _active(ev, "asthma", chosen, cal)
    depr = _active(ev, "depression", chosen, cal)
    lung_shift = np.maximum(cond["copd"]["rhr_shift_bpm"] * copd, cond["asthma"]["rhr_shift_bpm"] * asthma)
    bb = _active(ev, "beta_blocker", chosen, cal)

    fit = ar1(rng, R, m, 0.985)
    W = ar1(rng, R, m, 0.7)

    ill_cfg = cfg["illness"]
    row_of = {int(p): i for i, p in enumerate(chosen)}
    visits = ev[(ev["kind"] == "infection_visit") & ev["person"].isin(row_of)]
    starts = np.zeros((R, m), dtype=bool)
    for r in visits.itertuples():
        t = cal.index_of(r.start)
        if 0 <= t < m:
            starts[row_of[int(r.person)], t] = True
    years = m / 365.0
    visit_rate = starts.sum() / (R * years)
    mult = np.maximum(
        1.0 + (cond["copd"]["illness_rate_multiplier"] - 1.0) * copd.max(1, keepdims=True),
        1.0 + (cond["asthma"]["illness_rate_multiplier"] - 1.0) * asthma.max(1, keepdims=True))
    p_bg = np.clip(ill_cfg["total_rate_per_year"] * mult - visit_rate, 0.0, None) / 365.0
    starts |= rng.random((R, m)) < p_bg
    st_idx = np.argwhere(starts)
    ln = rng.integers(ill_cfg["min_days"], ill_cfg["max_days"] + 1, size=len(st_idx))
    ill = np.zeros((R, m))
    for (r, s), L in zip(st_idx, ln):
        ill[r, s:s + L] = 1.0

    age = person["age"].to_numpy()[:, None]
    steps_shift = (cfg["steps"]["age"]["slope_steps_per_decade"]
                   * np.clip(age - cfg["steps"]["age"]["from_age_years"], 0.0, None) / 10.0
                   + cfg["obesity"]["steps_shift"] * person["obese"].to_numpy()[:, None])
    steps = np.clip(8000 + steps_shift + 1500 * fit - 1000 * weekend - 400 * season - 3000 * ill
                    - 300 * W + 1800 * ar1(rng, R, m, 0.3), 300, None)
    sleep_sd = 1.0 + (cond["depression"]["sleep_sd_multiplier"] - 1.0) * depr
    sleep = 420 + 25 * weekend + 30 * ill + 35 * sleep_sd * ar1(rng, R, m, 0.2)

    b = cfg["base_rhr"]
    base = np.clip(b["mean_bpm"] + b["sd_bpm"] * rng.normal(size=(R, 1)), b["lo_bpm"], b["hi_bpm"])
    base = (base + b["female"]["shift_bpm"] * person["female"].to_numpy()[:, None]
            + b["age"]["slope_bpm_per_decade"] * (age - b["age"]["reference_age_years"]) / 10.0)
    amp = np.clip(2.4 + 0.4 * rng.normal(size=(R, 1)), 1.6, 3.4)
    rhr = (base - 1.2 * fit + 1.0 * season + 0.8 * weekend + 0.8 * W + 6.0 * ill
           + 0.4 * (lag(steps) - 8000) / 2000 - 0.4 * (sleep - 420) / 35
           + amp * ar1(rng, R, m, 0.75)
           + cond["hypertension"]["rhr_shift_bpm"] * hyper + lung_shift
           + cfg["beta_blocker"]["rhr_shift_bpm"] * bb)
    U = np.rint(rhr)
    return dict(season=season, sseason=sseason, weekend=weekend, W=W, ill=ill, bb=bb,
                steps=steps, sleep=sleep, rhr=rhr, U=U)


def synthea_population(rng: np.random.Generator, params: SimParams,
                       tables: SyntheaTables | None = None, cfg: dict[str, Any] | None = None
                       ) -> tuple[dict[str, np.ndarray], np.ndarray, SimCalendar]:
    tables = load_tables() if tables is None else tables
    cfg = load_map() if cfg is None else cfg
    cal = SimCalendar.from_params(params, cfg["calendar"]["audit_end"])
    chosen = select_persons(tables, params.n_persons, params.seed)
    return generate_synthea(rng, tables, chosen, cal, cfg), chosen, cal
