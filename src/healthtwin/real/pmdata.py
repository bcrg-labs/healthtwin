from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from healthtwin.config import REAL_DIR_VAR, ConfigError, data_dir

FILES = {"rhr": "resting_heart_rate.json", "steps": "steps.json", "sleep": "sleep.json"}


def pmdata_dir(env: dict[str, str] | None = None) -> Path:
    folder = data_dir(REAL_DIR_VAR, env) / "pmdata"
    if not folder.is_dir():
        raise ConfigError("PMData not found; run scripts/get_real_data.sh")
    return folder


def participants(folder: Path) -> list[str]:
    out = []
    for sub in sorted(p for p in folder.iterdir() if p.is_dir()):
        if all(any(sub.rglob(name)) for name in FILES.values()):
            out.append(sub.name)
    if not out:
        raise ConfigError(f"no participant folders with {sorted(FILES.values())} under {folder}")
    return out


def _find(folder: Path, pid: str, name: str) -> Path:
    hits = sorted((folder / pid).rglob(name))
    if len(hits) != 1:
        raise ConfigError(f"{pid}: expected one {name}, found {len(hits)}")
    return hits[0]


def _load(path: Path) -> list[dict[str, Any]]:
    with open(path) as f:
        rows = json.load(f)
    if not isinstance(rows, list) or not rows or not isinstance(rows[0], dict):
        raise ConfigError(f"{path.name}: expected a non-empty list of records")
    return rows


def _key(rows: list[dict[str, Any]], candidates: tuple[str, ...], what: str, name: str) -> str:
    keys = set(rows[0])
    for c in candidates:
        if c in keys:
            return c
    raise ConfigError(f"{name}: no {what} field among {sorted(keys)}")


def read_rhr(path: Path) -> pd.Series:
    rows = _load(path)
    kd = _key(rows, ("dateTime", "date"), "date", path.name)
    kv = _key(rows, ("value",), "value", path.name)
    vals = []
    for r in rows:
        v = r[kv]
        if isinstance(v, dict):
            inner = _key([v], ("value", "restingHeartRate"), "value", path.name)
            v = v[inner]
        vals.append(float(v))
    s = pd.Series(vals, index=pd.to_datetime([r[kd] for r in rows]).normalize(), dtype=float)
    s = s[~s.index.duplicated(keep="last")].sort_index()
    return s.where(s > 0)


def read_steps(path: Path) -> pd.Series:
    rows = _load(path)
    kd = _key(rows, ("dateTime", "date"), "time", path.name)
    kv = _key(rows, ("value", "steps"), "value", path.name)
    t = pd.to_datetime([r[kd] for r in rows])
    v = pd.to_numeric(pd.Series([r[kv] for r in rows]), errors="coerce").to_numpy()
    return pd.Series(v, index=t).groupby(t.normalize()).sum(min_count=1).astype(float)


def read_sleep(path: Path) -> pd.Series:
    rows = _load(path)
    kd = _key(rows, ("dateOfSleep", "date"), "date", path.name)
    kv = _key(rows, ("minutesAsleep",), "minutes asleep", path.name)
    main = next((k for k in ("mainSleep", "isMainSleep") if k in rows[0]), None)
    log_id = next((k for k in ("logId",) if k in rows[0]), None)
    df = pd.DataFrame({"day": pd.to_datetime([r[kd] for r in rows]).normalize(),
                       "min": [float(r[kv]) for r in rows],
                       "main": [bool(r[main]) if main else True for r in rows],
                       "log": [r[log_id] if log_id else i for i, r in enumerate(rows)]})
    df = df.drop_duplicates("log")
    has_main = df.groupby("day")["main"].transform("any")
    df = df[df["main"] | ~has_main]
    return df.groupby("day")["min"].max()


def load_participant(folder: Path, pid: str) -> pd.DataFrame:
    series = {"rhr": read_rhr(_find(folder, pid, FILES["rhr"])),
              "steps": read_steps(_find(folder, pid, FILES["steps"])),
              "sleep": read_sleep(_find(folder, pid, FILES["sleep"]))}
    lo = min(s.index.min() for s in series.values()); hi = max(s.index.max() for s in series.values())
    days = pd.date_range(lo, hi, freq="D")
    return pd.DataFrame({k: s.reindex(days) for k, s in series.items()}, index=days)


def load_all(folder: Path | None = None) -> dict[str, pd.DataFrame]:
    folder = pmdata_dir() if folder is None else folder
    return {pid: load_participant(folder, pid) for pid in participants(folder)}


def longest_complete_run(df: pd.DataFrame, max_gap: int = 0) -> tuple[int, int]:
    ok = df.notna().all(axis=1).to_numpy()
    best = (0, 0); start = None; gap = 0; last_ok = -1
    for i, good in enumerate(ok):
        if good:
            if start is None:
                start = i
            gap = 0; last_ok = i
        elif start is not None:
            gap += 1
            if gap > max_gap:
                if last_ok + 1 - start > best[1] - best[0]:
                    best = (start, last_ok + 1)
                start = None
    if start is not None and last_ok + 1 - start > best[1] - best[0]:
        best = (start, last_ok + 1)
    return best


def summary(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for pid, df in frames.items():
        a0, b0 = longest_complete_run(df, 0); a2, b2 = longest_complete_run(df, 2)
        rows.append(dict(
            id=pid, first=df.index[0].date(), last=df.index[-1].date(), days=len(df),
            rhr_missing=int(df["rhr"].isna().sum()), steps_missing=int(df["steps"].isna().sum()),
            sleep_missing=int(df["sleep"].isna().sum()), complete_days=int(df.notna().all(axis=1).sum()),
            run_no_gap=b0 - a0, run_gap_le_2=b2 - a2,
            rhr_min=round(float(df["rhr"].min()), 1), rhr_median=round(float(df["rhr"].median()), 1),
            rhr_max=round(float(df["rhr"].max()), 1),
            rhr_sd=round(float(df["rhr"].std()), 2),
            steps_median=int(np.nanmedian(df["steps"])), steps_max=int(np.nanmax(df["steps"])),
            steps_zero_days=int((df["steps"] == 0).sum()),
            sleep_median=int(np.nanmedian(df["sleep"])), sleep_min=int(np.nanmin(df["sleep"])),
            sleep_max=int(np.nanmax(df["sleep"]))))
    return pd.DataFrame(rows).set_index("id")
