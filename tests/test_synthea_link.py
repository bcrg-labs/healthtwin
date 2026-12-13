import datetime as dt
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from healthtwin import config
from healthtwin.config import ConfigError, SimParams
from healthtwin.gen import synthea_link as sl

ROOT = Path(__file__).resolve().parents[1]
P5 = SimParams(n_persons=200, audit_days=1825, horizons=(1825,))
P2 = SimParams(n_persons=200, audit_days=730, horizons=(730,))


@pytest.fixture(scope="module")
def tables():
    return sl.load_tables()


@pytest.fixture(scope="module")
def cfg():
    return sl.load_map()


@pytest.fixture(scope="module")
def run5(tables, cfg):
    d, chosen, cal = sl.synthea_population(np.random.default_rng(P5.seed), P5, tables, cfg)
    return d, chosen, cal


def test_tables_have_the_expected_shape(tables):
    assert tables.n_persons == 728
    assert tables.persons["person"].tolist() == list(range(728))
    assert set(tables.persons["gender"]) == {"F", "M"}
    kinds = set(tables.events["kind"])
    assert kinds == {"asthma", "beta_blocker", "bmi", "copd", "depression", "hypertension",
                     "infection_visit"}
    assert not any("heart" in k for k in kinds)
    assert tables.events["start"].max() <= pd.Timestamp("2025-12-31")


def test_missing_tables_give_a_clear_error(tmp_path):
    with pytest.raises(ConfigError, match="build_synthea_params"):
        sl.load_tables(tmp_path)


def test_every_effect_is_marked_as_an_assumption(cfg):
    def walk(node, path=""):
        for key, val in node.items():
            if isinstance(val, dict):
                yield from walk(val, f"{path}.{key}" if path else key)
        if any(isinstance(v, (int, float)) and not isinstance(v, bool) for v in node.values()) \
                and path and not path.startswith(("cohort", "calendar")):
            yield path, node
    effects = [(p, n) for p, n in walk(cfg)]
    assert len(effects) >= 9
    for path, node in effects:
        assert node.get("status") == "assumption", path
        assert len(node.get("basis", "")) > 20, path
    assert "ICC 0.0045" in cfg["not_used"]["heart_rate"]["reason"]


@pytest.mark.parametrize("params,start", [(P5, dt.date(2021, 1, 2)), (P2, dt.date(2024, 1, 2))])
def test_calendar_ends_on_the_fixed_day(cfg, params, start):
    cal = sl.SimCalendar.from_params(params, cfg["calendar"]["audit_end"])
    assert cal.audit_end == dt.date(2025, 12, 31) and cal.audit_start == start
    assert len(cal.dates) == params.n_days
    assert cal.dates[params.warmup_days + params.audit_days - 1] == pd.Timestamp("2025-12-31")
    assert cal.index_of("2025-12-31") == params.warmup_days + params.audit_days - 1
    assert cal.index_of(cal.day0) == 0


def test_season_and_weekend_follow_the_real_date(run5):
    d, _, cal = run5
    dates = cal.dates
    assert np.array_equal(d["weekend"][0], (dates.day_of_week >= 5).astype(float))
    assert np.all(d["weekend"] == d["weekend"][:1])
    new_year = cal.index_of("2023-01-01")
    assert d["season"][0, new_year] == pytest.approx(1.0)
    assert np.allclose(d["season"] ** 2 + d["sseason"] ** 2, 1.0)


def test_same_seed_same_numbers_and_shapes(tables, cfg, run5):
    d, chosen, _ = run5
    again, chosen2, _ = sl.synthea_population(np.random.default_rng(P5.seed), P5, tables, cfg)
    assert np.array_equal(chosen, chosen2) and all(np.array_equal(d[k], again[k]) for k in d)
    assert set(d) == {"season", "sseason", "weekend", "W", "ill", "bb", "steps", "sleep", "rhr", "U"}
    assert all(v.shape == (P5.n_persons, P5.n_days) for v in d.values())
    assert np.array_equal(d["U"], np.rint(d["rhr"])) and d["steps"].min() >= 300


def test_person_selection(tables):
    a = sl.select_persons(tables, 60, 20261115)
    assert len(a) == 60 == len(set(a)) and np.all(np.diff(a) > 0)
    assert np.array_equal(a, sl.select_persons(tables, 60, 20261115))
    assert not np.array_equal(a, sl.select_persons(tables, 60, 1))
    assert np.array_equal(sl.select_persons(tables, 728, 3), np.arange(728))
    with pytest.raises(ConfigError):
        sl.select_persons(tables, 729, 3)


def test_beta_blocker_starts_on_the_recorded_day(tables, run5):
    d, chosen, cal = run5
    ev = tables.events[tables.events["kind"] == "beta_blocker"].set_index("person")["start"]
    on = [p for p in chosen if p in ev.index]
    assert 0.1 < len(on) / len(chosen) < 0.4
    inside = 0
    for p in chosen:
        row = d["bb"][list(chosen).index(p)]
        if p not in ev.index:
            assert not row.any()
            continue
        t = cal.index_of(ev[p])
        if t <= 0:
            assert row.all()
        else:
            inside += 1
            assert not row[:t].any() and row[t:].all()
    assert inside >= 5


def test_beta_blocker_and_conditions_shift_the_heart_rate_level(tables, cfg):
    d, chosen, cal = sl.synthea_population(np.random.default_rng(1), P2, tables, cfg)
    keep = ~tables.events["kind"].isin(["beta_blocker", "hypertension"])
    bare = sl.SyntheaTables(tables.persons, tables.events[keep])
    d0, _, _ = sl.synthea_population(np.random.default_rng(1), P2, bare, cfg)
    hyper = sl._active(tables.events, "hypertension", chosen, cal)
    want = (cfg["beta_blocker"]["rhr_shift_bpm"] * d["bb"]
            + cfg["conditions"]["hypertension"]["rhr_shift_bpm"] * hyper)
    assert cfg["beta_blocker"]["rhr_shift_bpm"] == -8.0
    assert np.allclose(d["rhr"] - d0["rhr"], want)
    assert np.array_equal(d["steps"], d0["steps"]) and np.array_equal(d["sleep"], d0["sleep"])
    assert (want != 0).any(1).mean() > 0.2


def test_obesity_is_the_last_bmi_before_the_warmup_and_lowers_steps(tables, cfg, run5):
    d, chosen, cal = run5
    tab = sl.person_table(tables, chosen, cal, cfg)
    bmi = tables.events[tables.events["kind"] == "bmi"]
    p = int(chosen[10])
    mine = bmi[(bmi["person"] == p) & (bmi["start"] < pd.Timestamp(cal.day0))].sort_values("start")
    assert tab.loc[p, "bmi"] == mine["value"].iloc[-1]
    assert tab.loc[p, "obese"] == float(mine["value"].iloc[-1] >= 30.0)
    assert 0.15 < tab["obese"].mean() < 0.4
    obese = tab["obese"].to_numpy() == 1
    assert d["steps"][obese].mean() < d["steps"][~obese].mean() - 500


def test_illness_covers_recorded_visits_and_keeps_the_reference_rate(tables, run5):
    d, chosen, cal = run5
    row_of = {int(p): i for i, p in enumerate(chosen)}
    visits = tables.events[(tables.events["kind"] == "infection_visit")
                           & tables.events["person"].isin(row_of)]
    hits = 0
    for r in visits.itertuples():
        t = cal.index_of(r.start)
        if 0 <= t < cal.n_days:
            hits += 1
            assert d["ill"][row_of[int(r.person)], t] == 1.0
    assert hits > 100
    per_year = (np.diff(d["ill"], axis=1) == 1).sum() / (len(chosen) * cal.n_days / 365)
    assert 2.0 < per_year < 2.7


def test_population_stays_close_to_the_reference_in_scale(run5):
    from healthtwin.gen import streams
    d, _, _ = run5
    s = streams.population_summary(d, P5.warmup_days)
    assert 2.5 < s["within_sd_median"] < 3.1 and 0.65 < s["lag1_autocorr_median"] < 0.78
    assert 0.03 < s["frac_days_ill"] < 0.055 and 58 < s["rhr_mean"] < 67


def test_build_script_reproduces_the_committed_tables(tmp_path):
    try:
        config.data_dir(config.SYNTHEA_DIR_VAR)
    except ConfigError:
        pytest.skip("no Synthea batch on this machine")
    subprocess.run([sys.executable, str(ROOT / "scripts" / "build_synthea_params.py"),
                    "--out", str(tmp_path)], check=True, capture_output=True, cwd=ROOT,
                   env=dict(os.environ))
    for name in (sl.PARAMS_FILE, sl.EVENTS_FILE):
        assert (tmp_path / name).read_bytes() == (ROOT / "data" / name).read_bytes(), name
