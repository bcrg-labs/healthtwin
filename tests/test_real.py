import json
import math

import numpy as np
import pandas as pd
import pytest

from healthtwin import config
from healthtwin.config import ConfigError
from healthtwin.real import pmdata, replay


def test_participants_are_found_by_listing(fake):
    assert pmdata.participants(fake) == ["p01", "p02", "p03"]
    with pytest.raises(ConfigError):
        pmdata.participants(fake / "p04")


def test_daily_series(fake):
    df = pmdata.load_participant(fake, "p02")
    assert list(df.columns) == ["rhr", "steps", "sleep"] and len(df) == 130
    assert df["rhr"].isna().sum() == 6
    steps = json.loads((fake / "p02" / "fitbit" / "steps.json").read_text())
    day0 = sum(int(r["value"]) for r in steps if r["dateTime"].startswith("2019-11-01"))
    assert df["steps"].iloc[0] == day0
    logs = json.loads((fake / "p02" / "fitbit" / "sleep.json").read_text())
    main0 = [r["minutesAsleep"] for r in logs if r["dateOfSleep"] == "2019-11-01" and r["mainSleep"]]
    assert len(main0) == 2 and df["sleep"].iloc[0] == main0[0]


def test_field_names_come_from_the_file(fake, tmp_path):
    bad = tmp_path / "resting_heart_rate.json"
    bad.write_text(json.dumps([{"when": "2019-11-01", "bpm": 60}]))
    with pytest.raises(ConfigError, match="no date field"):
        pmdata.read_rhr(bad)
    bad.write_text(json.dumps({"not": "a list"}))
    with pytest.raises(ConfigError):
        pmdata.read_rhr(bad)


def test_longest_run_with_gap_rule():
    idx = pd.date_range("2020-01-01", periods=12)
    x = np.arange(12.0); x[[3, 4, 8, 9, 10]] = np.nan
    df = pd.DataFrame({"rhr": x, "steps": 1.0, "sleep": 1.0}, index=idx)
    assert pmdata.longest_complete_run(df, 0) == (0, 3)
    assert pmdata.longest_complete_run(df, 2) == (0, 8)
    assert pmdata.longest_complete_run(df, 3) == (0, 12)
    assert pmdata.longest_complete_run(df.iloc[:0], 2) == (0, 0)


def test_missing_day_rule(fake):
    frames = pmdata.load_all(fake)
    series = replay.usable_series(frames)
    assert set(series) == {"p01", "p02"}
    assert series["p01"].filled_days == 0 and series["p01"].n_days == 130
    s = series["p02"]
    assert s.n_days == 100 and s.filled_days == 2 and s.dropped_days == 30
    assert not s.frame.isna().any().any()
    raw = frames["p02"]
    assert s.frame["rhr"].iloc[40] == s.frame["rhr"].iloc[39] == raw["rhr"].iloc[39]
    assert set(replay.usable_series(frames, min_days=60)) == {"p01", "p02", "p03"}


def test_real_world_follows_the_real_data_rules(fake):
    s = replay.usable_series(pmdata.load_all(fake))["p01"]
    w = replay.real_world(s, seed=5)
    p = w.params
    assert (p.warmup_days, p.audit_days, p.pad_days, p.n_days) == (28, 102, 0, 130)
    assert p.private_windows == (35,) and w.windows == (35,) and p.matched_ar_order == 1
    assert w.dz.phi.shape == (1, 1)
    assert np.array_equal(w.U[0], np.rint(s.frame["rhr"].to_numpy()))
    assert np.array_equal(w.d["steps"][0], s.frame["steps"].to_numpy())
    assert np.array_equal(w.d["weekend"][0], (s.frame.index.day_of_week >= 5).astype(float))
    assert not w.d["W"].any()
    st = replay.stories(w, ("honest_coach", "cheat_same"), "twolayer", 0.5)
    for kind in ("honest_coach", "cheat_same"):
        one = st[kind][0]
        assert len(one.U) == 102 and np.abs(one.shift).max() <= 3
        assert (one.public_threshold, one.private_threshold) == (20.0, 20.0)
        assert one.private_window == 35


def test_bootstrap_resamples_whole_weekday_aligned_blocks(fake):
    s = replay.usable_series(pmdata.load_all(fake))["p01"]
    boot = replay.bootstrap_frame(s.frame, 28 + 140, np.random.default_rng(3))
    real = s.frame.to_numpy()
    assert np.array_equal(boot.to_numpy()[:28], real[:28])
    assert boot.index[0] == s.frame.index[0] and len(boot) == 168
    for start in range(28, 168, replay.BLOCK_DAYS):
        block = boot.to_numpy()[start:start + replay.BLOCK_DAYS]
        hits = [i for i in range(len(real) - replay.BLOCK_DAYS + 1)
                if np.array_equal(real[i:i + replay.BLOCK_DAYS], block)]
        assert hits, "every block is a contiguous stretch of real days"
        assert any(s.frame.index[i].day_of_week == boot.index[start].day_of_week for i in hits)
    again = replay.bootstrap_frame(s.frame, 168, np.random.default_rng(3))
    assert boot.equals(again)
    with pytest.raises(ValueError):
        replay.bootstrap_frame(s.frame.iloc[:30], 100, np.random.default_rng(0))


def test_bootstrap_world_is_rectangular(fake):
    series = replay.usable_series(pmdata.load_all(fake))
    w = replay.bootstrap_world(series, 365, seed=9)
    assert w.params.n_persons == 2 and w.params.audit_days == 365 and w.U.shape == (2, 393)


def test_rerandomisation_keeps_false_alarms_under_alpha_on_fixed_data(fake):
    s = replay.usable_series(pmdata.load_all(fake))["p01"]
    redraws = 400
    rates = replay.rerandomisation_rates(s, ("honest_coach", "honest_own_sensor", "cheat_same"),
                                         "twolayer", 0.5, redraws, seed=11)
    bound = 0.05 + 2 * math.sqrt(0.05 * 0.95 / redraws)
    for kind in ("honest_coach", "honest_own_sensor"):
        assert set(rates[kind]) == {"public", "private"}
        assert max(rates[kind].values()) <= bound
    assert max(rates["cheat_same"].values()) > 2 * bound


def test_pmdata_on_this_machine():
    try:
        folder = pmdata.pmdata_dir()
    except ConfigError:
        pytest.skip("PMData is not on this machine")
    assert len(pmdata.participants(folder)) == 14
    series = replay.usable_series(pmdata.load_all(folder))
    assert list(series) == ["p01", "p02", "p06", "p07", "p08", "p09", "p11", "p14", "p15", "p16"]
    assert {pid: s.filled_days for pid, s in series.items()}["p09"] == 18
    assert config.REAL_DIR_VAR == "HEALTHTWIN_REAL_DIR"
