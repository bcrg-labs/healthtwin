import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from healthtwin.real import pmdata, replay

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def e4():
    sys.path.insert(0, str(ROOT / "experiments"))
    try:
        spec = importlib.util.spec_from_file_location("e4_real", ROOT / "experiments" / "e4_real.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(ROOT / "experiments"))
    return module


@pytest.fixture(scope="module")
def usable(fake):
    return replay.usable_series(pmdata.load_all(fake))


@pytest.fixture(scope="module")
def result(e4, usable):
    return e4.run(usable, redraws=30, replicates=3, audit_days=240, synthetic_persons=8, ar_draws=200)


def test_setup_follows_the_real_data_rules(result, usable, e4):
    s = result["setup"]
    assert (s["warmup_days"], s["private_window"], s["matched_ar_order"]) == (28, 35, 1)
    assert (s["design"], s["budget_bpm2"], s["seed"]) == ("twolayer", 0.5, 20261115)
    assert result["data"]["participants"] == list(usable) and "CC BY 4.0" in result["data"]["citation"]
    assert e4.DESIGNS_AR3 == ("twolayer", "matched")


def test_recorded_length_is_the_rerandomisation_table(result, usable):
    rec = result["recorded_length"]
    assert rec["redraws"] == 30 and list(rec["participants"]) == list(usable)
    for i, (pid, s) in enumerate(usable.items()):
        p = rec["participants"][pid]
        assert p["recorded_days"] == s.n_days and p["audit_days"] == s.n_days - 28
        want = replay.rerandomisation_rates(s, ("honest_coach", "cheat_same"), "twolayer", 0.5, 30, 20261115 + 100 + i)
        assert {k: p["rates"][k] for k in want} == want
    mean = rec["mean_over_participants"]["cheat_same"]["public"]
    assert mean == round(float(np.mean([p["rates"]["cheat_same"]["public"] for p in rec["participants"].values()])), 4)


def test_resampled_power_has_every_cell(result, usable, e4):
    rs = result["resampled"]
    assert rs["horizons"] == [240] and rs["replicates_per_participant"] == 3 and rs["block_days"] == 14
    cells = {f"{k}|{t}" for k in e4.KINDS for t in ("public", "private")}
    assert set(rs["designs"]) == {"twolayer", "white", "matched"}
    assert all(set(v) == cells for v in rs["designs"].values())
    assert set(rs["ar3_sensitivity"]) == {"twolayer", "matched"}
    assert all(v["n"] == 3 * len(usable) for v in rs["designs"]["twolayer"].values())
    by = rs["by_participant"]
    assert list(by) == list(usable) and all(set(v) == cells for v in by.values())
    overall = rs["designs"]["twolayer"]["cheat_same|private"]["by_240d"]
    assert np.isclose(np.mean([v["cheat_same|private"] for v in by.values()]), overall, atol=1e-3)


def test_resampled_world_rows_are_ordered_by_participant(e4, usable):
    world = e4.resampled_world(usable, 100, 2, 7)
    again = e4.resampled_world(usable, 100, 2, 7)
    assert world.params.n_persons == 2 * len(usable) and world.params.matched_ar_order == 1
    assert np.array_equal(world.U, again.U)
    for i, s in enumerate(usable.values()):
        warm = np.rint(s.frame["rhr"].to_numpy()[:28])
        assert np.array_equal(world.U[2 * i, :28], warm) and np.array_equal(world.U[2 * i + 1, :28], warm)
    assert not np.array_equal(world.U[0, 28:], world.U[1, 28:])
    assert e4.resampled_world(usable, 100, 2, 7, matched_ar_order=3).params.matched_ar_order == 3


def test_synthetic_comparison_uses_the_same_rules(result):
    syn = result["synthetic_same_rules"]
    assert syn["population"] == "synthea" and syn["n_persons"] == 8 and syn["audit_days"] == 240
    assert set(syn["cells"]) == set(result["resampled"]["designs"]["twolayer"])


def test_real_against_synthetic_is_computed_from_the_cells(result, e4):
    comp, rs, syn = result["real_against_synthetic"], result["resampled"], result["synthetic_same_rules"]
    last = f"by_{rs['horizons'][-1]}d"
    assert set(comp["cells"]) == {f"{k}|{t}" for k in e4.KINDS if k.startswith("cheat") for t in e4.TIERS}
    for key, c in comp["cells"].items():
        real, synth = rs["designs"]["twolayer"][key][last], syn["cells"][key][last]
        assert (c["real_share"], c["synthetic_share"]) == (real, synth)
        assert c["detectable"] == (max(real, synth) > e4.DETECTABLE_SHARE) and c["real_not_lower"] == (real >= synth)
    compared = [c for c in comp["cells"].values() if c["detectable"]]
    assert comp["cells_compared"] == len(compared)
    assert comp["real_not_lower_in_every_compared_cell"] == all(c["real_not_lower"] for c in compared)


def test_reading_states_the_result_its_limits_and_what_is_untested(e4):
    cell = lambda real, synth: {"detectable": max(real, synth) > 0.1, "real_not_lower": real >= synth}
    higher = {"detectable_share": 0.1, "cells_compared": 2, "real_not_lower_in_every_compared_cell": True,
              "cells": {"cheat_same|public": cell(1.0, 0.9), "cheat_lag1|private": cell(0.9, 0.7)}}
    lines = e4.reading(10, 40, higher, 2.07, 3.04)
    assert "10% threshold" in lines[1] and "chosen after" in lines[1] and "not fixed in advance" in lines[1]
    assert e4.DETECTABLE_SHARE_CHOSEN_AFTER_THE_RESULTS is True
    assert lines[0].startswith("Result: on real spectra the power is not lower than on the synthetic population")
    assert "10 participants" in lines[2] and "14 days" in lines[2] and "not independent" in lines[2]
    assert lines[-1].startswith("Untested interpretation, not a finding") and "2.07" in lines[-1] and "3.04" in lines[-1]
    lower = dict(higher, real_not_lower_in_every_compared_cell=False,
                 cells={"cheat_same|public": cell(0.5, 0.9), "cheat_lag1|private": cell(0.9, 0.7)})
    assert "is lower" in e4.reading(10, 40, lower, 2.0, 3.0)[0] and "cheat_same|public" in e4.reading(10, 40, lower, 2.0, 3.0)[0]
    none = dict(higher, cells_compared=0, cells={})
    assert "cannot be compared" in e4.reading(10, 40, none, 2.0, 3.0)[0]


def test_ar_noise_table(result, usable, e4):
    ar = result["ar_noise"]
    assert (ar["warmup_days"], ar["block_days"], ar["bootstrap_draws"]) == (28, 7, 200)
    from healthtwin.dither.spectrum import fit_ar
    for pid, s in usable.items():
        a = ar["participants"][pid]
        U = np.rint(s.frame["rhr"].to_numpy(dtype=float))
        assert a["ar1"]["warmup"] == round(float(fit_ar(U[None, :], 0, 28, 1)[0, 0]), 3)
        assert a["ar1"]["n_windows"] == len(U) - 27
        for key in ("bootstrap_95", "windows_95"):
            lo, mid, hi = a["ar1"][key]
            assert -1 <= lo <= mid <= hi <= 1
        assert len(a["ar3"]["warmup"]) == 3 and len(a["ar3"]["windows_95"]) == 3
        assert 0 <= a["ar3"]["share_of_windows_shrunk"] <= 1
    assert set(ar["median_width_of_95_interval"]) == {"bootstrap", "windows"}


def test_output_is_a_small_derived_table_without_series(result, usable):
    text = json.dumps(result)
    assert len(text) < 60_000
    longest = max((len(v) for v in _lists(result)), default=0)
    assert longest <= 6
    assert json.loads(json.dumps(result)) == result


def _lists(node):
    if isinstance(node, dict):
        for v in node.values():
            yield from _lists(v)
    elif isinstance(node, list):
        yield node
        for v in node:
            yield from _lists(v)


def test_run_is_seeded(e4, usable, result):
    assert e4.run(usable, redraws=30, replicates=3, audit_days=240, synthetic_persons=8, ar_draws=200) == result


def test_no_usable_participant_is_an_error(e4):
    with pytest.raises(SystemExit, match="no usable participant"):
        e4.run({})
