import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

from healthtwin.dither import vrf_stream
from healthtwin.protocol import drand

ROOT = Path(__file__).resolve().parents[1]
INF = float("inf")


@pytest.fixture(scope="module")
def eq():
    sys.path.insert(0, str(ROOT / "experiments"))
    try:
        spec = importlib.util.spec_from_file_location("vrf_equivalence", ROOT / "experiments" / "vrf_equivalence.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(ROOT / "experiments"))
    return module


def test_the_paired_test_counts_persons_who_alarm_in_one_arm_only(eq):
    x = np.array([10, 20, 30, 40, 900, 50, INF, INF, INF, INF])
    y = np.array([15, INF, INF, 800, 60, 55, 70, INF, INF, 900])
    c = eq.compare(x, y, 100)
    assert (c["only_first"], c["only_second"]) == (3, 2)
    assert (c["rate_first"], c["rate_second"]) == (0.5, 0.4) and c["difference"] == 0.1
    assert c["p_value"] == round(stats.binomtest(3, 5, 0.5).pvalue, 6) == 1.0
    assert c["ci95"][0] < 0.1 < c["ci95"][1]
    same = eq.compare(x, x, 100)
    assert (same["only_first"], same["only_second"], same["p_value"], same["ci95"]) == (0, 0, 1.0, [0.0, 0.0])
    lopsided = eq.compare(np.r_[np.full(30, 5.0), np.full(70, INF)], np.full(100, INF), 100)
    assert lopsided["only_first"] == 30 and lopsided["p_value"] < 1e-6


def test_the_criterion_is_bonferroni_over_all_cells(eq):
    n = 400
    quiet = {"a|public": np.full(n, INF), "a|private": np.full(n, INF)}
    loud = {"a|public": np.full(n, INF), "a|private": np.r_[np.full(40, 5.0), np.full(n - 40, INF)]}
    block = eq.comparison_block({"X": loud, "Y": quiet}, "X", "Y", (365, 730))
    assert block["n_cells"] == 4 and block["bonferroni_threshold"] == round(0.05 / 4, 6)
    assert block["cells_rejected"] == ["a|private|by_365d", "a|private|by_730d"] and block["not_distinguishable"] is False
    assert eq.comparison_block({"X": quiet, "Y": quiet}, "X", "Y", (365,))["not_distinguishable"] is True
    assert eq.COMPARISONS[0] == ("C", "A") and eq.LEVEL == 0.05


def test_real_rounds_start_on_the_last_warmup_day(eq):
    from healthtwin.config import SimParams
    cache = drand.DrandCache.load()
    p = SimParams(n_persons=2, audit_days=200, horizons=(200,))
    beacons, contexts, numbers = eq.real_rounds(p, cache)
    A0 = p.warmup_days
    assert len(beacons) == len(contexts) == p.n_days and len(numbers) == p.n_days - (A0 - 1)
    assert numbers == cache.round_numbers[:len(numbers)]
    assert beacons[A0 - 1] == drand.randomness(cache.signature(numbers[0]))
    assert contexts[A0] == vrf_stream.drand_context(cache.chain.chain_hash, numbers[1])
    assert set(beacons[:A0 - 1]) == {bytes(32)} and set(contexts[:A0 - 1]) == {b""}
    with pytest.raises(SystemExit, match="rounds file holds"):
        eq.real_rounds(SimParams(n_persons=2, audit_days=1825), cache)


def test_a_small_run_has_three_arms_on_the_same_persons(eq):
    res = eq.run(n_persons=6, audit_days=200, verify_rounds=False, verbose=False)
    s = res["setup"]
    assert (s["n_persons"], s["audit_days"], s["horizons"], s["rounds_verified_in_this_run"]) == (6, 200, [200], None)
    assert s["rounds_used"] == 200 + 8 + 1 and s["persons_whose_proofs_were_verified"] == 5
    assert set(res["rates"]) == {"A", "B", "C"} and set(res["comparisons"]) == {"C_against_A", "B_against_A", "C_against_B"}
    assert len(res["rates"]["C"]) == len(eq.KINDS) * len(eq.TIERS)
    assert res["rates"]["A"] != res["rates"]["C"] or res["rates"]["A"] != res["rates"]["B"]
    assert res["label"].startswith("Prototype")
    json.dumps(res, allow_nan=False)


def test_the_committed_result_follows_from_its_cells(eq):
    doc = json.loads((ROOT / "results" / "vrf" / "equivalence.json").read_text())
    s, head = doc["setup"], doc["comparisons"]["C_against_A"]
    assert (s["n_persons"], s["audit_days"], s["rounds_used"], s["rounds_verified_in_this_run"]) == (728, 730, 739, 739)
    assert head["n_cells"] == len(eq.KINDS) * len(eq.TIERS) * 2 == 30
    rejected = sorted(k for k, c in head["cells"].items() if c["p_value"] < 0.05 / 30)
    assert head["cells_rejected"] == rejected == doc["result"]["cells_rejected"]
    assert doc["result"]["not_distinguishable"] == (not rejected)
    for key, c in head["cells"].items():
        assert c["rate_first"] == doc["rates"]["C"][key] and c["rate_second"] == doc["rates"]["A"][key]
        assert c["difference"] == pytest.approx((c["only_first"] - c["only_second"]) / 728, abs=1e-4)
    bound = 0.05 + 2 * (0.05 * 0.95 / 728) ** 0.5
    for arm in "ABC":
        for key, rate in doc["rates"][arm].items():
            if key.startswith("honest"):
                assert rate <= bound, (arm, key)
    timing = json.loads((ROOT / "results" / "vrf" / "timing.json").read_text())
    assert "not reproducible" in timing["note"] and timing["prove_ms_per_person_day"] > 0
