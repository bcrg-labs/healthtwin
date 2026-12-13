import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
COMMITTED = ROOT / "results" / "proto" / "redraws.json"


@pytest.fixture(scope="module")
def redraws():
    sys.path.insert(0, str(ROOT / "experiments"))
    try:
        spec = importlib.util.spec_from_file_location("proto_redraws", ROOT / "experiments" / "proto_redraws.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(ROOT / "experiments"))
    return module


def test_seeds_and_sizes_are_the_ones_of_the_committed_result(redraws):
    s = json.loads(COMMITTED.read_text())["setup"]
    assert (s["seed"], s["audit_days"], s["population_persons"]) == (redraws.SEED, redraws.AUDIT_DAYS, redraws.POPULATION_PERSONS) == (20261115, 730, 300)
    assert (s["hmac_redraws"], s["hmac_redraw_seed"], s["vrf_redraws"], s["vrf_redraw_seed"]) == (400, 99, 200, 123)
    assert (redraws.HMAC_REDRAWS, redraws.HMAC_REDRAW_SEED, redraws.VRF_REDRAWS, redraws.VRF_REDRAW_SEED) == (400, 99, 200, 123)
    assert "not to be changed afterwards" in s["note"]


def test_a_small_run_has_every_part_and_the_first_vrf_key_is_the_seeded_run(redraws):
    res = redraws.run(audit_days=130, population_persons=8, hmac_redraws=6, vrf_redraws=3, verbose=False)
    json.dumps(res, allow_nan=False)
    assert set(res["constants"]) == {"short", "experiment"}
    short, exp = res["constants"]["short"], res["constants"]["experiment"]
    assert (short["warmup_days"], short["private_windows_days"]) == (28, [35])
    assert (exp["warmup_days"], exp["private_windows_days"]) == (180, [35, 120])
    assert "key_drawn_again_vrf" not in short and exp["key_drawn_again_vrf"]["first_key_is_the_seeded_run"] is True
    for block in (short, exp):
        run = block["seeded_run"]
        path = run["along_the_audit"]
        assert path["audit_day"] == [30, 60, 90, 120, 130] and path["public_e"][-1] == run["public_e"]
        for K in block["private_windows_days"]:
            assert path[f"private_e_k{K}"][-1] == run[f"private_e_k{K}"] > 0
            assert run[f"private_k{K}_lowest"]["e"] <= run[f"private_e_k{K}"]
        assert set(block["population"]["tiers"]) == {"public"} | {f"private_k{K}" for K in block["private_windows_days"]}
        tiers = block["key_drawn_again_keyed_hash"]["tiers"]
        assert all(0 <= t["share_at_or_below_the_seeded_run"] <= 1 for t in tiers.values())
        noise = run["dither_against_service_noise"]
        assert abs(noise["correlation"]) < 0.5 and noise["use_coefficient_b"] > 0
    for t in exp["key_drawn_again_vrf"]["tiers"].values():
        assert t["share_at_or_below_the_seeded_run"] >= round(1 / 3, 4)


def test_the_numbers_of_the_prototype_note_are_those_of_the_committed_result():
    doc = json.loads(COMMITTED.read_text())["constants"]
    text = " ".join((ROOT / "docs" / "prototype.md").read_text(encoding="utf-8").split())
    short, exp = doc["short"], doc["experiment"]
    pct = lambda x, digits=0: f"{100 * x:.{digits}f}%"
    run = short["seeded_run"]
    assert f"public e-value of {run['public_e']:.0f}" in text and f"alarm on audit day {run['public_alarm_day']}" in text
    assert f"private e-value of {run['private_e_k35']:.2f}" in text
    path = dict(zip(run["along_the_audit"]["audit_day"], run["along_the_audit"]["private_e_k35"]))
    low = run["private_k35_lowest"]
    assert f"was {path[60]:.2f} on audit day 60 and {path[90]:.4f} on day 90" in text
    assert f"lowest value, {low['e']:.4f}, on day {low['audit_day']}" in text and 120 < low["growth_from_lowest_to_last"] < 150
    pop_s, pop_e = short["population"]["tiers"], exp["population"]["tiers"]
    assert f"alarmed in {pct(pop_s['private_k35']['alarm_share'])} of persons with the short constants and in {pct(pop_e['private_k35']['alarm_share'])}" in text
    assert f"below 0.1 in {pct(pop_s['private_k35']['share_below_0_1'], 1)} of persons with the short constants against {pct(pop_e['private_k35']['share_below_0_1'], 1)}" in text
    assert pop_e["private_k120"]["share_below_0_1"] == 0 and f"which alarmed in {pct(pop_e['private_k120']['alarm_share'])}" in text
    again = short["key_drawn_again_keyed_hash"]
    assert again["redraws"] == 400 and f"only {pct(again['tiers']['private_k35']['alarm_share'])} of the draws" in text
    assert 0.45 < again["tiers"]["private_k35"]["share_below_1"] < 0.55 and "half of the draws ended below 1" in text
    run = exp["seeded_run"]
    assert run["public_alarm_day"] is None and run["private_alarm_day_k120"] is None and run["private_alarm_day_k35"] is None
    a = run["along_the_audit"]
    for day in (90, 180, 270, 360, 450, 540, 630, 730):
        i = a["audit_day"].index(day)
        row = f"| {day} | {a['public_e'][i]:.2f} | {a['private_e_k35'][i]:.2f} | {a['private_e_k120'][i]:.2f} |"
        assert row in text, row
    vrf, hmac = exp["key_drawn_again_vrf"], exp["key_drawn_again_keyed_hash"]
    assert vrf["redraws"] == 200 and hmac["redraws"] == 400
    assert f"alarmed in {pct(vrf['tiers']['private_k120']['alarm_share'], 1)} of the draws and ended below 1 in {pct(vrf['tiers']['private_k120']['share_below_1'])}" in text
    assert f"the public tier alarmed in {pct(vrf['tiers']['public']['alarm_share'])}" in text
    assert vrf["tiers"]["private_k120"]["share_at_or_below_the_seeded_run"] == 0.04 and "lies at the 4% mark" in text
    assert f"400 draws gave {pct(hmac['tiers']['private_k120']['alarm_share'], 1)} and {pct(hmac['tiers']['public']['alarm_share'])}" in text
    noise = run["dither_against_service_noise"]
    assert f"correlation {noise['correlation']:.2f} over the 730 days, {abs(noise['in_standard_deviations']):.1f} standard deviations" in text
    assert 0.30 < noise["share_of_the_use_term_cancelled"] < 0.40 and "about a third" in text


@pytest.mark.slow
def test_the_script_reproduces_the_committed_result(redraws):
    assert json.loads(json.dumps(redraws.run(verbose=False))) == json.loads(COMMITTED.read_text())
