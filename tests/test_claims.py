import hashlib
import json
import math
import re
import subprocess
import tomllib
from pathlib import Path

import pytest

from healthtwin import claims as cl

ROOT = Path(__file__).resolve().parents[1]
NOT_WRITTEN_YET: set[str] = set()

META = """
[meta]
version = 1
alpha = 0.05
verdict_profile = "reproduce"
verdict_met = "Target met"
verdict_not_met = "Target not met"
verdict_identical = "Identical"
verdict_differs = "Differs"
quick_not_measured = "not measured in the quick profile"
page_note = "A note."
"""

CLAIM = """
[[claim]]
id = "{id}"
title = "A title"
kind = "{kind}"
claim = "c"
measurement = "m"
target = "t"
target_short = "ts"
refuted_if = "r"
source = "s"
criteria_written = 2026-11-21
"""

RATE_CHECK = """
[[claim.check]]
role = "target"
label = "rates"
file = "rates.json"
path = "table.inner"
cells = ["a", "b"]
stats = ["by_1825d"]
op = "<="
bound = "alpha + 2*se"
quick = ["by_730d"]
unit = "share"
summary = "highest"
headline = "highest {}"
"""


def write_claims(tmp_path, text):
    path = tmp_path / "claims.toml"
    path.write_text(text)
    return path


def write_results(tmp_path, profile, name, doc):
    path = tmp_path / "results" / profile / name if "/" not in name else tmp_path / "results" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc))


def rates(a, b, stat, n=400):
    return {"table": {"inner": {"a": {stat: a, "n": n}, "b": {stat: b, "n": n}}}}


def test_the_committed_file_loads_with_its_nine_claims():
    cf = cl.load()
    assert [c.id for c in cf.claims] == ["validity", "same_day_public", "boundary", "nudge_needed", "seal",
                                         "negative_control", "parity", "prototype_equals_experiments", "altered_packet"]
    assert [c.kind for c in cf.claims] == (["design target"] * 5 + ["pre-specified"] + ["equality check"] * 2
                                           + ["pre-specified"])
    assert cf.alpha == 0.05 and cf.verdict_profile == "reproduce"
    m = cf.meta
    assert (m["verdict_met"], m["verdict_not_met"]) == ("Target met", "Target not met")
    assert (m["verdict_identical"], m["verdict_differs"]) == ("Identical", "Differs")
    assert all(any(k.role == "target" for k in c.checks) for c in cf.claims)


def test_two_claims_are_called_pre_specified_and_the_page_note_is_the_agreed_sentence():
    cf = cl.load()
    assert [c.id for c in cf.claims if c.kind == "pre-specified"] == ["negative_control", "altered_packet"]
    assert cf.meta["page_note"] == ("Design targets are the values the method was built to meet on synthetic data. "
                                    "The confirmatory test is E6, whose analysis is pre-registered.")
    for c in cf.claims:
        if c.kind == "design target":
            text = " ".join((c.title, c.claim, c.measurement, c.target, c.refuted_if)).lower()
            assert not any(w in text for w in ("pre-stated", "pre-registered", "written before")), c.id


@pytest.mark.parametrize("profile", cl.PROFILES)
def test_every_field_the_file_names_exists_in_the_committed_results(profile):
    cf = cl.load()
    for result in cl.evaluate(cf, cl.Results(ROOT / "results"), profile):
        for check in result.checks:
            if check.status == "missing":
                assert set(check.check.files) <= NOT_WRITTEN_YET, (result.claim.id, check.reason)
            if check.status == "measured":
                assert check.items and all(i.value is not None or check.check.ratio for i in check.items)


def test_the_committed_full_results_give_every_claim_with_results_a_verdict():
    cf = cl.load()
    for result in cl.evaluate(cf, cl.Results(ROOT / "results"), "reproduce"):
        word = cl.verdict(cf, result)
        if any(set(k.check.files) <= NOT_WRITTEN_YET for k in result.targets):
            assert word is None and "no results file" in result.why_not
        else:
            expected = ("Identical", "Differs") if result.claim.kind == "equality check" else (
                "Target met", "Target not met")
            assert word in expected, result.claim.id


def test_the_standard_error_bound_is_that_of_the_exactness_tests():
    assert cl.parse_bound("alpha + 2*se", 0.05, 728) == pytest.approx(0.05 + 2 * math.sqrt(0.05 * 0.95 / 728))
    assert cl.parse_bound("0.80", 0.05, None) == 0.8
    assert cl.parse_bound("true", 0.05, None) is True and cl.parse_bound("false", 0.05, None) is False
    with pytest.raises(cl.ClaimsError, match="needs the number of persons"):
        cl.parse_bound("alpha + 2*se", 0.05, None)
    with pytest.raises(cl.ClaimsError, match="is not a number"):
        cl.parse_bound("about five", 0.05, 10)


def test_a_quick_run_never_gives_target_not_met(tmp_path):
    cf = cl.load(write_claims(tmp_path, META + CLAIM.format(id="x", kind="design target") + RATE_CHECK))
    write_results(tmp_path, "quick", "rates.json", rates(0.9, 0.95, "by_730d", n=60))
    result, = cl.evaluate(cf, cl.Results(tmp_path / "results"), "quick")
    assert result.met is False and len(result.failed) == 2
    assert cl.verdict(cf, result) is None
    line = cl.numbers_line(cf, result)
    assert line == "2 of 2 numbers outside their targets"
    data = json.dumps(cl.to_json(cf, result))
    assert "Target not met" not in data and "Differs" not in data and json.loads(data)["verdict"] is None


def test_the_reproduce_profile_gives_the_verdict(tmp_path):
    cf = cl.load(write_claims(tmp_path, META + CLAIM.format(id="x", kind="design target") + RATE_CHECK))
    bound = 0.05 + 2 * math.sqrt(0.05 * 0.95 / 400)
    write_results(tmp_path, "reproduce", "rates.json", rates(0.01, round(bound, 4) - 0.0001, "by_1825d"))
    result, = cl.evaluate(cf, cl.Results(tmp_path / "results"), "reproduce")
    assert cl.verdict(cf, result) == "Target met"
    assert cl.numbers_line(cf, result) == "2 of 2 numbers within their targets"
    write_results(tmp_path, "reproduce", "rates.json", rates(0.01, bound + 0.001, "by_1825d"))
    result, = cl.evaluate(cf, cl.Results(tmp_path / "results"), "reproduce")
    assert cl.verdict(cf, result) == "Target not met"
    assert [(i.entry, i.passed) for i in result.failed] == [("b", False)]
    assert result.failed[0].bound == pytest.approx(bound)


def test_an_equality_check_is_labelled_identical_or_differs_and_follows_the_same_rule(tmp_path):
    check = """
[[claim.check]]
role = "target"
label = "all equal"
files = ["one.json", "two.json"]
path = "cmp"
cells = ["all_match"]
stats = ["value"]
op = "=="
bound = "true"
quick = ["value"]
unit = "flag"
summary = "all"
"""
    cf = cl.load(write_claims(tmp_path, META + CLAIM.format(id="x", kind="equality check") + check))
    for profile in cl.PROFILES:
        write_results(tmp_path, profile, "one.json", {"cmp": {"all_match": True}})
        write_results(tmp_path, profile, "two.json", {"cmp": {"all_match": False}})
    results = cl.Results(tmp_path / "results")
    full, = cl.evaluate(cf, results, "reproduce")
    quick, = cl.evaluate(cf, results, "quick")
    assert cl.verdict(cf, full) == "Differs" and cl.verdict(cf, quick) is None
    assert cl.numbers_line(cf, quick) == "differs in 1 of 2 comparisons"
    assert cl.value_text(quick.checks[0]) == "equal in 1 of 2 files"
    write_results(tmp_path, "reproduce", "two.json", {"cmp": {"all_match": True}})
    full, = cl.evaluate(cf, cl.Results(tmp_path / "results"), "reproduce")
    assert cl.verdict(cf, full) == "Identical" and cl.numbers_line(cf, full) == "identical"


def test_what_the_quick_profile_does_not_hold_is_called_not_measured(tmp_path):
    check = RATE_CHECK.replace('quick = ["by_730d"]', "quick = []")
    cf = cl.load(write_claims(tmp_path, META + CLAIM.format(id="x", kind="design target") + check))
    write_results(tmp_path, "quick", "rates.json", rates(0.9, 0.9, "by_730d"))
    result, = cl.evaluate(cf, cl.Results(tmp_path / "results"), "quick")
    assert result.checks[0].status == "not measured" and result.met is None
    assert cl.numbers_line(cf, result) == "not measured in the quick profile"


def test_a_missing_file_or_field_gives_no_verdict_and_says_why(tmp_path):
    cf = cl.load(write_claims(tmp_path, META + CLAIM.format(id="x", kind="design target") + RATE_CHECK))
    result, = cl.evaluate(cf, cl.Results(tmp_path / "results"), "reproduce")
    assert cl.verdict(cf, result) is None and result.why_not == "no results file rates.json"
    assert cl.numbers_line(cf, result) == "not available (no results file rates.json)"
    write_results(tmp_path, "reproduce", "rates.json", {"table": {"inner": {"a": {"by_1825d": 0.0, "n": 5}}}})
    result, = cl.evaluate(cf, cl.Results(tmp_path / "results"), "reproduce")
    assert cl.verdict(cf, result) is None and "field not found" in result.why_not


def test_ratios_rows_and_reported_checks(tmp_path):
    checks = """
[[claim.check]]
role = "target"
label = "ratio of median days"
file = "f.json"
path = "power"
ratio = ["two", "white"]
stats = ["median_day"]
op = "<="
bound = "1.4"
quick = ["median_day"]
unit = "ratio"
summary = "each"

[[claim.check]]
role = "target"
label = "void packets"
file = "f.json"
path = "table"
rows = ["A1 ", "A4 "]
field = "sealed_public"
op = "=="
bound = "0"
quick = ["sealed_public"]
unit = "void"
summary = "all"

[[claim.check]]
role = "reported"
label = "for the record"
file = "proto/extra.json"
path = ""
cells = ["count"]
stats = ["value"]
quick = ["value"]
unit = "count"
summary = "sum"
"""
    cf = cl.load(write_claims(tmp_path, META + CLAIM.format(id="x", kind="design target") + checks))
    doc = {"power": {"two": {"median_day": 399}, "white": {"median_day": 361}},
           "table": [{"attack": "A1 declares late", "sealed_public": 0.0},
                     {"attack": "A3 edits", "sealed_public": 0.03},
                     {"attack": "A4 withholds", "sealed_public": 0.0}]}
    write_results(tmp_path, "reproduce", "f.json", doc)
    write_results(tmp_path, "reproduce", "proto/extra.json", {"count": 41})
    result, = cl.evaluate(cf, cl.Results(tmp_path / "results"), "reproduce")
    ratio, rows, reported = result.checks
    assert ratio.items[0].value == pytest.approx(399 / 361) and ratio.passed
    assert [i.entry for i in rows.items] == ["A1 declares late", "A4 withholds"] and rows.passed
    assert reported.items[0].value == 41 and reported.passed is None and reported.items[0].passed is None
    assert cl.verdict(cf, result) == "Target met" and len(result.measured) == 3
    doc["power"]["two"]["median_day"] = None
    write_results(tmp_path, "reproduce", "f.json", doc)
    result, = cl.evaluate(cf, cl.Results(tmp_path / "results"), "reproduce")
    assert result.checks[0].items[0].value is None and cl.verdict(cf, result) == "Target not met"


@pytest.mark.parametrize("change,message", [
    (lambda t: t.replace('kind = "design target"', 'kind = "pre-registered"'), "kind must be one of"),
    (lambda t: t.replace('role = "target"', 'role = "goal"'), "role must be one of"),
    (lambda t: t.replace('op = "<="\n', ""), "a target needs 'op'"),
    (lambda t: t.replace('op = "<="', 'op = "~"'), "a target needs 'op'"),
    (lambda t: t.replace('bound = "alpha + 2*se"', 'bound = "small"'), "is not a number"),
    (lambda t: t.replace('cells = ["a", "b"]', 'cells = ["a"]\nratio = ["a", "b"]'), "exactly one of"),
    (lambda t: t.replace('file = "rates.json"', 'file = "rates.json"\nfiles = ["x.json"]'), "either 'file' or 'files'"),
    (lambda t: t.replace('quick = ["by_730d"]', 'quick = ["by_730d"]\ncolour = "blue"'), "unknown key"),
    (lambda t: t.replace('quick = ["by_730d"]\n', ""), "'quick' is missing"),
    (lambda t: t.replace('unit = "share"', 'unit = "percent"'), "unit must be one of"),
    (lambda t: t.replace('summary = "highest"', 'summary = "mean"'), "unit must be one of"),
    (lambda t: t.replace('unit = "share"\n', ""), "'unit' is missing"),
    (lambda t: t.replace('headline = "highest {}"', 'headline = "highest"'), "the place of the number"),
    (lambda t: t.replace('summary = "highest"', 'summary = "highest"\nlead = ["z"]\nlead_text = "{}"'), "'lead' names entries"),
    (lambda t: t.replace('summary = "highest"', 'summary = "each"'), "each needs a name"),
    (lambda t: t.replace('summary = "highest"', 'summary = "each"\nnames = ["only one"]'), "one name for each entry"),
    (lambda t: t.replace('summary = "highest"', 'summary = "each"\nnames = ["{} and {}", "b"]'), "one name for each entry"),
    (lambda t: t.replace('summary = "highest"', 'summary = "each"\nnames = ["a", "b"]')
               .replace('stats = ["by_1825d"]', 'stats = ["by_730d", "by_1825d"]'), "the one statistic to list"),
    (lambda t: t.replace('target_short = "ts"\n', ""), "missing \\['target_short'\\]"),
    (lambda t: t.replace('title = "A title"\n', ""), "missing \\['title'\\]"),
    (lambda t: t.replace("verdict_differs", "verdict_other"), "\\[meta\\]: missing"),
    (lambda t: t.replace('role = "target"', 'role = "reported"'), "no check with role 'target'"),
    (lambda t: t + CLAIM.format(id="x", kind="design target") + RATE_CHECK, "ids are not unique"),
    (lambda t: META, "lists no claim"),
])
def test_a_malformed_file_is_refused(tmp_path, change, message):
    text = META + CLAIM.format(id="x", kind="design target") + RATE_CHECK
    with pytest.raises(cl.ClaimsError, match=message):
        cl.load(write_claims(tmp_path, change(text)))


def test_result_files_lists_each_file_once():
    names = cl.load().result_files()
    assert len(set(names)) == len(names)
    assert {"e1_validity.json", "e2_frontier.json", "e3_framing.json", "e5_crowd.json", "negative_control.json",
            "proto/equality.json", "proto/tamper.json"} == set(names)


CRITERIA_SHA256 = "d04b4113717fd4458e9784dfedc25814bef40280dc9e6e4f6f381a9728ae7ed7"
CRITERIA_COMMIT = "416ec0c"
CLAIM_KEYS = ("id", "title", "kind", "claim", "measurement", "target", "refuted_if", "source", "criteria_written",
              "criteria_note")
CHECK_KEYS = ("role", "label", "file", "files", "path", "cells", "ratio", "rows", "field", "stats", "op", "bound", "quick")
META_KEYS = ("version", "alpha", "verdict_profile", "verdict_met", "verdict_not_met", "verdict_identical",
             "verdict_differs", "quick_not_measured", "page_note", "main_design", "main_budget_bpm2")
DISPLAY_KEYS = {"target_short", "unit", "summary", "show", "headline", "lead", "lead_text", "names"}


FIRST_CLAIMS = 8
ALTERED_PACKET_SHA256 = "207177ee7efa109a7e79d752e1c34e6b5ddb0eb543333b1f441f43c0bfd7baa4"
TAMPER_SHA256 = "6f6977a60971b5d2a032ac7cf89cad035432e64688e67141635ee3c294ac8f05"
TAMPER_COPY_KEYS = ("id", "alteration", "attack_id", "rules", "names_day", "message")
TAMPER_META_KEYS = ("version", "altered_day", "verifier", "copies")


def criteria(doc: dict, claims: slice = slice(None)) -> dict:
    return {"meta": {k: doc["meta"][k] for k in META_KEYS},
            "claims": [{**{k: str(c[k]) for k in CLAIM_KEYS if k in c},
                        "checks": [{k: check[k] for k in CHECK_KEYS if k in check} for check in c["check"]]}
                       for c in doc["claim"][claims]]}


def sha(data) -> str:
    return hashlib.sha256(json.dumps(data, sort_keys=True, ensure_ascii=True).encode()).hexdigest()


def test_the_display_fields_changed_no_criterion():
    doc = tomllib.loads(cl.DEFAULT_FILE.read_text(encoding="utf-8"))
    assert sha(criteria(doc, slice(0, FIRST_CLAIMS))) == CRITERIA_SHA256
    for c in doc["claim"]:
        assert set(c) - set(CLAIM_KEYS) - {"check"} <= DISPLAY_KEYS, c["id"]
        for check in c["check"]:
            assert set(check) - set(CHECK_KEYS) <= DISPLAY_KEYS, c["id"]
    assert set(doc["meta"]) == set(META_KEYS)


def test_the_criteria_are_those_of_the_commit_named_above_where_history_is_at_hand():
    old = subprocess.run(["git", "show", f"{CRITERIA_COMMIT}:configs/claims.toml"], cwd=ROOT, capture_output=True,
                         text=True)
    if old.returncode != 0:
        pytest.skip("no git history with that commit (a shallow or exported checkout)")
    now = tomllib.loads(cl.DEFAULT_FILE.read_text(encoding="utf-8"))
    assert criteria(tomllib.loads(old.stdout)) == criteria(now, slice(0, FIRST_CLAIMS))


def test_the_criteria_of_the_tamper_check_are_those_committed_before_it_existed():
    doc = tomllib.loads(cl.DEFAULT_FILE.read_text(encoding="utf-8"))
    assert len(doc["claim"]) == FIRST_CLAIMS + 1 and doc["claim"][FIRST_CLAIMS]["id"] == "altered_packet"
    assert sha(criteria(doc, slice(FIRST_CLAIMS, None))["claims"]) == ALTERED_PACKET_SHA256
    spec = tomllib.loads((ROOT / "configs" / "tamper.toml").read_text(encoding="utf-8"))
    pinned = {"meta": {k: spec["meta"][k] for k in TAMPER_META_KEYS},
              "copies": [{k: c[k] for k in TAMPER_COPY_KEYS if k in c} for c in spec["copy"]]}
    assert sha(pinned) == TAMPER_SHA256
    assert spec["meta"]["altered_day"] == "middle" and spec["meta"]["copies"] == len(spec["copy"]) == 5
    assert {c["id"]: c["rules"] for c in spec["copy"]} == {
        "forged_round": ["R10"], "round_of_the_day_before": ["R2", "R7", "R11"], "withheld_day": ["R5", "R7"],
        "edited_score": ["R7"], "small_order_key": ["R8"]}
    assert {c["id"]: c["attack_id"] for c in spec["copy"]} == {
        "forged_round": "", "round_of_the_day_before": "A1", "withheld_day": "A4", "edited_score": "",
        "small_order_key": "A1"}
    assert [c["id"] for c in spec["copy"] if not c["names_day"]] == ["small_order_key"]
    check = doc["claim"][FIRST_CLAIMS]["check"][0]
    assert (check["cells"], check["op"], check["bound"]) == (["refused_as_specified"], "==", str(spec["meta"]["copies"]))


def test_short_targets_use_the_language_of_design_targets():
    banned = ("pre-stated", "pre-registered", "pre-specified", "prespecified", "preregistered", "written before",
              "stated in advance", "a priori")
    for c in cl.load().claims:
        assert c.target_short and len(c.target_short) <= 60, c.id
        if c.kind == "pre-specified":
            continue
        text = " ".join((c.title, c.claim, c.measurement, c.target, c.target_short, c.refuted_if)).lower()
        text += " ".join(k.label + (k.headline or "") + k.lead_text for k in c.checks).lower()
        assert not [w for w in banned if w in text], c.id


def test_numbers_as_text():
    assert cl.number_text(0.0495, "share") == "4.95%"
    assert cl.number_text(0.717, "share") == "71.7%" and cl.number_text(1.0, "share") == "100%"
    assert cl.number_text(0.0, "share") == "0.00%" and cl.number_text(0.1, "share") == "10.0%"
    assert cl.number_text(0.0, "groups", 36) == "0 of 36 groups" and cl.number_text(0.25, "groups", 36) == "9 of 36 groups"
    assert cl.number_text(43, "days") == "43 days" and "under half" in cl.number_text(None, "days")
    assert cl.number_text(2.2756, "ratio") == "2.28" and cl.number_text(1.02569, "multiplier") == "1.0257"
    assert cl.number_text(True, "valid") == "valid" and cl.number_text(False, "valid") == "not valid"
    assert cl.number_text(0.0, "void") == "void packet" and cl.number_text(0.03, "void") == "not void (3.00%)"
    assert cl.number_text(True, "flag") == "equal" and cl.number_text(False, "flag") == "differs"
    assert cl.number_text(158, "count") == "158" and cl.number_text(None, "share") == "none"


def test_the_summary_follows_the_kind_of_target():
    cf = cl.load()
    full = {r.claim.id: r for r in cl.evaluate(cf, cl.Results(ROOT / "results"), "reproduce")}
    for cid, result in full.items():
        for c in result.targets:
            many_shares = c.check.unit == "share" and c.check.op == "<=" and len(c.check.cells) * len(c.check.stats) > 3
            assert (c.check.summary == "highest") == many_shares, (cid, c.check.label)
    e1 = json.loads((ROOT / "results" / "reproduce" / "e1_validity.json").read_text())["package_profile"]
    honest = ("honest_coach", "honest_insurer", "honest_own_sensor", "honest_weather")
    top = max(e1["validity"][f"{k}|{d}|public"][s] for k in honest for d in ("twolayer", "white", "matched")
              for s in ("by_365d", "by_730d", "by_1825d"))
    assert cl.value_text(full["validity"].checks[0]) == f"{cl.number_text(top, 'share')} (highest of 36)"
    e5 = json.loads((ROOT / "results" / "reproduce" / "e5_crowd.json").read_text())["package_profile"]["crowd"]
    assert cl.headline_text(full["same_day_public"]) == f"{e5['cheat_same|group20']['median_day']} days"
    assert cl.headline_text(full["validity"]).startswith("Highest share: public ")
    assert cl.headline_text(full["prototype_equals_experiments"]) == "identical"
    assert cl.headline_text(full["altered_packet"]) == "5 of 5 altered copies refused as specified"
    empty = {r.claim.id: r for r in cl.evaluate(cf, cl.Results(ROOT / "results" / "no-such-folder"), "reproduce")}
    assert cl.headline_text(empty["prototype_equals_experiments"]) is None and cl.headline_text(empty["altered_packet"]) is None


def test_the_design_in_use_leads_the_check_on_the_insurer_with_its_own_sensor():
    cf = cl.load()
    result = next(r for r in cl.evaluate(cf, cl.Results(ROOT / "results"), "reproduce") if r.claim.id == "nudge_needed")
    e1 = json.loads((ROOT / "results" / "reproduce" / "e1_validity.json").read_text())["package_profile"]
    private = e1["validity"]["honest_own_sensor|twolayer|private"]["by_1825d"]
    public = e1["validity"]["honest_own_sensor|twolayer|public"]["by_1825d"]
    passive = e1["passive_drsign"]["honest_own_sensor"]["by_1825d"]
    assert cl.lead_text(result.checks[1]) == (f"Two-layer nudge, the design in use: private {cl.number_text(private, 'share')}, "
                                              f"public {cl.number_text(public, 'share')}")
    assert cl.headline_text(result).startswith(f"Passive {cl.number_text(passive, 'share')}; vaults, highest ")
    assert cl.lead_text(result.checks[0]) is None


def test_bounds_as_text():
    cf = cl.load()
    by_id = {r.claim.id: r for r in cl.evaluate(cf, cl.Results(ROOT / "results"), "reproduce")}
    texts = [cl.bound_text(c, cf.alpha) for c in by_id["boundary"].checks]
    assert texts[1:7] == ["at least 70%", "at least 80%", "at least 80%", "at most 50%", "at least 1.5", "at most 1.4"]
    n = json.loads((ROOT / "results" / "reproduce" / "e5_crowd.json").read_text())["package_profile"]["crowd"]["cheat_lag1|group20"]["n"]
    bound = cl.number_text(0.05 + 2 * (0.05 * 0.95 / n) ** 0.5, "share")
    assert texts[0] == f"at most 5% + 2 SE, which is {bound} with {n} groups" and texts[7] is None
    assert cl.bound_text(by_id["validity"].checks[0], cf.alpha) == "at most 5% + 2 SE, which is 6.62% with 728 persons"
    assert cl.bound_text(by_id["same_day_public"].checks[0], cf.alpha) == "at most 60 days"
    assert cl.bound_text(by_id["seal"].checks[2], cf.alpha) == "must be a void packet"
    assert cl.bound_text(by_id["parity"].checks[0], cf.alpha) == "must be equal"
    assert cl.bound_text(by_id["nudge_needed"].checks[0], cf.alpha).startswith("above 5% + 2 SE")


def test_show_picks_the_statistic_and_the_quick_profile_falls_back_to_its_last():
    cf = cl.load()
    for profile, stat in (("reproduce", "by_1825d"), ("quick", "by_730d")):
        result = next(r for r in cl.evaluate(cf, cl.Results(ROOT / "results"), profile) if r.claim.id == "boundary")
        shown = cl.shown_items(result.checks[7])
        assert [i.stat for i in shown] == [stat] * 3 and cl.value_text(result.checks[7]).count(" · ") == 2


def test_a_cell_with_several_numbers_names_each_of_them():
    cf = cl.load()
    listed = 0
    for profile in cl.PROFILES:
        for result in cl.evaluate(cf, cl.Results(ROOT / "results"), profile):
            for c in result.checks:
                text = cl.value_text(c)
                if text is None or " · " not in text:
                    continue
                listed += 1
                parts = text.split(" (within ")[0].split(" · ")
                assert len(parts) == len(c.check.names) == len(c.check.cells), c.check.label
                for part, name in zip(parts, c.check.names):
                    before, _, after = name.partition("{}")
                    assert part.startswith(before) and part.endswith(after) and len(part) > len(name), (part, name)
    assert listed >= 12
    full = {r.claim.id: r for r in cl.evaluate(cf, cl.Results(ROOT / "results"), "reproduce")}
    power = json.loads((ROOT / "results" / "reproduce" / "e2_frontier.json").read_text())["package_profile"]["power"]
    share = lambda kind: cl.number_text(power[f"D=0.5|{kind}|twolayer|public"]["by_1825d"], "share")
    assert cl.value_text(full["boundary"].checks[7]) == (f"yesterday {share('cheat_lag1')} · 7-day mean {share('cheat_mean7')} · "
                                                         f"28-day mean {share('cheat_mean28')}")
    nc = json.loads((ROOT / "results" / "reproduce" / "negative_control.json").read_text())["cells"]
    sent = lambda kind: cl.number_text(nc[f"{kind}|sent_value|private"]["by_1825d"], "share")
    assert cl.headline_text(full["negative_control"]) == f"today's value {sent('cheat_same')} · 28-day mean {sent('cheat_mean28')}"
    crowd = cl.value_text(full["same_day_public"].checks[2])
    assert re.fullmatch(r"\d+ days in groups of 5 · \d+ days in groups of 10 · \d+ days in groups of 50", crowd)


def test_numbers_of_a_shorter_horizon_say_so():
    cf = cl.load()
    by = lambda profile: {r.claim.id: r for r in cl.evaluate(cf, cl.Results(ROOT / "results"), profile)}
    assert cl.value_text(by("quick")["boundary"].checks[7]).endswith("(within 2 years)")
    assert "within" not in cl.value_text(by("reproduce")["boundary"].checks[7])
    assert "within" not in cl.value_text(by("quick")["negative_control"].checks[2])
