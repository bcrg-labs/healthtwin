import hashlib
import importlib.util
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from healthtwin import claims as cl
from healthtwin.proto import equality, run, twin as twin_mod
from healthtwin.proto.wire import Schedule
from healthtwin.protocol import packet_v2

ROOT = Path(__file__).resolve().parents[1]
COMMITTED = ROOT / "results" / "proto"
OWN_DAYS = 40
PARTS_OWN = {"heart rate that was sent, every day": 68, "score that the twin received, every day": 68,
             "score in the packet, every day": 68, "public vault of the twin, every audit day": 40,
             "public vault recomputed by the verifier, every audit day": 40,
             "private vault, 35-day window, every audit day": 40, "day of the first alarm, each vault": 3}
ACROSS_MACHINES = 1e-12
PARTS_60 = {"heart rate that was sent, every day": 88, "score that the twin received, every day": 88,
            "score in the packet, every day": 88, "public vault of the twin, every audit day": 60,
            "public vault recomputed by the verifier, every audit day": 60,
            "private vault, 35-day window, every audit day": 60, "day of the first alarm, each vault": 3}


def write_run(folder: Path, res: dict, constants: str) -> Path:
    p = res["params"]
    folder.mkdir(parents=True, exist_ok=True)
    res["packet"].write(folder / "packet.json")
    verdict = packet_v2.verdict_doc(res["packet"], packet_v2.verify(res["packet"]))
    (folder / "verify.json").write_text(json.dumps(verdict))
    (folder / twin_mod.RECORD_FILE).write_text(json.dumps(res["record"], allow_nan=False))
    (folder / "timings.json").write_text(json.dumps({
        "audit_days": p.audit_days, "seed": p.seed, "population": p.population, "constants": constants,
        "service": res["kind"], "warmup_days": p.warmup_days, "padding_days": p.pad_days,
        "schedule": res["schedule"].to_json()}))
    return folder


@pytest.fixture(scope="module")
def fresh(tmp_path_factory):
    res = run.run_in_process(audit_days=OWN_DAYS, kind="cheat_same", http=False, constants="short")
    return write_run(tmp_path_factory.mktemp("own") / "proto", res, "short")


@pytest.fixture(scope="module")
def own(fresh):
    return equality.compare_run(fresh)


@pytest.fixture
def copy(fresh, tmp_path):
    folder = tmp_path / "proto"
    shutil.copytree(fresh, folder)
    return folder


def edit(path: Path, change) -> None:
    doc = json.loads(path.read_text())
    change(doc)
    path.write_text(json.dumps(doc))


def test_a_run_made_on_this_machine_equals_the_code_of_the_experiments_bit_for_bit(own, fresh):
    assert own["all_equal"] is True and own["numbers_differing"] == 0 and own["largest_difference"] is None
    assert {k: v["numbers"] for k, v in own["parts"].items()} == PARTS_OWN
    assert own["numbers_compared"] == sum(PARTS_OWN.values()) == 327
    assert all(p == {"numbers": p["numbers"], "differ": 0, "largest_difference": None, "equal": True}
               for p in own["parts"].values())
    assert (own["audit_days"], own["warmup_days"], own["constants"], own["private_windows_days"]) == (
        OWN_DAYS, 28, "short", [35])
    assert own["packet_sha256"] == hashlib.sha256((fresh / "packet.json").read_bytes()).hexdigest()
    assert equality.NOISE_SEED == 4 and (equality.DESIGN, equality.BUDGET) == ("twolayer", 0.5)


def test_one_number_that_is_off_by_the_smallest_step_is_noticed(copy):
    def nudge_one(doc):
        doc["sent_heart_rate"][40] = float(np.nextafter(doc["sent_heart_rate"][40], np.inf))
    edit(copy / twin_mod.RECORD_FILE, nudge_one)
    doc = equality.compare_run(copy)
    assert doc["all_equal"] is False and doc["numbers_differing"] == 1
    part = doc["parts"]["heart rate that was sent, every day"]
    assert part["differ"] == 1 and part["equal"] is False and 0 < part["largest_difference"] < 1e-13
    assert doc["largest_difference"] == part["largest_difference"]
    assert all(p["equal"] for name, p in doc["parts"].items() if not name.startswith("heart rate"))
    assert "1 DIFFER, largest difference" in equality.lines({"runs": [doc]})[0]


@pytest.mark.parametrize("name,change,part", [
    ("packet.json", lambda d: d["outputs"].__setitem__(57, d["outputs"][57] + 1e-9), "score in the packet, every day"),
    ("verify.json", lambda d: d["log_e_public"].__setitem__(39, d["log_e_public"][39] + 1.0),
     "public vault recomputed by the verifier, every audit day"),
    (twin_mod.RECORD_FILE, lambda d: d["log_e_private"]["35"].__setitem__(38, 0.123),
     "private vault, 35-day window, every audit day"),
    (twin_mod.RECORD_FILE, lambda d: d["first_alarm"].__setitem__("public", 21), "day of the first alarm, each vault"),
    (twin_mod.RECORD_FILE, lambda d: d["score"].pop(), "score that the twin received, every day"),
    (twin_mod.RECORD_FILE, lambda d: d["log_e_private"].__setitem__("120", [0.0] * OWN_DAYS),
     "private vault, 120-day window, every audit day"),
])
def test_a_difference_in_any_part_is_reported_in_that_part(copy, name, change, part):
    edit(copy / name, change)
    doc = equality.compare_run(copy)
    assert doc["all_equal"] is False
    assert [k for k, v in doc["parts"].items() if not v["equal"]] == [part]
    assert doc["parts"][part]["differ"] >= 1


def test_the_series_are_compared_as_floating_point_numbers():
    same = equality.compare([1.0, 0.1 + 0.2, None], np.array([1.0, 0.30000000000000004, np.nan])[:2].tolist() + [None])
    assert same == {"numbers": 3, "differ": 0, "largest_difference": None, "equal": True}
    close = equality.compare([0.1 + 0.2], [0.3])
    assert close["differ"] == 1 and close["equal"] is False and close["largest_difference"] == pytest.approx(5.6e-17, rel=0.1)
    assert equality.compare([1.0, None], [1.0, 3.0]) == {"numbers": 2, "differ": 1, "largest_difference": None, "equal": False}
    short = equality.compare([1.0], [1.0, 2.0])
    assert short["differ"] == 2 and short["equal"] is False and short["note"] == "lengths 1 and 2"
    assert equality.compare([596, None], [596.0, None])["equal"]


def test_a_folder_that_is_not_a_finished_run_is_refused(copy):
    (copy / "verify.json").unlink()
    with pytest.raises(SystemExit, match="not a finished prototype run: verify.json missing"):
        equality.compare_run(copy)


def test_a_run_with_the_constants_of_the_experiments_and_padding_days(fresh, tmp_path):
    res = run.run_in_process(audit_days=10, kind="cheat_same", http=False, constants="experiment")
    write_run(tmp_path, res, "experiment")
    doc = equality.compare_run(tmp_path)
    assert doc["all_equal"] is True and doc["private_windows_days"] == [] and doc["padding_days"] == 8
    assert {k: v["numbers"] for k, v in doc["parts"].items()} == {
        "heart rate that was sent, every day": 198, "score that the twin received, every day": 198,
        "score in the packet, every day": 198, "public vault of the twin, every audit day": 10,
        "public vault recomputed by the verifier, every audit day": 10, "day of the first alarm, each vault": 1}
    both = equality.compare_runs([fresh, tmp_path])
    assert both["all_equal"] is True and [r["audit_days"] for r in both["runs"]] == [OWN_DAYS, 10]
    assert both["numbers_compared"] == 327 + doc["numbers_compared"] and both["numbers_differing"] == 0
    assert equality.lines(both) == [
        "40 audit days, short constants, private windows 35: 327 numbers compared, all equal",
        f"10 audit days, experiment constants, private windows none fits: {doc['numbers_compared']} numbers compared, all equal"]


def test_the_script_writes_the_file_that_claim_8_reads(copy, tmp_path, capsys):
    spec = importlib.util.spec_from_file_location("proto_equality", ROOT / "experiments" / "proto_equality.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    out = tmp_path / "results" / "proto"
    out.mkdir(parents=True)
    assert script.main(["--run", str(copy), "--out", str(out / "equality.json")]) == 0
    text = (out / "equality.json").read_text()
    assert str(tmp_path) not in text and "seconds" not in text and "_ms" not in text
    assert "327 numbers compared, all equal" in capsys.readouterr().out
    cf = cl.load()
    claim = lambda root, profile: [r for r in cl.evaluate(cf, cl.Results(root), profile)
                                   if r.claim.id == "prototype_equals_experiments"][0]
    result = claim(tmp_path / "results", "reproduce")
    assert result.met is True and cl.verdict(cf, result) == "Identical" and cl.headline_text(result) == "identical"
    edit(copy / twin_mod.RECORD_FILE, lambda d: d["score"].__setitem__(3, d["score"][3] + 1.0))
    assert script.main(["--run", str(copy), "--out", str(out / "equality.json")]) == 0
    assert json.loads((out / "equality.json").read_text())["all_equal"] is False
    spoiled = claim(tmp_path / "results", "reproduce")
    assert spoiled.met is False and cl.verdict(cf, spoiled) == "Differs"
    assert cl.verdict(cf, claim(tmp_path / "results", "quick")) is None


def test_the_committed_file_compares_60_and_730_days_and_every_number_is_equal():
    doc = json.loads((COMMITTED / "equality.json").read_text())
    assert doc["all_equal"] is True and doc["numbers_differing"] == 0
    short, long = doc["runs"]
    assert (short["audit_days"], short["warmup_days"], short["padding_days"], short["constants"]) == (60, 28, 0, "short")
    assert short["private_windows_days"] == [35] and short["all_equal"] is True and short["largest_difference"] is None
    assert {k: v["numbers"] for k, v in short["parts"].items()} == PARTS_60
    assert short["packet_sha256"] == hashlib.sha256((COMMITTED / "packet.json").read_bytes()).hexdigest()
    assert (long["audit_days"], long["warmup_days"], long["padding_days"], long["constants"]) == (730, 180, 8, "experiment")
    assert long["private_windows_days"] == [35, 120] and (long["seed"], long["service"]) == (short["seed"], "cheat_same")
    assert {k: v["numbers"] for k, v in long["parts"].items()} == {
        "heart rate that was sent, every day": 918, "score that the twin received, every day": 918,
        "score in the packet, every day": 918, "public vault of the twin, every audit day": 730,
        "public vault recomputed by the verifier, every audit day": 730,
        "private vault, 35-day window, every audit day": 730, "private vault, 120-day window, every audit day": 730,
        "day of the first alarm, each vault": 5}
    for one in (short, long):
        assert all(p == {"numbers": p["numbers"], "differ": 0, "largest_difference": None, "equal": True}
                   for p in one["parts"].values())
        assert one["numbers_compared"] == sum(p["numbers"] for p in one["parts"].values()) and one["numbers_differing"] == 0
    assert (short["numbers_compared"], long["numbers_compared"], doc["numbers_compared"]) == (447, 5679, 6126)
    text = (ROOT / "docs" / "prototype.md").read_text()
    assert "447 numbers are compared" in text and "5,679; all are" in text
    cf = cl.load()
    result = [r for r in cl.evaluate(cf, cl.Results(ROOT / "results"), "reproduce")
              if r.claim.id == "prototype_equals_experiments"][0]
    assert cl.verdict(cf, result) == "Identical"


def gap(prototype, experiment) -> float:
    a = np.array([np.nan if v is None else v for v in prototype], dtype=float)
    b = np.array([np.nan if v is None else v for v in np.asarray(experiment).tolist()], dtype=float)
    assert a.shape == b.shape and np.array_equal(np.isnan(a), np.isnan(b))
    return float(np.nanmax(np.abs(a - b))) if np.isfinite(a).any() else 0.0


def test_the_committed_60_day_run_computed_again_on_this_machine():
    read = lambda name: json.loads((COMMITTED / name).read_text())
    packet, verdict, about, record = (read(name) for name in equality.RUN_FILES)
    params = twin_mod.prototype_params(about["audit_days"], about["seed"], about["population"], about["constants"])
    des, y, audit = equality.experiment_code(params, Schedule.from_json(about["schedule"]), about["service"])
    assert equality.compare(record["sent_heart_rate"], des.Up[0])["equal"]
    assert equality.compare(record["score"], y[0])["equal"] and equality.compare(packet["outputs"], y[0])["equal"]
    first = audit.first_alarms()
    assert sorted(first) == sorted(record["first_alarm"])
    assert all(record["first_alarm"][k] is None and not np.isfinite(first[k][0]) for k in first)
    private = audit.log_e_private()
    assert sorted(private) == [int(k) for k in record["log_e_private"]] == [35]
    gaps = {"the twin's public vault": gap(record["log_e_public"], audit.log_e_public()[0]),
            "the verifier's public vault": gap(verdict["log_e_public"], audit.log_e_public()[0]),
            "the private vault": gap(record["log_e_private"]["35"], private[35][0])}
    assert all(g <= ACROSS_MACHINES for g in gaps.values()), gaps
    assert len(record["log_e_public"]) == len(verdict["log_e_public"]) == len(record["log_e_private"]["35"]) == 60


def test_the_docs_say_what_is_exact_and_what_is_not():
    text = " ".join((ROOT / "docs" / "prototype.md").read_text().split())
    assert ("give the same numbers bit for bit. Across machines, the last digits of floating-point results can differ; "
            "the re-run check of each run reports how much.") in text
    for row in ('| Commit `74868ae`, workflow "CI", job "page" | Linux, x86_64 | 156 numbers differ, by at most 2.42e-14 |',
                '| Commit `d622cb4`, workflow "Platforms", job "windows-latest" | Windows, x86_64 (Python 3.11.9) | '
                '160 numbers differ, by at most 2.42e-14 |',
                '| Commit `d622cb4`, workflow "Platforms", job "macos-latest" | macOS, arm64 | identical |'):
        assert row in text, row
    assert "In these three runs the difference appeared on the two x86_64 machines and not on the arm64 one" in text
    assert f"a difference of {ACROSS_MACHINES:g}" in text
    assert "a tolerance of that test, not the criterion of claim 8" in text
    claim = [c for c in cl.load().claims if c.id == "prototype_equals_experiments"][0]
    assert [(k.cells, k.op, k.bound) for k in claim.checks] == [(("all_equal",), "==", "true")]
