import hashlib
import json
import tomllib
from pathlib import Path

import pytest

from healthtwin import cli
from healthtwin.dither import vrf
from healthtwin.proto import run, tamper
from healthtwin.protocol import packet_v2

ROOT = Path(__file__).resolve().parents[1]
DAYS = 8
IDS = ["forged_round", "round_of_the_day_before", "withheld_day", "edited_score", "small_order_key"]


@pytest.fixture(scope="module")
def packet_file(tmp_path_factory):
    res = run.run_in_process(audit_days=DAYS, kind="honest_coach", http=False)
    path = tmp_path_factory.mktemp("tamper") / "packet.json"
    res["packet"].write(path)
    return path, res


@pytest.fixture(scope="module")
def verdicts(packet_file):
    path, res = packet_file
    return tamper.check(path, expected_e=res["verdict"]["e_value"], workers=0)


def differences(a, b, where=""):
    if isinstance(a, dict) and isinstance(b, dict) and set(a) == set(b):
        return [d for k in a for d in differences(a[k], b[k], f"{where}.{k}" if where else k)]
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        return [d for k in range(len(a)) for d in differences(a[k], b[k], f"{where}[{k}]")]
    return [] if a == b and type(a) is type(b) else [where]


def test_the_definitions_load_and_name_the_five_copies():
    spec = tamper.load_spec()
    assert [c["id"] for c in spec["copy"]] == IDS and set(IDS) == set(tamper.ALTERATIONS)
    assert spec["meta"]["verifier"] == "healthtwin.protocol.packet_v2.verify"
    assert tamper.ask_the_verifier.__code__.co_names.count("verify") == 1


def test_the_module_holds_no_expected_rule_of_its_own():
    source = (ROOT / "src" / "healthtwin" / "proto" / "tamper.py").read_text(encoding="utf-8")
    import re
    assert not re.findall(r'"R\d+"', source)


@pytest.mark.parametrize("change,message", [
    (lambda t: t.replace('altered_day = "middle"', 'altered_day = "first"'), "altered_day must be 'middle'"),
    (lambda t: t.replace("copies = 5", "copies = 4"), "number of \\[\\[copy\\]\\] entries"),
    (lambda t: t.replace('id = "edited_score"', 'id = "edited_steps"'), "no alteration of that name"),
    (lambda t: t.replace('rules = ["R10"]', 'rules = []'), "rules that must refuse it"),
    (lambda t: t.replace("names_day = false\n", ""), "missing \\['names_day'\\]"),
])
def test_malformed_definitions_are_refused(tmp_path, change, message):
    text = change(tamper.SPEC.read_text(encoding="utf-8"))
    (tmp_path / "tamper.toml").write_text(text, encoding="utf-8")
    with pytest.raises(tamper.TamperError, match=message):
        tamper.load_spec(tmp_path / "tamper.toml")


def test_the_altered_day_is_the_middle_day_and_never_the_first():
    days = lambda n, first=28: {"days": [{"day": first + k} for k in range(n)]}
    assert tamper.altered_day(days(60)) == {"audit_day": 30, "index": 29, "day_number": 57}
    assert tamper.altered_day(days(DAYS)) == {"audit_day": 4, "index": 3, "day_number": 31}
    assert tamper.altered_day(days(730, 180))["audit_day"] == 365
    for n in (1, 2, 3):
        with pytest.raises(tamper.TamperError, match="no middle day"):
            tamper.altered_day(days(n))


def test_each_copy_changes_what_its_definition_says_and_nothing_else(packet_file, tmp_path):
    path, res = packet_file
    text = path.read_text()
    original = json.loads(text)
    A0 = res["params"].warmup_days
    made = {c["id"]: c for c in tamper.make_copies(text, tamper.load_spec(), tmp_path)}
    assert list(made) == ["unaltered"] + IDS
    assert (tmp_path / "unaltered.json").read_text() == text and made["unaltered"]["changes"] == []
    i, t = 3, A0 + 3
    expected = {"forged_round": [f"days[{i}].round_signature"],
                "round_of_the_day_before": [f"days[{i}].round", f"days[{i}].round_signature"],
                "withheld_day": [f"days[{i}].shared_received", f"days[{i}].shared_seq"],
                "edited_score": [f"outputs[{t}]"],
                "small_order_key": ["commitment", "vrf_public_key"]}
    for copy_id in IDS:
        doc = json.loads(made[copy_id]["path"].read_text())
        assert sorted(differences(original, doc)) == expected[copy_id], copy_id
        changes = made[copy_id]["changes"]
        assert sorted(c["field"] for c in changes) == expected[copy_id]
        assert all(c["before"] != c["after"] for c in changes)
    read = lambda copy_id: json.loads(made[copy_id]["path"].read_text())
    a, b = (bytes.fromhex(d["days"][i]["round_signature"]) for d in (original, read("forged_round")))
    assert len(a) == len(b) and sum(bin(x ^ y).count("1") for x, y in zip(a, b)) == 1 and a[20] ^ b[20] == 1
    day = read("round_of_the_day_before")["days"]
    assert (day[i]["round"], day[i]["round_signature"]) == (original["days"][i - 1]["round"], original["days"][i - 1]["round_signature"])
    assert (read("withheld_day")["days"][i]["shared_received"], read("withheld_day")["days"][i]["shared_seq"]) == (False, None)
    assert read("edited_score")["outputs"][t] == original["outputs"][t] + 1.0
    key = bytes.fromhex(read("small_order_key")["vrf_public_key"])
    assert key == vrf._encode(vrf.IDENTITY) and not vrf.validate_key(key)
    assert vrf.validate_key(bytes.fromhex(original["vrf_public_key"]))


def test_the_verifier_refuses_each_copy_under_the_rules_that_were_specified(verdicts, packet_file):
    _, res = packet_file
    spec = tamper.load_spec()
    assert verdicts["altered_day"] == {"audit_day": 4, "day_number": res["params"].warmup_days + 3, "rule": "floor(T / 2)"}
    assert [r["id"] for r in verdicts["copies"]] == IDS
    for row, c in zip(verdicts["copies"], spec["copy"]):
        assert row["refused"] and row["e_value"] == 0.0, row["id"]
        assert row["rules"] == row["expected_rules"] == c["rules"], row["id"]
        assert row["names_only_the_altered_day"] is (True if c["names_day"] else None), row["id"]
        assert row["as_specified"] is True, row["id"]
    assert "small order" in verdicts["copies"][4]["violations"][0]
    assert (verdicts["refused"], verdicts["refused_as_specified"], verdicts["of"]) == (5, 5, 5)
    u = verdicts["unaltered"]
    assert u["valid"] and u["violations"] == [] and u["e_value"] == res["verdict"]["e_value"]
    assert u["equals_healthtwin_verify"] is True and verdicts["unaltered_valid"] is True
    text = json.dumps(verdicts)
    assert "seconds" not in text and "_ms" not in text and str(Path.home()) not in text
    assert verdicts["definitions_sha256"] == hashlib.sha256(tamper.SPEC.read_bytes()).hexdigest()


def test_the_command_line_of_healthtwin_verify_refuses_a_copy_too(packet_file, tmp_path, capsys):
    path, _ = packet_file
    made = {c["id"]: c["path"] for c in tamper.make_copies(path.read_text(), tamper.load_spec(), tmp_path)}
    assert cli.main(["verify", str(made["withheld_day"])]) == 1
    out = capsys.readouterr().out
    assert "INVALID" in out and "R5 day 31: the shared field was not sent" in out and "R7 day 31" in out
    assert cli.main(["verify", str(made["unaltered"])]) == 0


def test_a_copy_that_is_not_refused_as_specified_is_reported_as_such():
    copy = {"rules": ["R5", "R7"], "names_day": True}
    refused = lambda *violations: {"valid": False, "e_value": 0.0, "violations": list(violations)}
    good = tamper.judge(copy, refused("R5 day 31: a", "R7 day 31: b"), 31)
    assert good["as_specified"] and good["rules"] == ["R5", "R7"] and good["names_only_the_altered_day"]
    accepted = tamper.judge(copy, {"valid": True, "e_value": 0.4, "violations": []}, 31)
    assert not accepted["refused"] and not accepted["as_specified"]
    for said in (refused("R5 day 31: a"),
                 refused("R5 day 31: a", "R7 day 31: b", "R11 day 31: c"),
                 refused("R5 day 31: a", "R7 day 32: b"),
                 refused("R5 day 311: a", "R7 day 311: b")):
        verdict = tamper.judge(copy, said, 31)
        assert verdict["refused"] and not verdict["as_specified"], said
    key = {"rules": ["R8"], "names_day": False, "message": "small order"}
    assert tamper.judge(key, refused("R8 the VRF public key is not valid (not a point, or of small order)"), 31)["as_specified"]
    assert not tamper.judge(key, refused("R8 the public key and design do not match the commitment"), 31)["as_specified"]
    assert tamper.judge({"rules": ["R11", "R2", "R7"], "names_day": True},
                        refused("R7 day 5: a", "R2 day 5: b", "R11 day 5: c", "R7 day 5: d"), 5)["rules"] == ["R2", "R7", "R11"]


def test_an_unaltered_copy_with_another_e_value_does_not_count_as_valid(packet_file):
    path, res = packet_file
    doc = tamper.check(path, expected_e=res["verdict"]["e_value"] * 2, workers=0)
    assert doc["unaltered"]["valid"] and doc["unaltered"]["equals_healthtwin_verify"] is False
    assert doc["unaltered_valid"] is False and doc["refused_as_specified"] == 5


def test_nothing_is_left_on_disk_and_the_packet_is_untouched(packet_file, tmp_path, monkeypatch):
    path, res = packet_file
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    import tempfile
    monkeypatch.setattr(tempfile, "tempdir", None)
    out = tmp_path / "out"
    out.mkdir()
    committed = {p: p.stat().st_mtime_ns for p in (ROOT / "results" / "proto").iterdir()}
    assert tamper.main(["--packet", str(path), "--out", str(out / "tamper.json"), "--workers", "0"]) == 0
    assert [p.name for p in out.iterdir()] == ["tamper.json"]
    assert [p.name for p in tmp_path.iterdir()] == ["out"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == before
    assert {p: p.stat().st_mtime_ns for p in (ROOT / "results" / "proto").iterdir()} == committed
    doc = json.loads((out / "tamper.json").read_text())
    assert doc["packet_sha256"] == before and doc["unaltered"]["equals_healthtwin_verify"] is None
    assert doc["refused_as_specified"] == 5 and doc["unaltered_valid"] is True


def test_the_verdicts_do_not_depend_on_the_number_of_processes(packet_file, verdicts):
    path, res = packet_file
    assert tamper.check(path, expected_e=res["verdict"]["e_value"], workers=3) == verdicts


def test_the_lines_for_the_terminal(verdicts):
    lines = tamper.lines(verdicts)
    assert lines[0] == "altered day: audit day 4 of 8 (day 31 in the packet)"
    assert lines[2] == ("  2. The round of the day before used again: refused, R2, R7, R11; expected R2, R7, R11: "
                        "as specified")
    assert lines[-2].startswith("  unaltered copy: valid, public e-value ") and lines[-2].endswith("the e-value of healthtwin verify")
    assert lines[-1] == "5 of 5 altered copies refused as specified"
    spoiled = json.loads(json.dumps(verdicts))
    spoiled["copies"][0].update(refused=False, as_specified=False)
    assert "ACCEPTED" in tamper.lines(spoiled)[1] and "NOT as specified" in tamper.lines(spoiled)[1]


def test_the_claim_reads_the_two_numbers_of_the_verdicts(verdicts, tmp_path):
    from healthtwin import claims as cl
    (tmp_path / "proto").mkdir()
    (tmp_path / "proto" / "tamper.json").write_text(json.dumps(verdicts))
    cf = cl.load()
    result = [r for r in cl.evaluate(cf, cl.Results(tmp_path), "reproduce") if r.claim.id == "altered_packet"][0]
    assert result.met is True and cl.verdict(cf, result) == "Target met"
    assert cl.headline_text(result) == "5 of 5 altered copies refused as specified"
    assert [cl.value_text(c) for c in result.checks] == ["5", "valid"]
    assert [cl.bound_text(c, cf.alpha) for c in result.checks] == ["equal to 5", "must be valid"]
    with open(tamper.SPEC, "rb") as f:
        assert tomllib.load(f)["meta"]["copies"] == verdicts["of"]


def test_the_committed_verdicts_belong_to_the_committed_packet_and_definitions():
    folder = ROOT / "results" / "proto"
    doc = json.loads((folder / "tamper.json").read_text())
    assert doc["packet_sha256"] == hashlib.sha256((folder / "packet.json").read_bytes()).hexdigest()
    assert doc["definitions_sha256"] == hashlib.sha256(tamper.SPEC.read_bytes()).hexdigest()
    assert doc["altered_day"] == {"audit_day": 30, "day_number": 57, "rule": "floor(T / 2)"} and doc["audit_days"] == 60
    spec = tamper.load_spec()
    assert [(r["id"], r["expected_rules"]) for r in doc["copies"]] == [(c["id"], c["rules"]) for c in spec["copy"]]
    for row, c in zip(doc["copies"], spec["copy"]):
        again = tamper.judge(c, {"valid": not row["refused"], "e_value": row["e_value"], "violations": row["violations"]}, 57)
        assert {k: row[k] for k in again} == again
    assert doc["refused_as_specified"] == sum(r["as_specified"] for r in doc["copies"]) and doc["of"] == 5
    verdict = json.loads((folder / "verify.json").read_text())
    assert doc["unaltered"]["e_value"] == verdict["e_value"] and doc["unaltered_valid"] is (
        doc["unaltered"]["valid"] and doc["unaltered"]["equals_healthtwin_verify"])
    assert verdict["checked"]["beacon_rounds"] == {"verified": 60, "of": 60}
    assert verdict["checked"]["vrf_proofs"] == {"verified": 60, "of": 60}


@pytest.mark.slow
def test_the_committed_verdicts_are_what_the_check_gives_for_the_committed_packet():
    folder = ROOT / "results" / "proto"
    packet = packet_v2.read_any(folder / "packet.json")
    verdict = packet_v2.verdict_doc(packet, packet_v2.verify(packet))
    assert verdict == json.loads((folder / "verify.json").read_text())
    assert tamper.check(folder / "packet.json", expected_e=verdict["e_value"]) == json.loads((folder / "tamper.json").read_text())
