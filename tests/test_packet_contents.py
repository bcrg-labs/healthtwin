import copy
import inspect
import json
from pathlib import Path

import numpy as np
import pytest

from healthtwin.proto import contents, run, twin as twin_mod
from healthtwin.protocol import packet_v2, rules

ROOT = Path(__file__).resolve().parents[1]
DAYS = 8


@pytest.fixture(scope="module")
def audit():
    res = run.run_in_process(audit_days=DAYS, kind="cheat_same", http=False)
    return json.loads(res["packet"].to_json()), res["record"], res


def test_the_list_of_what_is_in_the_packet_names_every_field_once():
    listed = [f for _, fields in contents.IN_THE_PACKET for f in fields]
    assert sorted(listed) == sorted(packet_v2.PACKET_FIELDS) and len(set(listed)) == len(listed)
    assert [name for _, name in contents.NOT_IN_THE_PACKET] == ["true_heart_rate", "sent_heart_rate", "nudge"]
    line = [text for text, fields in contents.IN_THE_PACKET if "matched_unit_var" in fields]
    assert len(line) == 1 and "comes from the heart rate" in line[0]
    assert packet_v2.FIELDS_DERIVED_FROM_U == ("matched_unit_var",)


def test_the_record_is_the_twins_and_says_where_it_belongs(audit):
    packet, record, res = audit
    twin = res["twin"]
    assert record["note"] == twin_mod.RECORD_NOTE and "stays on the person's device" in record["note"]
    assert "only because this person is synthetic" in record["note"] and record["person"] == "synthetic"
    assert twin_mod.RECORD_FILE == contents.RECORD_FILE == "on_device_record.json"
    n, A0 = res["params"].n_days, res["params"].warmup_days
    assert (record["days"], record["warmup_days"], record["audit_days"]) == (n, A0, DAYS)
    assert np.array_equal(record["true_heart_rate"], twin.U[0]) and np.array_equal(record["sent_heart_rate"], twin.Up[0])
    assert np.array_equal(record["nudge"], (twin.Up - twin.U)[0]) and np.array_equal(record["score"], twin.y)
    assert not any(record["nudge"][:A0]) and any(record["nudge"][A0:])
    assert np.array_equal(record["log_e_public"], twin.audit.log_e_public()[0]) and len(record["log_e_public"]) == DAYS
    assert json.loads(json.dumps(record)) == record


def test_the_packet_holds_none_of_the_three_series_of_the_record(audit):
    packet, record, _ = audit
    doc = contents.check(packet, record)
    assert doc["absent"] == {"true_heart_rate": True, "sent_heart_rate": True, "nudge": True}
    assert doc["found"] == [] and doc["nothing_of_the_record_is_in_the_packet"] is True
    assert doc["every_field_is_listed_once"] is True
    assert doc["derived_from_the_heart_rate"] == ["matched_unit_var"] and doc["committed_filter_value"] == packet["matched_unit_var"]
    places = dict(contents.numeric_series(packet))
    assert {"declared.steps", "declared.sleep", "public.weekend", "public.season", "public.sseason", "public.weather",
            "outputs", "days[].round", "days[].day", "params.public_lambdas"} <= set(places)
    assert doc["series_of_numbers_in_the_packet"] == len(places) >= 10
    assert places["outputs"] == record["score"]


@pytest.mark.parametrize("name", ["true_heart_rate", "sent_heart_rate", "nudge"])
@pytest.mark.parametrize("part", ["every day", "the audit days", "the warm-up days"])
def test_a_series_of_the_record_that_is_put_into_a_packet_is_found(audit, name, part):
    packet, record, res = audit
    A0 = res["params"].warmup_days
    values = {"every day": record[name], "the audit days": record[name][A0:A0 + DAYS],
              "the warm-up days": record[name][:A0]}[part]
    for place in ("top", "nested", "column"):
        doc = copy.deepcopy(packet)
        if place == "top":
            doc["extra"] = list(values)
        elif place == "nested":
            doc["public"]["extra"] = list(values)
        elif len(values) == DAYS:
            for row, v in zip(doc["days"], values):
                row["extra"] = v
        else:
            continue
        found = contents.check(doc, record)
        assert found["absent"][name] is False and not found["nothing_of_the_record_is_in_the_packet"]
        assert {"series": name, "part": part} in [{k: f[k] for k in ("series", "part")} for f in found["found"]]
        assert found["every_field_is_listed_once"] is (place != "top")


def test_the_verifier_is_never_given_the_record():
    assert list(inspect.signature(packet_v2.verify).parameters) == ["packet", "timings"]
    assert list(inspect.signature(rules.examine_packet_v2).parameters) == ["packet", "timings"]
    for module in (packet_v2, rules):
        source = inspect.getsource(module)
        assert "on_device_record" not in source and "true_heart_rate" not in source and "sent_heart_rate" not in source
    assert "on_device_record" not in json.dumps(packet_v2.PACKET_FIELDS + packet_v2.DAY_FIELDS)


def test_the_command_writes_the_check(audit, tmp_path, capsys):
    packet, record, res = audit
    res["packet"].write(tmp_path / "packet.json")
    (tmp_path / contents.RECORD_FILE).write_text(json.dumps(record))
    assert contents.main(["--run", str(tmp_path), "--out", str(tmp_path / "contents.json")]) == 0
    assert json.loads((tmp_path / "contents.json").read_text()) == contents.check(packet, record)
    out = capsys.readouterr().out
    assert "none of them is the true heart rate, the heart rate that was sent or the nudge" in out


def test_the_committed_packet_holds_nothing_of_the_committed_record():
    folder = ROOT / "results" / "proto"
    packet = json.loads((folder / "packet.json").read_text())
    record = json.loads((folder / contents.RECORD_FILE).read_text())
    doc = contents.check(packet, record)
    assert doc == json.loads((folder / "contents.json").read_text())
    assert doc["nothing_of_the_record_is_in_the_packet"] and doc["every_field_is_listed_once"]
    assert record["note"] == twin_mod.RECORD_NOTE and record["person"] == "synthetic"
    A0, T = packet["params"]["warmup_days"], packet["params"]["audit_days"]
    assert (record["warmup_days"], record["audit_days"], record["days"]) == (A0, T, len(packet["outputs"])) == (28, 60, 88)
    assert record["score"] == packet["outputs"]
    verdict = json.loads((folder / "verify.json").read_text())
    assert record["log_e_public"] == verdict["log_e_public"] and len(verdict["log_e_public"]) == T
    assert np.exp(verdict["log_e_public"][-1]) == pytest.approx(verdict["e_value"], rel=1e-15)
    true, sent, nudge = (np.array(record[k]) for k in ("true_heart_rate", "sent_heart_rate", "nudge"))
    assert np.array_equal(sent - true, nudge) and np.array_equal(nudge, np.rint(nudge)) and np.abs(nudge).max() <= 3
    assert not nudge[:A0].any() and nudge[A0:].any()
