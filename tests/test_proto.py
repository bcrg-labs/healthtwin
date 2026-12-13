import json
import math
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from healthtwin import cli
from healthtwin.dither import laws, vrf, vrf_stream
from healthtwin.gen import services, streams
from healthtwin.proto import auditor as auditor_mod, equality, run, service as service_mod, twin as twin_mod
from healthtwin.proto.wire import Clock, DirectTransport, HttpTransport, ProtocolError, Schedule, Stopwatch, serve
from healthtwin.protocol import drand, packet as packet_v1, packet_v2, receipts as rc, rules
from healthtwin.protocol.commit import commitment_to_public_key
from healthtwin.protocol.registry import registry_mean_e
from healthtwin.protocol.rules import check_packet_v2
from healthtwin.simulate import World, run_audit

DAYS = 40


@pytest.fixture(scope="module")
def audit():
    return run.run_in_process(audit_days=DAYS, kind="cheat_same", http=True)


@pytest.fixture(scope="module")
def short():
    return run.run_in_process(audit_days=8, kind="honest_coach", http=False)


def damaged(res, change) -> packet_v2.EvidencePacketV2:
    doc = json.loads(res["packet"].to_json())
    change(doc)
    return packet_v2.EvidencePacketV2.from_json(json.dumps(doc))


def broken_rules(packet) -> set[str]:
    return {v.split()[0] for v in check_packet_v2(packet).violations}


def test_twin_auditor_and_verify_agree_bit_for_bit(audit, tmp_path, capsys):
    verdict, own, packet = audit["verdict"], audit["own_audit"], audit["packet"]
    assert verdict["valid"] is True and verdict["violations"] == []
    again = packet_v2.verify(packet)
    assert again.valid and again.e_value == verdict["e_value"] == own["public_e"]
    assert len(again.log_e_path) == DAYS
    assert own["private_window_days"] == 35 and own["private_e"] > 0
    assert 0 < own["rms_dither_bpm"] < 1.5 and own["largest_change_bpm"] <= 3
    path = tmp_path / "packet.json"
    packet.write(path)
    assert cli.main(["verify", str(path), "--json", str(tmp_path / "verify.json")]) == 0
    out = capsys.readouterr().out
    assert out.startswith("Prototype. The cryptography here has not been independently audited.")
    assert "version 2" in out and "rules of validity (R1 to R8, R10, R11): all hold" in out and "WARNING" not in out
    assert isinstance(packet_v2.read_any(path), packet_v2.EvidencePacketV2)
    lines = {line.split()[0]: line for line in out.splitlines() if line.startswith("  R")}
    assert list(lines) == [f"R{k}" for k in range(1, 12)]
    assert all(" holds " in lines[f"R{k}"] for k in (1, 2, 3, 4, 5, 6, 7, 8, 10, 11))
    assert "duty: no breach recorded" in lines["R9"] and " holds " not in lines["R9"]
    assert f"verified: {DAYS} of {DAYS} beacon rounds, {DAYS} of {DAYS} VRF proofs, {2 * DAYS + 1} of {2 * DAYS + 1} signatures" in out
    doc = json.loads((tmp_path / "verify.json").read_text())
    assert doc == packet_v2.verdict_doc(packet, again) and "ms" not in json.dumps(doc)
    assert doc["valid"] is True and doc["e_value"] == verdict["e_value"] and doc["examined_to_the_end"] is True
    assert doc["rules_of_validity"] == {"hold": 10, "of": 10}
    assert [r["rule"] for r in doc["rules"] if r["kind"] == "duty"] == ["R9"]
    assert doc["checked"] == {"beacon_rounds": {"verified": DAYS, "of": DAYS}, "vrf_proofs": {"verified": DAYS, "of": DAYS},
                              "signatures": {"verified": 2 * DAYS + 1, "of": 2 * DAYS + 1}}


def test_every_day_went_through_the_four_steps_in_order(audit):
    packet, twin, schedule = audit["packet"], audit["twin"], audit["schedule"]
    A0 = audit["params"].warmup_days
    assert [r["day"] for r in packet.days] == list(range(A0, A0 + DAYS))
    cache = drand.DrandCache.load()
    last = packet.registration["seq"]
    for k, r in enumerate(packet.days):
        assert r["round"] == schedule.round_of(k + 1) == cache.round_numbers[k + 1]
        assert bytes.fromhex(r["round_signature"]) == cache.signature(r["round"])
        assert last < r["declared_seq"] < r["receipt_seq"] < r["beacon_seq"] < r["shared_seq"] < r["output_seq"]
        last = r["output_seq"]
        assert len(bytes.fromhex(r["proof"])) == vrf.PROOF_BYTES and r["shared_received"] is True
    assert last < packet.close_seq and packet.proofs_released_on_day is None
    assert packet.registration["before_round"] == schedule.round_of(0) < packet.days[0]["round"]
    steps = audit["timings"]
    for name in ("1 declared data and signed receipt", "3 trace: VRF proof", "3 trace: dither",
                 "4 shared field, score and cut-off statement", "whole day"):
        assert steps[name]["n"] == DAYS and steps[name]["median_ms"] > 0
    for name in ("2 beacon: get the round", "2 beacon: verify the BLS signature"):
        assert steps[name]["n"] == DAYS + 1
    assert set(audit["verdict"]["timings_ms"]) == {"signatures_ms", "beacon_rounds_ms", "vrf_proofs_ms", "e_process_ms", "total_ms"}


def test_the_dither_sent_day_by_day_is_the_two_layer_dither(audit):
    twin, p = audit["twin"], audit["params"]
    A0 = p.warmup_days
    shift = (twin.Up - twin.U)[0]
    assert not shift[:A0].any() and shift[A0:].any() and np.abs(shift).max() <= p.clip_bpm
    assert np.array_equal(shift, np.rint(shift))
    rounds = [r["round"] for r in audit["packet"].days]
    beacons = [drand.randomness(bytes.fromhex(r["round_signature"])) for r in audit["packet"].days]
    contexts = [vrf_stream.drand_context(drand.QUICKNET.chain_hash, n) for n in rounds]
    eta = vrf_stream.innovations_from_proofs(twin.public_key, beacons, [bytes.fromhex(r["proof"]) for r in audit["packet"].days], contexts)
    assert eta is not None and np.all(np.isfinite(eta[0])) and np.all(np.isfinite(eta[1]))
    white_only = np.sqrt(0.25) * eta[0]
    assert np.corrcoef(white_only, shift[A0:A0 + DAYS])[0, 1] > 0.3


@pytest.mark.parametrize("kind", ["honest_coach", "honest_insurer", "cheat_same", "cheat_lag1", "cheat_mean28", "cheat_insurer"])
def test_the_service_scores_day_by_day_as_the_simulated_service_does_in_one_piece(kind):
    p = twin_mod.prototype_params(30, seed=5, population="reference")
    d, _ = twin_mod.simulated_person(p)
    A0, n = p.warmup_days, p.n_days
    Up = d["U"].copy()
    Up[0, A0:] += np.random.default_rng(1).integers(-2, 3, size=n - A0)
    core = service_mod.ServiceCore(kind, Schedule(1000, 10), A0, n, noise_seed=4, scale_from=p.scale_from_day)
    link = DirectTransport(core)
    names = twin_mod.DECLARED + twin_mod.PUBLIC
    warm = link.call("warmup", {**{k: [float(v) for v in d[k][0, :A0]] for k in names},
                                "shared_hr": [float(v) for v in Up[0, :A0]]})
    online = list(warm["outputs"])
    for t in range(A0, n):
        receipt = link.call("declare", {"day": t, **{k: float(d[k][0, t]) for k in names}})
        assert receipt["round"] == 1000 + 10 * (t - A0 + 1)
        out = link.call("share", {"day": t, "shared_hr": float(Up[0, t])})
        assert rc.verify_signature(core.key.public_bytes, rc.cutoff_message_v2(t, receipt["round"], out["y"], True),
                                   bytes.fromhex(out["cutoff_sig"]))
        online.append(out["y"])
    mU, _ = streams.warmup_stats(d["U"], A0)
    batch = services.service(kind, d, Up, np.random.default_rng(4), mU, A0, rho2=0.5, scale_from=p.scale_from_day)
    assert np.array_equal(np.array(online), batch[0])


def test_the_service_refuses_a_receipt_for_a_published_round_and_messages_out_of_turn():
    p = twin_mod.prototype_params(10, seed=5, population="reference")
    d, _ = twin_mod.simulated_person(p)
    A0 = p.warmup_days
    core = service_mod.ServiceCore("honest_coach", Schedule(1000, 10), A0, p.n_days)
    server = serve(core)
    import threading
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        link = HttpTransport(f"http://127.0.0.1:{server.server_address[1]}")
        names = twin_mod.DECLARED + twin_mod.PUBLIC
        day = lambda t: {"day": t, **{k: float(d[k][0, t]) for k in names}}
        with pytest.raises(ProtocolError, match="not expected now"):
            link.call("declare", day(A0))
        link.call("warmup", {**{k: [float(v) for v in d[k][0, :A0]] for k in names},
                             "shared_hr": [float(v) for v in d["U"][0, :A0]]})
        with pytest.raises(ProtocolError, match="already received"):
            link.call("warmup", {})
        with pytest.raises(ProtocolError, match="not expected now"):
            link.call("share", {"day": A0, "shared_hr": 60.0})
        with pytest.raises(ProtocolError, match="not expected now"):
            link.call("declare", day(A0 + 1))
        link.call("declare", day(A0))
        with pytest.raises(ProtocolError, match="not expected now"):
            link.call("declare", day(A0))
        link.call("share", {"day": A0, "shared_hr": 60.0})
        core.clock.saw(1000 + 10 * 2)
        with pytest.raises(ProtocolError, match="already published: no receipt"):
            link.call("declare", day(A0 + 1))
        with pytest.raises(ProtocolError, match="unknown request"):
            link.call("keys")
    finally:
        server.shutdown()
        server.server_close()


def test_clocks_and_schedule():
    s = Schedule(500, 28800)
    assert (s.round_of(0), s.round_of(3)) == (500, 500 + 3 * 28800) and Schedule.from_json(s.to_json()) == s
    with pytest.raises(ValueError):
        s.round_of(-1)
    logical = Clock("logical")
    assert logical.is_future(1) and logical.next_unpublished() == 1
    logical.saw(700); logical.saw(600)
    assert not logical.is_future(700) and logical.is_future(701) and logical.next_unpublished() == 701
    wall = Clock("wall")
    now = wall.chain.round_at(__import__("time").time())
    assert not wall.is_future(now) and wall.is_future(now + 5) and now < wall.next_unpublished() <= now + 2
    with pytest.raises(ValueError):
        Clock("sundial")
    watch = Stopwatch()
    for ms in (1.0, 2.0, 3.0):
        watch.add("step", ms)
    assert watch.summary()["step"] == {"n": 3, "median_ms": 2.0, "p95_ms": 3.0, "total_ms": 6.0}


def experiment_code(res):
    return equality.experiment_code(res["params"], res["schedule"], res["kind"])


def assert_prototype_equals_experiment_code(res, windows):
    des, y, audit = experiment_code(res)
    twin, own = res["twin"], res["own_audit"]
    assert np.array_equal(twin.Up, des.Up)
    assert np.array_equal(twin.y, y[0])
    public = audit.log_e_public()[0]
    assert np.array_equal(packet_v2.verify(res["packet"]).log_e_path, public)
    assert res["verdict"]["e_value"] == own["public_e"] == math.exp(float(public[-1]))
    private = audit.log_e_private()
    assert sorted(private) == sorted(windows) == sorted(int(k) for k in own["private_e_by_window"])
    for K in windows:
        assert np.array_equal(twin.audit.log_e_private()[K], private[K])
        assert own["private_e_by_window"][str(K)] == math.exp(float(private[K][0, -1]))
    first, twin_first = audit.first_alarms(), twin.audit.first_alarms()
    assert set(first) == set(twin_first) and all(np.array_equal(first[k], twin_first[k]) for k in first)
    return audit


def test_the_http_prototype_gives_the_e_values_of_the_experiment_code_bit_for_bit(audit):
    assert_prototype_equals_experiment_code(audit, windows=[35])
    assert (audit["params"].warmup_days, audit["params"].pad_days, audit["params"].private_windows) == (28, 0, (35,))


def test_the_constants_of_the_experiments_can_be_used_and_padding_days_stay_out_of_the_packet():
    res = run.run_in_process(audit_days=10, kind="cheat_same", http=False, constants="experiment")
    p = res["params"]
    ref = twin_mod.prototype_params(10, 1, constants="experiment")
    assert (p.warmup_days, p.pad_days, p.private_windows, p.private_primary_window, p.matched_ar_order, p.fit_start) == (
        180, 8, (35, 120), 120, 3, 40) == (ref.warmup_days, ref.pad_days, ref.private_windows,
                                           ref.private_primary_window, ref.matched_ar_order, ref.fit_start)
    assert len(res["packet"].days) == 10 and len(res["twin"].days) == 18
    assert len(res["packet"].outputs) == p.n_days == 198 and res["verdict"]["valid"]
    assert_prototype_equals_experiment_code(res, windows=[])
    with pytest.raises(ValueError, match="unknown constants"):
        twin_mod.prototype_params(10, 1, constants="long")


@pytest.mark.slow
def test_http_prototype_with_the_constants_of_the_experiments_over_two_years():
    res = run.run_in_process(audit_days=730, kind="cheat_same", http=True, constants="experiment")
    assert res["verdict"]["valid"] is True
    audit = assert_prototype_equals_experiment_code(res, windows=[35, 120])
    assert res["own_audit"]["private_window_days"] == 120
    assert audit.log_e_private()[120].shape == (1, 730)


@pytest.mark.parametrize("design,budget", [("white", 0.5), ("matched", 1.0)])
def test_the_other_dither_designs_run_end_to_end_too(design, budget):
    res = run.run_in_process(audit_days=8, kind="cheat_same", http=False, design=design, budget=budget)
    assert res["verdict"]["valid"] is True
    assert packet_v2.verify(res["packet"]).e_value == res["verdict"]["e_value"] == res["own_audit"]["public_e"]
    assert (res["packet"].matched_unit_var is None) == (design == "white")
    assert (res["packet"].design, res["packet"].budget) == (design, budget)


def test_the_packet_holds_nothing_derived_from_the_field_but_the_committed_filter_value(audit):
    packet, twin = audit["packet"], audit["twin"]
    doc = json.loads(packet.to_json())
    assert set(doc) == set(packet_v2.PACKET_FIELDS) and packet_v2.FIELDS_DERIVED_FROM_U == ("matched_unit_var",)
    assert all(set(r) == set(packet_v2.DAY_FIELDS) for r in doc["days"])
    assert set(doc["registration"]) == set(packet_v2.REGISTRATION_FIELDS)
    assert set(doc["declared"]) == {"steps", "sleep"} and set(doc["public"]) == {"weekend", "season", "sseason", "weather"}
    secret_series = [twin.U[0], twin.Up[0], (twin.Up - twin.U)[0], twin.d["rhr"][0]]
    for series in list(doc["declared"].values()) + list(doc["public"].values()) + [doc["outputs"]]:
        for secret in secret_series:
            assert not np.array_equal(np.asarray(series), secret)
    text = packet.to_json()
    assert twin.sk.hex() not in text and "secret" not in text and "shared_hr" not in text
    x, _, prefix = vrf._expand(twin.sk)
    assert x.to_bytes(32, "little").hex() not in text and prefix.hex() not in text
    assert doc["label"] == packet_v2.LABEL and doc["version"] == 2
    assert bytes.fromhex(doc["commitment"]) == commitment_to_public_key(
        twin.public_key, "twolayer", 0.5, doc["matched_unit_var"])
    assert doc["matched_unit_var"] == twin.unit_var >= 1.0


def test_packet_text_is_strict_and_version_1_packets_still_load(audit, audit_world, tmp_path):
    packet = audit["packet"]
    assert packet_v2.EvidencePacketV2.from_json(packet.to_json()).to_json() == packet.to_json()
    doc = json.loads(packet.to_json())
    with pytest.raises(ValueError, match="unknown fields"):
        packet_v2.EvidencePacketV2.from_json(json.dumps(dict(doc, heart_rate=[60])))
    del doc["chain_hash"]
    with pytest.raises(ValueError, match="missing fields"):
        packet_v2.EvidencePacketV2.from_json(json.dumps(doc))
    world, des = audit_world
    y = services.service("honest_coach", world.d, des.Up, np.random.default_rng(1), world.mU, world.params.warmup_days)
    old = packet_v1.packet_for_person(world, 0, des, y, rc.ServiceKey.from_seed(b"s"), bytes(32))
    old.write(tmp_path / "v1.json")
    assert isinstance(packet_v2.read_any(tmp_path / "v1.json"), packet_v1.EvidencePacket)
    assert cli.main(["verify", str(tmp_path / "v1.json")]) == 0


def test_the_untouched_short_packet_is_valid(short):
    assert short["verdict"]["valid"] and check_packet_v2(short["packet"]).valid
    assert packet_v2.verify(short["packet"]).e_value == short["verdict"]["e_value"] == short["own_audit"]["public_e"]
    assert short["own_audit"]["private_e"] is None


def test_a_damaged_beacon_signature_voids_the_packet(short):
    def change(doc):
        sig = bytearray(bytes.fromhex(doc["days"][2]["round_signature"])); sig[20] ^= 1
        doc["days"][2]["round_signature"] = sig.hex()
    packet = damaged(short, change)
    assert broken_rules(packet) == {"R10"}
    res = packet_v2.verify(packet)
    assert not res.valid and res.e_value == 0.0 and not res.alarm

    def other_round(doc):
        doc["days"][2]["round"] += 1
    assert {"R7", "R10"} <= broken_rules(damaged(short, other_round))
    assert broken_rules(damaged(short, lambda doc: doc.update(chain_hash="00" * 32))) == {"R10"}


def test_a_changed_or_borrowed_proof_voids_the_packet(short):
    def flip(doc):
        proof = bytearray(bytes.fromhex(doc["days"][1]["proof"])); proof[40] ^= 1
        doc["days"][1]["proof"] = proof.hex()
    assert broken_rules(damaged(short, flip)) == {"R11"}

    def borrow(doc):
        doc["days"][4]["proof"] = doc["days"][3]["proof"]
    assert broken_rules(damaged(short, borrow)) == {"R11"}
    assert broken_rules(damaged(short, lambda doc: doc["days"][0].update(proof=None))) == {"R11"}


def test_a_receipt_binds_the_round_and_the_declared_data(short):
    def swap_rounds(doc):
        a, b = doc["days"][2], doc["days"][3]
        for key in ("round", "round_signature"):
            a[key], b[key] = b[key], a[key]
    broken = broken_rules(damaged(short, swap_rounds))
    assert {"R2", "R7", "R11"} <= broken and "R10" not in broken
    A0 = short["params"].warmup_days

    def edit_steps(doc):
        doc["declared"]["steps"][A0 + 3] += 500.0
    assert broken_rules(damaged(short, edit_steps)) == {"R7"}

    def edit_output(doc):
        doc["outputs"][A0 + 5] += 0.25
    assert broken_rules(damaged(short, edit_output)) == {"R7"}
    assert broken_rules(damaged(short, lambda doc: doc["days"][6].update(cutoff_sig=None))) == {"R4"}


def test_a_missing_day_voids_the_packet(short):
    assert broken_rules(damaged(short, lambda doc: doc["days"].pop())) == {"R7"}
    assert broken_rules(damaged(short, lambda doc: doc["days"].pop(3))) == {"R7"}

    def not_sent(doc):
        doc["days"][3].update(shared_received=False, shared_seq=None)
    assert "R5" in broken_rules(damaged(short, not_sent))

    def out_of_order(doc):
        doc["days"][1], doc["days"][2] = doc["days"][2], doc["days"][1]
    assert broken_rules(damaged(short, out_of_order)) == {"R5"}


def test_the_commitment_must_be_registered_first_and_must_open(short):
    def late(doc):
        doc["registration"]["before_round"] = doc["days"][0]["round"] + 1
    assert broken_rules(damaged(short, late)) == {"R1"}
    assert "R1" in broken_rules(damaged(short, lambda doc: doc["registration"].update(seq=10 ** 6)))
    assert broken_rules(damaged(short, lambda doc: doc.update(budget=1.0))) == {"R8"}
    assert broken_rules(damaged(short, lambda doc: doc.update(matched_unit_var=doc["matched_unit_var"] * 1.01))) == {"R8"}
    assert broken_rules(damaged(short, lambda doc: doc.update(design="spike"))) == {"R8"}
    other = vrf.public_key(bytes(32))
    assert {"R8", "R11"} <= broken_rules(damaged(short, lambda doc: doc.update(vrf_public_key=other.hex())))


def test_a_public_key_of_small_order_is_refused_even_with_a_matching_commitment(short):
    identity = vrf._encode(vrf.IDENTITY)

    def swap_key(doc):
        doc["vrf_public_key"] = identity.hex()
        doc["commitment"] = commitment_to_public_key(identity, doc["design"], doc["budget"], doc["matched_unit_var"]).hex()
    report = check_packet_v2(damaged(short, swap_key))
    assert report.broken("R8") and "small order" in report.violations[0]


def test_proofs_released_before_the_close_give_a_warning_and_leave_the_packet_valid(short, tmp_path, capsys):
    A0 = short["params"].warmup_days
    early = run.run_in_process(audit_days=8, kind="honest_coach", http=False, release_proofs_on_day=A0 + 3)
    packet = early["packet"]
    assert packet.proofs_released_on_day == A0 + 3 and short["packet"].proofs_released_on_day is None
    report = check_packet_v2(packet)
    assert report.valid and report.violations == [] and len(report.warnings) == 1
    warning = report.warnings[0]
    assert warning == ("R9 the proofs were released on audit day 3, before the audit was closed. An alarm is valid. "
                       "The absence of an alarm does not show that the values of audit day 3 and earlier were not "
                       "used after day 3.")
    verdict = early["verdict"]
    assert verdict["valid"] is True and verdict["violations"] == [] and verdict["warnings"] == [warning]
    assert verdict["e_value"] == early["own_audit"]["public_e"] == short["verdict"]["e_value"] > 0
    res = packet_v2.verify(packet)
    assert res.valid and res.warnings == [warning] and res.e_value == verdict["e_value"]
    assert np.array_equal(res.log_e_path, packet_v2.verify(short["packet"]).log_e_path)
    assert registry_mean_e([res.e_value]) == res.e_value and registry_mean_e([res.e_value, None]) == res.e_value / 2
    path = tmp_path / "early.json"
    packet.write(path)
    assert cli.main(["verify", str(path)]) == 0
    out = capsys.readouterr().out
    assert f"WARNING: {warning}" in out and "INVALID" not in out and "rules of validity" in out
    assert check_packet_v2(short["packet"]).warnings == [] and short["verdict"]["warnings"] == []


def test_an_alarm_survives_the_early_release_of_the_proofs(audit):
    A0 = audit["params"].warmup_days
    released = damaged(audit, lambda doc: doc.update(proofs_released_on_day=A0 + 20))
    res, plain = packet_v2.verify(released), packet_v2.verify(audit["packet"])
    assert res.valid and res.e_value == plain.e_value and res.first_alarm == plain.first_alarm
    assert len(res.warnings) == 1 and "audit day 20" in res.warnings[0] and plain.warnings == []


def test_what_voids_a_packet_and_what_only_warns(short):
    A0, T = short["params"].warmup_days, short["params"].audit_days
    assert broken_rules(damaged(short, lambda doc: doc.update(close_seq=None))) == {"R6"}
    for bad_day in (A0 - 1, A0 + T, -1, "3", 2.5, True):
        report = check_packet_v2(damaged(short, lambda doc: doc.update(proofs_released_on_day=bad_day)))
        assert report.broken("R7") and report.warnings == [], bad_day
    for day in (A0, A0 + T - 1):
        report = check_packet_v2(damaged(short, lambda doc: doc.update(proofs_released_on_day=day)))
        assert report.valid and len(report.warnings) == 1 and report.warnings[0].startswith("R9 ")
    def both(doc):
        doc.update(proofs_released_on_day=A0 + 2)
        doc["outputs"][A0 + 5] += 0.25
    res = packet_v2.verify(damaged(short, both))
    assert not res.valid and res.e_value == 0.0 and res.warnings == []


def test_the_rule_table_says_holds_only_for_what_was_examined(short, tmp_path, capsys):
    status = lambda report: {r["rule"]: r["status"] for r in rules.rule_table(report)}
    validity = [r for r, kind, _, _ in rules.RULES_V2 if kind == "validity"]
    assert [r for r, *_ in rules.RULES_V2] == [f"R{k}" for k in range(1, 12)] and len(validity) == 10
    good = check_packet_v2(short["packet"])
    assert good.complete and status(good) == {**{r: "holds" for r in validity}, "R9": "no breach recorded"}
    assert good.checked == {"signatures": [17, 17], "beacon_rounds": [8, 8], "vrf_proofs": [8, 8]}

    def flip(doc):
        sig = bytearray(bytes.fromhex(doc["days"][2]["round_signature"])); sig[20] ^= 1
        doc["days"][2]["round_signature"] = sig.hex()
    bad = check_packet_v2(damaged(short, flip))
    assert bad.complete and status(bad) == {**{r: "holds" for r in validity}, "R10": "broken", "R9": "no breach recorded"}
    assert bad.checked["beacon_rounds"] == [7, 8] and bad.checked["vrf_proofs"] == [7, 7]

    stopped = check_packet_v2(damaged(short, lambda doc: doc.update(vrf_public_key=vrf._encode(vrf.IDENTITY).hex())))
    assert not stopped.complete and stopped.checked == {}
    assert status(stopped) == {**{r: "not examined" for r in validity}, "R8": "broken", "R9": "not examined"}

    A0 = short["params"].warmup_days
    early = check_packet_v2(damaged(short, lambda doc: doc.update(proofs_released_on_day=A0 + 3)))
    assert early.valid and status(early) == {**{r: "holds" for r in validity}, "R9": "breach recorded"}

    path = tmp_path / "bad.json"
    damaged(short, flip).write(path)
    assert cli.main(["verify", str(path), "--json", str(tmp_path / "bad_verdict.json")]) == 1
    out = capsys.readouterr().out
    assert "INVALID" in out and "holds" not in out and "R10 day" in out
    doc = json.loads((tmp_path / "bad_verdict.json").read_text())
    assert doc["valid"] is False and doc["e_value"] == 0.0 and doc["rules_of_validity"] == {"hold": 9, "of": 10}
    assert len(doc["violations"]) == 1 and doc["violations"][0].startswith("R10 day")


def test_the_rules_in_the_code_are_the_rules_of_the_protocol_note():
    text = (Path(__file__).resolve().parents[1] / "docs" / "protocol.md").read_text(encoding="utf-8")
    table = text[text.index("**Rules on a version 2 packet.**"):text.index("**Two kinds of breach.**")]
    listed = [line.split("|")[1].strip() for line in table.splitlines() if re.match(r"\| R\d+ \|", line)]
    assert listed == [r for r, *_ in rules.RULES_V2]
    duty = [line for line in table.splitlines() if "A duty, not a condition of validity" in line]
    assert len(duty) == 1 and duty[0].startswith("| R9 ")
    assert [r for r, kind, _, _ in rules.RULES_V2 if kind == "duty"] == ["R9"]


def test_the_auditor_refuses_a_commitment_it_never_registered(short):
    stranger = auditor_mod.AuditorCore(short["schedule"])
    verdict = DirectTransport(stranger).call("packet", {"packet": short["packet"].to_json()})
    assert verdict["valid"] is False and "not registered with this registry" in verdict["violations"][0]
    with pytest.raises(ProtocolError, match="32 bytes"):
        stranger.register({"commitment": "00"})
    again = DirectTransport(short["auditor"]).call("packet", {"packet": short["packet"].to_json()})
    assert again["valid"] is True
    with pytest.raises(ProtocolError, match="already published"):
        short["auditor"].register({"commitment": "11" * 32})


def test_three_processes_talk_over_http_and_the_packet_verifies(tmp_path):
    out = tmp_path / "proto"
    done = subprocess.run([sys.executable, "-m", "healthtwin.cli", "proto", "--out", str(out), "--days", "5",
                           "--service", "cheat_same"], capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stdout + done.stderr
    assert done.stdout.startswith("Prototype. The cryptography here has not been independently audited.")
    doc = json.loads((out / "timings.json").read_text())
    assert doc["processes"] == 3 and doc["transport"] == "HTTP on 127.0.0.1" and "nothing left this machine" in doc["mode"]
    assert doc["verdict"]["valid"] is True
    assert doc["verified_again_with_healthtwin_verify"] == {
        "valid": True, "e_value": doc["verdict"]["e_value"], "equals_the_auditor": True, "equals_the_twin": True}
    assert "not reproducible" in doc["note"] and doc["timings"]["3 trace: VRF proof"]["n"] == 5
    packet = packet_v2.read_any(out / "packet.json")
    assert packet_v2.verify(packet).e_value == doc["verdict"]["e_value"]
    table = "\n".join(run.timing_table(doc))
    for word in ("declared data and signed receipt", "verify the BLS signature", "VRF proof", "cut-off statement",
                 "auditor verifies the packet", "public e-process"):
        assert word in table


def test_everything_of_the_prototype_says_that_it_is_one():
    root = Path(__file__).resolve().parents[1]
    files = ["README.md", "docs/protocol.md", "docs/prototype.md", "docs/decisions.md", "data/drand/SOURCE.md",
             "src/healthtwin/dither/vrf.py", "src/healthtwin/dither/vrf_stream.py", "src/healthtwin/protocol/drand.py",
             "src/healthtwin/protocol/packet_v2.py", "src/healthtwin/protocol/rules.py", "scripts/get_drand_rounds.py",
             "experiments/vrf_equivalence.py", "tests/test_proto.py", "tests/test_vrf.py", "tests/test_drand.py"]
    files += [str(p.relative_to(root)) for p in sorted((root / "src" / "healthtwin" / "proto").glob("*.py"))]
    assert len(files) >= 20
    for name in files:
        text = " ".join((root / name).read_text(encoding="utf-8").split())
        if name == "data/drand/SOURCE.md":
            assert "prototype" in text, name
            continue
        assert "rototype" in text and "not been independently audited" in text, name
    assert packet_v2.LABEL == "Prototype. The cryptography here has not been independently audited."
