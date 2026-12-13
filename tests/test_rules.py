import json
import math

import numpy as np
import pytest

from healthtwin.attacks import framing
from healthtwin.eproc.public import PublicCache, public_test
from healthtwin.gen import services
from healthtwin.protocol import packet as pk, receipts as rc
from healthtwin.protocol.rules import check_packet
from healthtwin.simulate import run_audit

SK = rc.ServiceKey.from_seed(b"service")
NEXT_KEY = bytes(range(100, 132))
ROW = 9


def share(first):
    return float(np.isfinite(first).mean())


def bound(n):
    return 0.05 + 2 * math.sqrt(0.05 * 0.95 / n)


@pytest.fixture(scope="module")
def setup(audit_world):
    world, des = audit_world
    return world, des, world.params.warmup_days, world.params.n_persons


def packet_of(world, des, y, d=None, **tamper):
    declared = world.d if d is None else d
    dz = world.dz
    return pk.build_packet(world.params, {"steps": declared["steps"][ROW], "sleep": declared["sleep"][ROW]},
                           {k: world.d[k][ROW] for k in ("weekend", "season", "sseason", "W")}, y[ROW],
                           dz.keys[ROW], dz.beacons, des.name, des.budget, float(dz.unit_var[ROW]), SK, NEXT_KEY,
                           pk.Tamper(**tamper) if tamper else None)


def test_sealed_packet_of_an_honest_run_passes_every_rule(setup):
    world, des, A0, _ = setup
    a0 = framing.a0_control(world.d)
    rep = check_packet(packet_of(world, des, a0.y))
    assert rep.valid and rep.violations == []


def test_a0_honest_accuser_is_within_the_guarantee(setup):
    world, des, _, n = setup
    a0 = framing.a0_control(world.d)
    first = run_audit(world, a0.y, des).first_alarms()
    assert share(first["public"]) <= bound(n) and share(first["private"]) <= bound(n)


def test_a1_naive_timing_works_without_the_rule_and_is_rejected_with_it(setup):
    world, des, A0, n = setup
    a1 = framing.a1_naive_timing(world.d, des.zeta, A0)
    framed = public_test(a1.y, PublicCache(a1.d, world.params), des.zeta).first_alarm
    assert share(framed) > 0.2 > bound(n)
    nudged = frozenset(int(t) for t in np.flatnonzero(a1.d["sleep"][ROW] != world.d["sleep"][ROW]))
    assert nudged
    rep = check_packet(packet_of(world, des, a1.y, a1.d, declare_after_beacon=nudged))
    assert not rep.valid and rep.broken("R2")
    res = pk.verify(packet_of(world, des, a1.y, a1.d, declare_after_beacon=nudged))
    assert res.e_value == 0.0 and not res.alarm


def test_a2_mimicry_leaves_the_public_tier_alone(setup):
    world, des, A0, n = setup
    for attack in (framing.a2_tier_mimic(world.d, des.Up, A0), framing.a2_sleep_mimic(world.d, des.Up, A0)):
        assert check_packet(packet_of(world, des, attack.y, attack.d)).valid
        first = run_audit(world, attack.y, des, d=attack.d, private=False).first_alarms()
        assert share(first["public"]) <= bound(n), attack.name


def test_a3_evening_walk_works_without_a_cutoff_statement_and_not_with_one(setup):
    world, des, A0, n = setup
    no_cut, cut = framing.a3_evening_walk(world.d, des.zeta, A0)
    framed = public_test(no_cut.y, PublicCache(no_cut.d, world.params), des.zeta).first_alarm
    assert share(framed) > 0.5
    walk_days = frozenset(range(A0, A0 + 30))
    rep = check_packet(packet_of(world, des, no_cut.y, no_cut.d, no_cutoff=walk_days))
    assert not rep.valid and rep.broken("R4")
    assert check_packet(packet_of(world, des, cut.y, cut.d)).valid
    fair = public_test(cut.y, PublicCache(cut.d, world.params), des.zeta).first_alarm
    assert share(fair) <= bound(n)


def test_a4_withholding_works_when_missing_days_are_tolerated_and_voids_the_packet_otherwise(setup):
    world, des, A0, n = setup
    a4 = framing.a4_withholding(world.d, des.zeta, A0)
    cache = PublicCache(world.d, world.params)
    assert share(public_test(a4.y, cache, des.zeta).first_alarm) > 0.5
    assert a4.notes["share_of_persons_with_a_withheld_day"] == 1.0
    withheld = frozenset(int(t) for t in np.flatnonzero(~a4.skip_mask[ROW]))
    rep = check_packet(packet_of(world, des, a4.y, withheld=withheld))
    assert not rep.valid and rep.broken("R5")
    assert pk.verify(packet_of(world, des, a4.y, withheld=withheld)).e_value == 0.0
    one_day = check_packet(packet_of(world, des, a4.y, withheld=frozenset({A0 + 5})))
    assert one_day.broken("R5")


def test_a5_a_leaked_key_blinds_the_test_and_an_early_opening_is_rejected(setup):
    world, des, A0, n = setup
    sealed, leaked = framing.a5_early_key(world.d, world.U, des.Up, world.mU, A0)
    found = run_audit(world, sealed.y, des).first_alarms()
    blind = run_audit(world, leaked.y, des).first_alarms()
    assert share(found["private"]) > 0.4 and share(found["public"]) > 0.3
    assert share(blind["private"]) <= bound(n) and share(blind["public"]) <= bound(n)
    rep = check_packet(packet_of(world, des, sealed.y, open_key_on_day=A0 + 100))
    assert not rep.valid and rep.broken("R6")
    rep = check_packet(packet_of(world, des, sealed.y, no_next_commitment=True))
    assert not rep.valid and rep.broken("R6")


def test_edited_declared_data_break_the_receipt(setup):
    world, des, A0, _ = setup
    a0 = framing.a0_control(world.d)
    doc = json.loads(packet_of(world, des, a0.y).to_json())
    doc["declared"]["sleep"][A0 + 10] += 30.0
    rep = check_packet(pk.EvidencePacket.from_json(json.dumps(doc)))
    assert rep.broken("R7") and any(f"day {A0 + 10}: the receipt does not verify" in v for v in rep.violations)


def test_wrong_key_or_changed_filter_value_does_not_open_the_commitment(setup):
    world, des, _, _ = setup
    a0 = framing.a0_control(world.d)
    doc = json.loads(packet_of(world, des, a0.y).to_json())
    for field, value in (("key", "00" * 32), ("matched_unit_var", doc["matched_unit_var"] * 1.01),
                         ("budget", 1.0), ("design", "matched")):
        changed = dict(doc); changed[field] = value
        assert check_packet(pk.EvidencePacket.from_json(json.dumps(changed))).broken("R8"), field


def test_commitment_must_come_first_and_messages_in_order(setup):
    world, des, A0, _ = setup
    a0 = framing.a0_control(world.d)
    doc = json.loads(packet_of(world, des, a0.y).to_json())
    late = dict(doc); late["commitment_seq"] = doc["days"][3]["output_seq"]
    assert check_packet(pk.EvidencePacket.from_json(json.dumps(late))).broken("R1")
    short = dict(doc); short["days"] = doc["days"][:-1]
    assert not check_packet(pk.EvidencePacket.from_json(json.dumps(short))).valid
    forged = dict(doc); forged["service_public_key"] = rc.ServiceKey.from_seed(b"someone else").public_bytes.hex()
    assert check_packet(pk.EvidencePacket.from_json(json.dumps(forged))).broken("R7")
