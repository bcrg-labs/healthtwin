import json
import math

import numpy as np
import pytest

from healthtwin.gen import services
from healthtwin.protocol import packet as pk, receipts as rc
from healthtwin.simulate import run_audit

SK = rc.ServiceKey.from_seed(b"service")
NEXT_KEY = bytes(range(100, 132))


@pytest.mark.parametrize("design,budget", [("twolayer", 0.5), ("white", 0.5), ("matched", 1.0)])
@pytest.mark.parametrize("kind,seed", [("honest_coach", 1), ("cheat_same", 4)])
def test_verify_reproduces_the_public_e_value_exactly(audit_world, tmp_path, design, budget, kind, seed):
    world, _ = audit_world
    des = world.design(design, budget)
    A0, T = world.params.warmup_days, world.params.audit_days
    y = services.service(kind, world.d, des.Up, np.random.default_rng(seed), world.mU, A0)
    direct = run_audit(world, y, des, private=False, keep_paths=True).public
    for row in (0, 23, 59):
        path = tmp_path / f"packet_{row}.json"
        pk.packet_for_person(world, row, des, y, SK, NEXT_KEY).write(path)
        res = pk.verify(pk.EvidencePacket.read(path))
        assert res.valid and res.violations == []
        assert np.array_equal(res.log_e_path, direct.log_e_path[row])
        assert res.e_value == math.exp(float(direct.log_e_path[row, -1]))
        assert res.first_alarm == direct.first_alarm[row] and res.alarm == bool(np.isfinite(direct.first_alarm[row]))
        assert len(res.log_e_path) == T


def test_innovations_are_rebuilt_from_the_key_and_the_beacons(audit_world):
    world, des = audit_world
    A0, T = world.params.warmup_days, world.params.audit_days
    y = services.service("honest_coach", world.d, des.Up, np.random.default_rng(1), world.mU, A0)
    packet = pk.packet_for_person(world, 7, des, y, SK, NEXT_KEY)
    zeta = pk.fresh_from_packet(packet)[0]
    assert np.array_equal(zeta[A0:A0 + T], des.zeta[7, A0:A0 + T])
    assert not zeta[:A0].any()
    assert packet.key == world.dz.keys[7].hex() and len(packet.beacons) == T


def test_json_is_stable_and_strict(audit_world):
    world, des = audit_world
    y = services.service("honest_coach", world.d, des.Up, np.random.default_rng(1), world.mU, 180)
    packet = pk.packet_for_person(world, 3, des, y, SK, NEXT_KEY)
    text = packet.to_json()
    assert pk.EvidencePacket.from_json(text).to_json() == text
    assert pk.packet_for_person(world, 3, des, y, SK, NEXT_KEY).to_json() == text
    doc = json.loads(text)
    assert set(doc) == set(pk.PACKET_FIELDS)
    with pytest.raises(ValueError, match="unknown fields"):
        pk.EvidencePacket.from_json(json.dumps({**doc, "true_heart_rate": [60]}))
    del doc["key"]
    with pytest.raises(ValueError, match="missing fields"):
        pk.EvidencePacket.from_json(json.dumps(doc))


def test_a_changed_output_changes_the_verdict_or_breaks_the_signature(audit_world):
    world, des = audit_world
    y = services.service("cheat_same", world.d, des.Up, np.random.default_rng(4), world.mU, 180)
    packet = pk.packet_for_person(world, 3, des, y, SK, NEXT_KEY)
    doc = json.loads(packet.to_json())
    doc["outputs"][400] += 1.0
    res = pk.verify(pk.EvidencePacket.from_json(json.dumps(doc)))
    assert not res.valid and res.e_value == 0.0 and not res.alarm
    assert any("day 400" in v and "cut-off statement does not verify" in v for v in res.violations)
