import numpy as np
import pytest

from healthtwin.dither import laws
from healthtwin.protocol import beacon, receipts as rc, registry
from healthtwin.protocol.commit import commitment, opens

KEY = bytes(range(32))


def test_commitment_is_deterministic_and_binds_every_field():
    c = commitment(KEY, "twolayer", 0.5, 2.25)
    assert len(c) == 32 and c == commitment(KEY, "twolayer", 0.5, 2.25)
    others = [commitment(bytes([1]) + KEY[1:], "twolayer", 0.5, 2.25),
              commitment(KEY, "matched", 0.5, 2.25), commitment(KEY, "twolayer", 1.0, 2.25),
              commitment(KEY, "twolayer", 0.5, 2.2500000001), commitment(KEY, "twolayer", 0.5, None)]
    assert len({c, *others}) == 6
    assert opens(c, KEY, "twolayer", 0.5, 2.25)
    assert not opens(c, KEY, "twolayer", 0.5, 2.26) and not opens(c, KEY[:31] + b"x", "twolayer", 0.5, 2.25)
    assert not opens(c, b"short", "twolayer", 0.5, 2.25)
    with pytest.raises(ValueError):
        commitment(b"short", "twolayer", 0.5, 2.25)


def test_fields_cannot_be_shifted_between_each_other():
    assert commitment(KEY, "white", 0.5, None) != commitment(KEY, "whit", 0.5, None)
    assert commitment(KEY, "ab", 0.5, None) != commitment(KEY, "a", 0.5, None)


def test_simulated_beacon():
    b = beacon.SimulatedBeacon.from_rng(np.random.default_rng(1), 10)
    assert len(b) == 10 and len(b.value(3)) == 32 and len(set(b.rounds)) == 10
    assert b == beacon.SimulatedBeacon.from_rng(np.random.default_rng(1), 10)
    assert beacon.SimulatedBeacon.from_values(list(b.rounds)).value(9) == b.value(9)
    with pytest.raises(ValueError):
        beacon.SimulatedBeacon.from_values([b"short"])


def test_beacon_rounds_are_the_dither_beacons(audit_world):
    world, _ = audit_world
    b = beacon.SimulatedBeacon.from_values(world.dz.beacons)
    assert len(b) == world.params.n_days


def test_receipts_and_cutoff_statements_are_signed_and_bound_to_their_content():
    sk = rc.ServiceKey.from_seed(b"insurer")
    assert sk.public_bytes == rc.ServiceKey.from_seed(b"insurer").public_bytes
    assert sk.public_bytes != rc.ServiceKey.from_seed(b"other").public_bytes
    digest = rc.declared_digest(200, 8123.0, 431.5)
    sig = sk.sign(rc.receipt_message(200, digest))
    assert rc.verify_signature(sk.public_bytes, rc.receipt_message(200, digest), sig)
    assert not rc.verify_signature(sk.public_bytes, rc.receipt_message(201, digest), sig)
    assert not rc.verify_signature(sk.public_bytes, rc.receipt_message(200, rc.declared_digest(200, 8124.0, 431.5)), sig)
    assert not rc.verify_signature(rc.ServiceKey.from_seed(b"other").public_bytes, rc.receipt_message(200, digest), sig)
    cut = sk.sign(rc.cutoff_message(200, 200, 1.25, True))
    assert rc.verify_signature(sk.public_bytes, rc.cutoff_message(200, 200, 1.25, True), cut)
    for changed in (rc.cutoff_message(200, 200, 1.26, True), rc.cutoff_message(200, 199, 1.25, True),
                    rc.cutoff_message(200, 200, 1.25, False)):
        assert not rc.verify_signature(sk.public_bytes, changed, cut)
    assert not rc.verify_signature(b"not a key", rc.receipt_message(200, digest), sig)


def test_registry_mean_counts_unsent_audits_as_zero():
    assert registry.registry_mean_e([40.0, None, None, None]) == 10.0
    assert not registry.registry_alarm([40.0, None, None, None], 0.05)
    assert registry.registry_alarm([40.0, 30.0, 15.0, 2.0], 0.05)
    with pytest.raises(ValueError):
        registry.registry_mean_e([])


def test_registry_mean_of_honest_audits_stays_small(audit_world):
    from healthtwin.gen import services
    from healthtwin.simulate import run_audit
    world, des = audit_world
    y = services.service("honest_coach", world.d, des.Up, np.random.default_rng(1), world.mU, 180)
    e = np.exp(run_audit(world, y, des, private=False).public.log_e)
    best = int(np.argmax(e))
    cherry_picked = [float(e[i]) if i == best else None for i in range(len(e))]
    assert registry.registry_mean_e(cherry_picked) < 1.0 / world.params.alpha
    assert registry.registry_mean_e([float(x) for x in e]) < 5.0


def test_fresh_innovation_helper_is_the_design_arithmetic(audit_world):
    world, _ = audit_world
    dz = world.dz; A0, T = world.params.warmup_days, world.params.audit_days
    for name in laws.DESIGNS:
        for budget in (0.25, 0.5, 1.0):
            z = laws.fresh_innovation(dz.eta_w, dz.eta_m, name, budget, dz.unit_var)
            assert np.array_equal(z, dz.design(name, budget).zeta)
    with pytest.raises(ValueError):
        laws.fresh_innovation(dz.eta_w, dz.eta_m, "spike", 0.5, dz.unit_var)
    assert A0 + T <= dz.eta_w.shape[1]
