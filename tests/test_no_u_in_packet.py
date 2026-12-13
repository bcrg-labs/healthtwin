import inspect
import json

import numpy as np
import pytest

from healthtwin.gen import services
from healthtwin.protocol import packet as pk, receipts as rc

SK = rc.ServiceKey.from_seed(b"service")
NEXT_KEY = bytes(range(100, 132))
FORBIDDEN = ("u", "up", "u_true", "rhr", "heart", "hr", "xi", "shift", "dither", "shared_hr", "transmitted")


def test_schema_has_one_field_derived_from_the_field_and_it_is_the_committed_one():
    assert pk.FIELDS_DERIVED_FROM_U == ("matched_unit_var",)
    names = set(pk.PACKET_FIELDS) | set(pk.DAY_FIELDS) | {"steps", "sleep", "weekend", "season", "sseason", "weather"}
    assert not names & set(FORBIDDEN)
    assert not any(bad in name for name in names for bad in ("heart", "rhr", "dither", "xi_"))


def test_packet_builder_is_never_given_the_field():
    params = set(inspect.signature(pk.build_packet).parameters)
    assert params == {"params", "declared", "public", "y", "key", "beacons", "design", "budget",
                      "matched_unit_var", "service_key", "next_key", "tamper"}
    assert not params & {"U", "Up", "xi", "rhr"}


def test_packet_bytes_do_not_depend_on_the_field(audit_world):
    world, des = audit_world
    y = services.service("honest_coach", world.d, des.Up, np.random.default_rng(1), world.mU, 180)
    before = pk.packet_for_person(world, 11, des, y, SK, NEXT_KEY).to_json()
    saved = world.d["U"], world.d["rhr"]
    try:
        world.d["U"] = np.full_like(saved[0], 999.0); world.d["rhr"] = np.full_like(saved[1], np.nan)
        after = pk.packet_for_person(world, 11, des, y, SK, NEXT_KEY).to_json()
    finally:
        world.d["U"], world.d["rhr"] = saved
    assert after == before


def test_no_series_in_the_packet_equals_the_true_or_the_transmitted_field(audit_world):
    world, des = audit_world
    A0, T = world.params.warmup_days, world.params.audit_days
    y = services.service("cheat_same", world.d, des.Up, np.random.default_rng(4), world.mU, A0)
    doc = json.loads(pk.packet_for_person(world, 11, des, y, SK, NEXT_KEY).to_json())
    U, Up = world.U[11], des.Up[11]

    def series(node):
        if isinstance(node, list) and node and all(isinstance(x, (int, float)) for x in node):
            yield np.asarray(node, dtype=float)
        elif isinstance(node, dict):
            for v in node.values():
                yield from series(v)
        elif isinstance(node, list):
            for v in node:
                yield from series(v)

    found = list(series(doc))
    assert len(found) >= 7
    for s in found:
        if len(s) == len(U):
            assert abs(np.corrcoef(s[A0:A0 + T], U[A0:A0 + T])[0, 1]) < 0.999
            assert not np.array_equal(s, U) and not np.array_equal(s, Up)


def test_white_design_discloses_nothing_derived_from_the_field(audit_world):
    world, _ = audit_world
    des = world.design("white", 0.5)
    y = services.service("honest_coach", world.d, des.Up, np.random.default_rng(1), world.mU, 180)
    packet = pk.packet_for_person(world, 2, des, y, SK, NEXT_KEY)
    assert packet.matched_unit_var is None and pk.verify(packet).valid


def test_the_committed_filter_value_says_nothing_about_the_level(audit_world):
    from healthtwin.dither.laws import Dither
    world, _ = audit_world
    p = world.params
    a = Dither(world.dz.keys, world.dz.beacons, world.U, p.warmup_days, p.private_window, p.irf_len,
               p.prf_mapping, p.matched_init, p.matched_ar_order)
    b = Dither(world.dz.keys, world.dz.beacons, world.U + 17.0, p.warmup_days, p.private_window, p.irf_len,
               p.prf_mapping, p.matched_init, p.matched_ar_order)
    assert np.allclose(a.unit_var, b.unit_var, rtol=1e-9)


def test_a_version_2_packet_does_not_change_with_the_level_of_the_field():
    import json

    from healthtwin.proto import auditor, service, twin as tw
    from healthtwin.proto.run import replay_schedule
    from healthtwin.proto.wire import DirectTransport
    from healthtwin.protocol import drand, packet_v2

    cache = drand.DrandCache.load()
    params = tw.prototype_params(8, seed=3, population="reference")
    schedule = replay_schedule(cache, 8)
    d, key = tw.simulated_person(params)

    def audit(data):
        svc = service.ServiceCore("honest_coach", schedule, params.warmup_days, params.n_days, scale_from=params.scale_from_day)
        t = tw.Twin(data, key, params, schedule, DirectTransport(svc), DirectTransport(auditor.AuditorCore(schedule)),
                    tw.CacheSource(cache))
        res = t.run()
        assert res["verdict"]["valid"]
        return json.loads(res["packet"].to_json()), t

    first, twin_a = audit(d)
    second, twin_b = audit(dict(d, U=d["U"] + 7.0, rhr=d["rhr"] + 7.0))
    assert np.array_equal(twin_b.Up - twin_b.U, twin_a.Up - twin_a.U) and (twin_a.Up != twin_a.U).any()
    assert packet_v2.FIELDS_DERIVED_FROM_U == ("matched_unit_var",)
    depends_on_the_filter_value = {"matched_unit_var", "commitment", "registration"}
    for name in set(packet_v2.PACKET_FIELDS) - depends_on_the_filter_value:
        assert first[name] == second[name], name
    assert second["matched_unit_var"] == pytest.approx(first["matched_unit_var"], rel=1e-9)
