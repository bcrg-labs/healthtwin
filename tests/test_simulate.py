import numpy as np
import pytest

from healthtwin.config import SimParams
from healthtwin.dither import laws
from healthtwin.gen import services
from healthtwin.simulate import build_world, run_audit

P = SimParams(seed=4, n_persons=30, audit_days=400, horizons=(365,))


@pytest.fixture(scope="module")
def world():
    return build_world(P)


def test_world_is_reproducible_and_follows_the_profile(world):
    again = build_world(P)
    assert np.array_equal(world.U, again.U)
    a, b = world.design("twolayer", 0.5), again.design("twolayer", 0.5)
    assert np.array_equal(a.xi, b.xi) and np.array_equal(a.Up, b.Up)
    assert np.array_equal(a.Up, laws.transmit(world.U, a.xi, 3))
    assert world.dz.mapping == "u52" and world.dz.matched_init == "stationary"
    assert world.persons is not None and len(world.persons) == P.n_persons
    assert world.calendar.audit_end.isoformat() == "2025-12-31"
    ref = build_world(P.as_reference())
    assert ref.persons is None and ref.calendar is None
    assert ref.U.shape == world.U.shape and not np.array_equal(ref.U, world.U)
    assert ref.dz.mapping == "ref56" and ref.dz.matched_init == "zero"
    r = ref.design("twolayer", 0.5)
    assert np.array_equal(r.Up, ref.U + np.rint(r.xi))


def test_windows_must_fit_inside_the_audit(world):
    assert world.windows == (35, 120)
    short = build_world(SimParams(seed=4, n_persons=5, audit_days=100, horizons=(100,)))
    assert short.windows == (35,)
    des = short.design("white", 0.5)
    y = services.service("honest_coach", short.d, des.Up, np.random.default_rng(1), short.mU, 180)
    audit = run_audit(short, y, des)
    assert audit.primary_window == 35
    assert list(audit.first_alarms()) == ["public", "private_k35", "private"]


def test_design_streams_have_one_response_per_window(world):
    des = world.design("twolayer", 0.5)
    assert set(des.streams) == {35, 120}
    for K, st in des.streams.items():
        assert all(a.shape == (P.n_persons, K + 1) for _, a in st)


def test_audit_labels_primary_window_and_the_two_window_rule(world):
    des = world.design("twolayer", 1.0)
    y = services.service("cheat_same", world.d, des.Up, np.random.default_rng(4), world.mU,
                         P.warmup_days)
    audit = run_audit(world, y, des)
    first = audit.first_alarms()
    assert list(first) == ["public", "private_k35", "private_k120", "private", "private_two_window"]
    for K in (35, 120):
        assert np.array_equal(first[f"private_k{K}"], audit.private[K].first_crossing(20.0))
    assert audit.primary_window == 120 and P.private_primary_window == 120
    assert np.array_equal(first["private"], first["private_k120"])
    want = np.minimum(audit.private[35].first_crossing(40.0), audit.private[120].first_crossing(40.0))
    assert np.array_equal(first["private_two_window"], want)
    assert np.all(first["private_two_window"] >= np.minimum(first["private_k35"], first["private_k120"]))
    summ = audit.summaries()
    assert set(summ) == set(first) and summ["private"]["n"] == P.n_persons
    assert np.isfinite(first["private"]).mean() > 0.3


def test_tiers_can_be_run_separately_and_with_changed_declared_data(world):
    des = world.design("white", 0.5)
    y, d2 = services.tips_feedback(world.d, des.Up, np.random.default_rng(2), P.warmup_days)
    only_public = run_audit(world, y, des, d=d2, private=False)
    assert only_public.private == {} and list(only_public.first_alarms()) == ["public"]
    only_private = run_audit(world, y, des, d=d2, public=False)
    assert only_private.public is None and "public" not in only_private.first_alarms()
    kept = run_audit(world, y, des, d=d2, keep_paths=True)
    assert kept.public.increments is not None and kept.private[35].increments is not None
    assert world.public_cache() is world.public_cache()
    assert world.public_cache(d2) is not world.public_cache()
