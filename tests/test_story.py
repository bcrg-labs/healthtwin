import math

import numpy as np
import pytest

from healthtwin.config import SimParams
from healthtwin.gen import services
from healthtwin.simulate import build_world, run_audit
from healthtwin.story import median_person, person_story

P = SimParams(seed=6, n_persons=24, audit_days=500, horizons=(500,))
A0, T = P.warmup_days, P.audit_days


@pytest.fixture(scope="module")
def run():
    world = build_world(P)
    des = world.design("twolayer", 1.0)
    y = services.service("cheat_same", world.d, des.Up, np.random.default_rng(4), world.mU, A0)
    return world, des, y, run_audit(world, y, des, keep_paths=True)


def test_private_paths_are_shifted_by_their_window(run):
    _, _, _, audit = run
    paths = audit.log_e_private()
    assert set(paths) == {35, 120}
    for K, path in paths.items():
        assert path.shape == (P.n_persons, T)
        assert np.all(path[:, :K] == 0)
        assert np.array_equal(path[:, K:], audit.private[K].log_e_path)
    assert audit.log_e_public().shape == (P.n_persons, T)


def test_paths_need_keep_paths(run):
    world, des, y, _ = run
    with pytest.raises(ValueError):
        run_audit(world, y, des).log_e_public()


def test_story_series_match_the_audit(run):
    world, des, y, audit = run
    first = audit.first_alarms()
    row = median_person(first["private"])
    st = person_story(world, audit, y, des, row, "cheat_same")
    assert len(st.U) == len(st.Up) == len(st.shift) == len(st.y) == T == len(st.days)
    assert np.array_equal(st.U, world.U[row, A0:A0 + T])
    assert np.array_equal(st.shift, st.Up - st.U) and np.abs(st.shift).max() <= 3
    assert (st.public_threshold, st.private_threshold, st.private_window) == (20.0, 20.0, 120)
    assert np.allclose(st.log10_e_private, audit.log_e_private()[120][row] / math.log(10))
    assert st.alarm_public == first["public"][row] and st.alarm_private == first["private"][row]
    for path, level, day in ((st.log10_e_public, 20.0, st.alarm_public),
                             (st.log10_e_private, 20.0, st.alarm_private)):
        hit = np.flatnonzero(path >= math.log10(level) - 1e-12)
        assert (math.isinf(day) and hit.size == 0) or hit[0] == day


def test_median_person_is_a_typical_case():
    first = np.array([10.0, np.inf, 30.0, 20.0, 40.0])
    assert median_person(first) == 2
    assert median_person(np.array([np.inf, 5.0, np.inf])) in (0, 2)
