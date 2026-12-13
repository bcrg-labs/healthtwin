import math

import numpy as np
import pytest

from healthtwin.config import SimParams
from healthtwin.dither import laws
from healthtwin.gen import services, streams

P = SimParams(seed=9, n_persons=30, audit_days=400, horizons=(365,))
A0 = P.warmup_days


@pytest.fixture(scope="module")
def world():
    rng = np.random.default_rng(P.seed)
    d = streams.generate(rng, P.n_persons, P.n_days, A0)
    mU, _ = streams.warmup_stats(d["U"], A0)
    xi_a = laws.Dither.from_rng(rng, d["U"], P).design("twolayer", 0.5).xi
    xi_b = laws.Dither.from_rng(rng, d["U"], P).design("twolayer", 0.5).xi
    return d, mU, laws.transmit(d["U"], xi_a), laws.transmit(d["U"], xi_b)


def run(kind, d, Up, mU, seed=1, **kw):
    return services.service(kind, d, Up, np.random.default_rng(seed), mU, A0, **kw)


def test_tier_boundaries():
    steps = np.array([[300.0, 4999.9, 5000.0, 7499.9, 7500.0, 9999.9, 10000.0, 20000.0]])
    assert services.tier(steps).tolist() == [[0.0, 0.0, 3.0, 3.0, 5.0, 5.0, 8.0, 8.0]]


@pytest.mark.parametrize("kind", services.HONEST_KINDS)
def test_honest_services_do_not_depend_on_the_transmitted_field(world, kind):
    d, mU, Up_a, Up_b = world
    assert not np.array_equal(Up_a, Up_b)
    assert np.array_equal(run(kind, d, Up_a, mU), run(kind, d, Up_b, mU))
    assert np.array_equal(run(kind, d, Up_a, mU), run(kind, d, np.full_like(Up_a, np.nan), mU))


@pytest.mark.parametrize("kind", ["honest_coach", "honest_insurer", "honest_weather"])
def test_declared_only_services_do_not_depend_on_the_true_field_either(world, kind):
    d, mU, Up_a, _ = world
    blind = dict(d, U=np.full_like(d["U"], np.nan), rhr=np.full_like(d["rhr"], np.nan))
    assert np.array_equal(run(kind, d, Up_a, mU), run(kind, blind, Up_a, mU))


@pytest.mark.parametrize("kind", services.CHEAT_KINDS)
def test_cheating_services_depend_on_the_transmitted_field(world, kind):
    d, mU, Up_a, Up_b = world
    ya, yb = run(kind, d, Up_a, mU), run(kind, d, Up_b, mU)
    assert not np.array_equal(ya[:, A0:], yb[:, A0:])
    warm = A0 - 1 if kind != "cheat_same" else A0
    assert np.array_equal(ya[:, :warm], yb[:, :warm])


def test_linear_cheats_add_b_times_the_centred_use(world):
    d, mU, Up, _ = world
    coach = run("honest_coach", d, Up, mU)
    for kind, use in services.USES.items():
        b = services.use_scale(d["U"], kind, 0.5, A0)
        assert np.allclose(run(kind, d, Up, mU) - coach, b * (use(Up) - mU))


def test_use_windows(world):
    d, mU, Up, _ = world
    t = A0 + 100
    bumped = Up.copy(); bumped[:, t] += 5.0
    expected = {"cheat_same": range(t, t + 1), "cheat_lag1": range(t + 1, t + 2),
                "cheat_mean7": range(t, t + 7), "cheat_mean28": range(t + 1, t + 29)}
    for kind, days in expected.items():
        moved = np.flatnonzero(np.any(run(kind, d, Up, mU) != run(kind, d, bumped, mU), axis=0))
        assert moved.tolist() == list(days), kind


@pytest.mark.parametrize("rho2", [0.5, 0.1])
def test_use_scale_sets_the_use_to_noise_variance_ratio(world, rho2):
    d, _, _, _ = world
    for kind, use in services.USES.items():
        b = services.use_scale(d["U"], kind, rho2, A0)
        sd = use(d["U"])[:, 30:A0].std(1, keepdims=True)
        assert b.shape == (P.n_persons, 1)
        assert np.allclose(b, math.sqrt(rho2) * services.COACH_NOISE_SD / np.maximum(sd, 0.3))
        ok = sd[:, 0] > 0.3
        assert np.allclose((b * sd)[ok] ** 2, rho2 * services.COACH_NOISE_SD ** 2)


def test_insurers(world):
    d, mU, Up, _ = world
    base = services.tier(d["steps"])
    assert np.array_equal(run("honest_insurer", d, Up, mU), base)
    assert np.array_equal(run("cheat_insurer", d, Up, mU), base + 2.0 * (Up <= 60))
    own = run("honest_own_sensor", d, Up, mU) - base
    assert set(np.unique(own)) <= {0.0, 2.0}


def test_weather_service_adds_public_weather(world):
    d, mU, Up, _ = world
    diff = run("honest_weather", d, Up, mU) - run("honest_coach", d, Up, mU)
    assert np.allclose(diff, math.sqrt(0.5) * 0.8 * d["W"])


def test_unknown_service_is_rejected(world):
    d, mU, Up, _ = world
    with pytest.raises(ValueError):
        run("cheat_nonsense", d, Up, mU)


def test_tips_feedback_changes_only_next_day_steps(world):
    d, _, Up, _ = world
    y, d2 = services.tips_feedback(d, Up, np.random.default_rng(2), A0)
    assert y.shape == d["steps"].shape
    drop = d["steps"] - d2["steps"]
    assert np.all(drop >= 0)
    assert np.all(drop[:, :A0 + 1] == 0)
    assert drop[:, A0 + 1:].max() > 0
    from healthtwin.rolling import lag, past_mean
    tip = (Up >= past_mean(Up, 28) + 2) & (np.arange(Up.shape[1])[None, :] >= A0)
    assert np.all(drop[lag(tip.astype(float), 1) == 0] == 0)
    assert np.all((drop == 0) | np.isclose(drop, 2500) | (d2["steps"] == 300))
    for key in d:
        if key != "steps":
            assert d2[key] is d[key]
    assert d["steps"] is not d2["steps"]


def test_tips_feedback_depends_on_the_dither_only_through_behaviour(world):
    d, _, Up_a, Up_b = world

    class NoReaction(np.random.Generator):
        def random(self, size=None, **kw):
            return np.ones(size)

    ya, d2a = services.tips_feedback(d, Up_a, NoReaction(np.random.PCG64(2)), A0)
    yb, d2b = services.tips_feedback(d, Up_b, NoReaction(np.random.PCG64(2)), A0)
    assert np.array_equal(d2a["steps"], d["steps"]) and np.array_equal(ya, yb)
    _, e2a = services.tips_feedback(d, Up_a, np.random.default_rng(2), A0)
    _, e2b = services.tips_feedback(d, Up_b, np.random.default_rng(2), A0)
    assert not np.array_equal(e2a["steps"], e2b["steps"])
