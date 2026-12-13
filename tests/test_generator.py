import numpy as np
import pytest

from healthtwin import rolling
from healthtwin.gen import streams

R, M, A0 = 40, 600, 180


@pytest.fixture(scope="module")
def d():
    return streams.generate(np.random.default_rng(11), R, M, A0)


def test_same_seed_gives_the_same_numbers(d):
    again = streams.generate(np.random.default_rng(11), R, M, A0)
    assert all(np.array_equal(d[k], again[k]) for k in d)


def test_different_seed_gives_different_numbers(d):
    other = streams.generate(np.random.default_rng(12), R, M, A0)
    assert not np.array_equal(d["U"], other["U"])


def test_shapes_and_ranges(d):
    assert all(v.shape == (R, M) for v in d.values())
    assert np.array_equal(d["U"], np.rint(d["U"]))
    assert np.array_equal(d["U"], np.rint(d["rhr"]))
    assert d["steps"].min() >= 300
    assert set(np.unique(d["weekend"])) <= {0.0, 1.0}
    assert set(np.unique(d["ill"])) <= {0.0, 1.0}
    assert 35 < d["U"].min() and d["U"].max() < 110
    assert 300 < d["sleep"].mean() < 500


def test_weekend_is_two_days_in_seven(d):
    assert abs(d["weekend"].mean() - 2 / 7) < 0.01


def test_beta_blocker_starts_once_during_the_audit_and_stays_on(d):
    bb = d["bb"]
    assert np.all(np.diff(bb, axis=1) >= 0)
    assert np.all(bb[:, :A0] == 0)


def test_season_terms_are_a_unit_circle(d):
    assert np.allclose(d["season"] ** 2 + d["sseason"] ** 2, 1.0)


def test_ar1_is_stationary_with_the_requested_scale():
    x = streams.ar1(np.random.default_rng(5), 400, 500, 0.75, sd=2.0)
    assert abs(x[:, 0].std() - 2.0) < 0.2 and abs(x[:, -1].std() - 2.0) < 0.2
    r = np.corrcoef(x[:, 100], x[:, 101])[0, 1]
    assert abs(r - 0.75) < 0.07


def test_rolling_helpers_are_causal():
    rng = np.random.default_rng(6)
    x = rng.normal(size=(3, 80)); y = x.copy(); y[:, 50:] += 10.0
    for f, args in ((rolling.lag, (3,)), (rolling.past_mean, (7,)),
                    (rolling.incl_mean, (7,)), (rolling.lag_group_mean, (3, 7))):
        assert np.array_equal(f(x, *args)[:, :50], f(y, *args)[:, :50])


def test_rolling_helpers_against_direct_definitions():
    x = np.random.default_rng(7).normal(size=(2, 60)); t = 40
    assert np.allclose(rolling.past_mean(x, 7)[:, t], x[:, t - 7:t].mean(1))
    assert np.allclose(rolling.incl_mean(x, 7)[:, t], x[:, t - 6:t + 1].mean(1))
    assert np.allclose(rolling.lag_group_mean(x, 3, 7)[:, t], x[:, t - 6:t - 2].mean(1))
    assert np.array_equal(rolling.lag(x, 2)[:, t], x[:, t - 2])
