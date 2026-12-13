import math

import numpy as np
import pytest

from healthtwin.config import SimParams
from healthtwin.eproc import feedback_check as fc
from healthtwin.gen import services
from healthtwin.simulate import build_world

P = SimParams(seed=31, n_persons=300, audit_days=730, horizons=(365, 730))
A0 = P.warmup_days


@pytest.fixture(scope="module")
def world():
    w = build_world(P)
    return w, w.design("twolayer", 0.5)


def test_features_have_no_same_day_term_of_the_target(world):
    w, _ = world
    t = A0 + 50
    for target, key, bump in (("steps", "steps", 3000.0), ("sleep", "sleep", 60.0)):
        X, ub, y = fc.feats_feedback(w.d, target, w.mU, w.medU, P.lag_groups)
        assert X.shape == (P.n_persons, P.n_days, 28) and X.dtype == np.float32
        moved = dict(w.d); moved[key] = w.d[key].copy(); moved[key][:, t] += bump
        X2, _, y2 = fc.feats_feedback(moved, target, w.mU, w.medU, P.lag_groups)
        assert not np.array_equal(y2[:, t], y[:, t])
        assert np.array_equal(X2[:, :t + 1], X[:, :t + 1])
        assert not np.array_equal(X2[:, t + 1], X[:, t + 1])
    with pytest.raises(ValueError):
        fc.feats_feedback(w.d, "weight", w.mU, w.medU, P.lag_groups)


def test_features_use_the_true_field(world):
    w, des = world
    X, ub, _ = fc.feats_feedback(w.d, "steps", w.mU, w.medU, P.lag_groups)
    assert np.array_equal(ub, np.clip(w.U - w.medU, -6, 6).astype(int) + 6)
    assert np.all(X[:, :, fc.IUB:].sum(2) == 1.0)
    Xt, _, _ = fc.feats_feedback(dict(w.d, U=des.Up), "steps", w.mU, w.medU, P.lag_groups)
    assert not np.array_equal(Xt[:, A0:], X[:, A0:])


def test_combined_e_value_is_the_average_of_the_two_targets(world):
    w, des = world
    res = fc.feedback_check(w.d, w.mU, w.medU, des.streams[35], P)
    e = np.exp(np.stack([r.log_e_path for r in res.per_target.values()]))
    assert set(res.per_target) == {"steps", "sleep"} and res.K == 35
    assert np.allclose(np.exp(res.log_e_path), e.mean(0))
    hit = res.log_e_path >= math.log(20)
    assert np.array_equal(res.first_alarm, np.where(hit.any(1), hit.argmax(1) + 35, np.inf))
    assert np.array_equal(res.flagged(), np.isfinite(res.first_alarm))
    assert np.array_equal(res.flagged(365), res.first_alarm < 365)


def test_no_feedback_gives_few_flags(world):
    w, des = world
    res = fc.feedback_check(w.d, w.mU, w.medU, des.streams[35], P)
    assert res.flagged(730).mean() <= 0.05 + 2 * math.sqrt(0.05 * 0.95 / P.n_persons)


def test_power_grows_with_the_strength_of_the_feedback(world):
    w, des = world
    rates = []
    for kw in (dict(), dict(react_prob=1.0, step_drop=5000.0),
               dict(tip_bpm=1.0, react_prob=1.0, step_drop=5000.0)):
        _, d2 = services.display_feedback(w.d, des.Up, np.random.default_rng(2), A0, **kw)
        rates.append(float(fc.feedback_check(d2, w.mU, w.medU, des.streams[35], P).flagged(730).mean()))
    mild, strong, stronger = rates
    assert mild < 0.15
    assert strong > 0.3 and stronger > 0.6
    assert mild < strong < stronger


def test_display_feedback_defaults_are_the_reference_tips_service(world):
    w, des = world
    y1, d1 = services.tips_feedback(w.d, des.Up, np.random.default_rng(2), A0)
    y2, d2 = services.display_feedback(w.d, des.Up, np.random.default_rng(2), A0)
    assert np.array_equal(y1, y2) and np.array_equal(d1["steps"], d2["steps"])
