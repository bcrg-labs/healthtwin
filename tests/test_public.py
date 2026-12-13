import math

import numpy as np
import pytest

from healthtwin.config import SimParams
from healthtwin.dither import laws
from healthtwin.eproc import alarm
from healthtwin.eproc.public import (PUBLIC_FEATURE_KEYS, PublicCache, feats_public,
                                     public_test)
from healthtwin.gen import services, streams

P = SimParams(seed=3, n_persons=25, audit_days=365, horizons=(365,))
A0, T = P.warmup_days, P.audit_days


@pytest.fixture(scope="module")
def world():
    rng = np.random.default_rng(P.seed)
    d = streams.generate(rng, P.n_persons, P.n_days, A0)
    mU, _ = streams.warmup_stats(d["U"], A0)
    des = laws.Dither.from_rng(rng, d["U"], P).design("twolayer", 0.5)
    y = services.service("cheat_same", d, laws.transmit(d["U"], des.xi),
                         np.random.default_rng(1), mU, A0)
    return d, y, des.zeta, PublicCache(d, P)


def test_features_shape_dtype_and_bins(world):
    d, _, _, cache = world
    X = cache.XD
    assert X.shape == (P.n_persons, P.n_days, 25) and X.dtype == np.float32
    assert np.all(X[:, :, 0] == 1.0)
    assert np.all(X[:, :, 9:].sum(2) == 1.0)
    assert np.array_equal(X[:, :, 9:].argmax(2), np.clip(d["steps"] // 1000, 0, 15))


def test_public_tier_never_reads_the_audited_field(world):
    d, y, zeta, cache = world
    only_public = {k: d[k] for k in PUBLIC_FEATURE_KEYS}
    assert "U" not in only_public and "rhr" not in only_public
    assert np.array_equal(feats_public(only_public), cache.XD)
    poisoned = dict(d, U=np.full_like(d["U"], np.nan), rhr=np.full_like(d["rhr"], np.nan))
    other = public_test(y, PublicCache(poisoned, P), zeta, keep_paths=True)
    base = public_test(y, cache, zeta, keep_paths=True)
    assert np.array_equal(other.increments, base.increments)


def test_refit_schedule(world):
    _, _, _, cache = world
    assert len(cache.invD) == math.ceil(T / P.public_refit_days)
    for inv in cache.invD:
        assert np.allclose(inv, inv.transpose(0, 2, 1), atol=1e-10)


def test_cache_rejects_data_of_the_wrong_length(world):
    d, _, _, _ = world
    with pytest.raises(ValueError):
        PublicCache({k: v[:, :-1] for k, v in d.items()}, P)


@pytest.mark.parametrize("block", [0, 5, 13])
def test_increments_follow_the_stated_formula(world, block):
    _, y, zeta, cache = world
    res = public_test(y, cache, zeta, keep_paths=True)
    s0 = A0 + block * P.public_refit_days
    s1 = min(s0 + P.public_refit_days, A0 + T)
    X = cache.XD.astype(np.float64)
    for i in (0, 7, 24):
        Xf, yf = X[i, P.fit_start:s0], y[i, P.fit_start:s0]
        beta = np.linalg.solve(Xf.T @ Xf + P.ridge * np.eye(25), Xf.T @ yf)
        lo = max(P.fit_start, s0 - 365)
        sd = (y[i, lo:s0] - X[i, lo:s0] @ beta).std() + 1e-3
        c = np.clip((y[i, s0:s1] - X[i, s0:s1] @ beta) / sd, -3, 3)
        for li, lam in enumerate(P.public_lambdas):
            want = lam * c * zeta[i, s0:s1] - 0.5 * lam ** 2 * c ** 2
            assert np.allclose(res.increments[li, i, s0 - A0:s1 - A0], want, rtol=1e-7, atol=1e-9)


def test_bets_are_predictable(world):
    _, y, zeta, cache = world
    base = public_test(y, cache, zeta, keep_paths=True).increments
    t0 = A0 + 200
    later = y.copy(); later[:, t0:] += np.random.default_rng(0).normal(size=later[:, t0:].shape)
    moved = public_test(later, cache, zeta, keep_paths=True).increments
    assert np.array_equal(moved[:, :, :200], base[:, :, :200])
    assert not np.array_equal(moved[:, :, 200:], base[:, :, 200:])


def test_each_day_bets_on_its_own_fresh_innovation_only(world):
    _, y, zeta, cache = world
    base = public_test(y, cache, zeta, keep_paths=True).increments
    t = A0 + 123
    z2 = zeta.copy(); z2[:, t] += 1.0
    moved = public_test(y, cache, z2, keep_paths=True).increments
    changed = np.flatnonzero(np.any(moved != base, axis=(0, 1)))
    assert changed.tolist() == [123]


def test_paths_alarm_and_final_value_are_consistent(world):
    _, y, zeta, cache = world
    res = public_test(y, cache, zeta, keep_paths=True)
    assert res.increments.shape == (8, P.n_persons, T) and res.log_e_path.shape == (P.n_persons, T)
    assert np.allclose(res.log_e_path, alarm.mixture_log_e(np.cumsum(res.increments, axis=2)))
    assert np.allclose(res.log_e, res.log_e_path[:, -1])
    hit = res.log_e_path >= math.log(20)
    want = np.where(hit.any(1), hit.argmax(1), np.inf)
    assert np.array_equal(res.first_alarm, want)
    lean = public_test(y, cache, zeta)
    assert lean.increments is None and lean.log_e_path is None
    assert np.array_equal(lean.first_alarm, res.first_alarm)


def test_skip_mask_zeroes_the_masked_days(world):
    _, y, zeta, cache = world
    mask = np.ones(y.shape, dtype=bool); mask[:, A0 + 50:A0 + 60] = False
    res = public_test(y, cache, zeta, valid_mask=mask, keep_paths=True)
    assert np.all(res.increments[:, :, 50:60] == 0)
    assert np.any(res.increments[:, :, 60:70] != 0)


def test_mixture_and_alarm_rule():
    paths = np.log(np.array([[[1.0, 4.0, 30.0]], [[1.0, 2.0, 10.0]]]))
    assert np.allclose(np.exp(alarm.mixture_log_e(paths)), [[1.0, 3.0, 20.0]])
    first = alarm.first_alarm(paths, 28, np.array([np.inf]), 0.05)
    assert first.tolist() == [30.0]
    assert alarm.first_alarm(paths[:, :, :2], 28, np.array([np.inf]), 0.05).tolist() == [np.inf]
    assert alarm.first_alarm(paths, 28, np.array([5.0]), 0.05).tolist() == [5.0]


def test_summarize():
    first = np.array([10.0, 400.0, np.inf, np.inf])
    assert alarm.summarize(first, (365, 730)) == {"by_365d": 0.25, "by_730d": 0.5,
                                                  "median_day": None, "n": 4}
    assert alarm.summarize(np.array([10.0, 20.0, 31.0]), (365,))["median_day"] == 20
    assert alarm.summarize(first, (365,), np.array([True, True, False, False]))["n"] == 2


def test_mixture_daily_multiplier_telescopes():
    inc = np.random.default_rng(0).normal(0, 0.1, size=(8, 3, 40))
    mult = alarm.mixture_daily_multiplier(inc)
    log_e = alarm.mixture_log_e(np.cumsum(inc, axis=2))
    assert np.allclose(np.cumprod(mult, axis=1), np.exp(log_e))
