import math

import numpy as np
import pytest
from scipy import stats
from scipy.signal import lfilter

from healthtwin.config import SimParams
from healthtwin.dither import laws, spectrum
from healthtwin.gen import streams

P = SimParams(seed=5, n_persons=40, audit_days=730, horizons=(365, 730))
A0 = P.warmup_days
D = 0.5


@pytest.fixture(scope="module")
def world():
    rng = np.random.default_rng(P.seed)
    d = streams.generate(rng, P.n_persons, P.n_days, A0)
    return d, laws.Dither.from_rng(rng, d["U"], P)


@pytest.mark.parametrize("name", laws.DESIGNS)
def test_no_dither_during_warmup(world, name):
    _, dz = world
    des = dz.design(name, D)
    assert np.all(des.xi[:, :A0] == 0) and np.all(des.zeta[:, :A0] == 0)
    assert np.any(des.xi[:, A0:] != 0)


def test_white_design_is_scaled_white_noise(world):
    _, dz = world
    des = dz.design("white", D)
    assert np.array_equal(des.xi, math.sqrt(D) * dz.eta_w)
    assert np.allclose(des.zeta, dz.eta_w, rtol=1e-12, atol=0)
    assert abs(des.xi[:, A0:].var() - D) < 0.02


def test_matched_layer_follows_the_fitted_ar3_recursion(world):
    _, dz = world
    x, e, phi = dz.xm_unit, dz.eta_m, dz.phi
    t = np.arange(A0 + 3, x.shape[1])
    pred = sum(phi[:, j:j + 1] * x[:, t - 1 - j] for j in range(3)) + e[:, t]
    assert np.allclose(x[:, t], pred, atol=1e-9)
    assert np.allclose(dz.design("matched", D).zeta, dz.eta_m, rtol=1e-12, atol=0)


def test_matched_layer_has_the_budgeted_stationary_variance(world):
    _, dz = world
    for name, share in (("matched", 1.0), ("twolayer", 0.5)):
        (_, a) = dz.design(name, D).streams[-1]
        sc = a[:, 0]
        assert np.allclose(sc ** 2 * dz.unit_var, share * D)
    xi = dz.design("matched", D).xi[:, A0 + 200:]
    assert abs(xi.var() - D) < 0.3 * D


@pytest.mark.parametrize("budget", [0.25, 0.5, 1.0])
def test_twolayer_is_half_white_half_matched(world, budget):
    _, dz = world
    des = dz.design("twolayer", budget)
    s_w = math.sqrt(0.5 * budget)
    s_m = np.sqrt(0.5 * budget / dz.unit_var)[:, None]
    assert np.allclose(des.xi, s_w * dz.eta_w + s_m * dz.xm_unit)
    assert np.allclose(des.zeta, (s_w * dz.eta_w + s_m * dz.eta_m) / np.sqrt(s_w ** 2 + s_m ** 2))
    assert len(des.streams) == 2 and des.streams[0][1].shape == (P.n_persons, P.private_window + 1)


@pytest.mark.parametrize("name", laws.DESIGNS)
def test_fresh_innovation_is_standard_normal_and_unpredictable(world, name):
    _, dz = world
    des = dz.design(name, D)
    z = des.zeta[:, A0:]
    assert stats.kstest(z.ravel(), "norm").pvalue > 0.01
    bound = 4 / np.sqrt(z[:, 1:].size)
    assert abs(np.corrcoef(z[:, 1:].ravel(), des.xi[:, A0:-1].ravel())[0, 1]) < bound
    assert abs(np.corrcoef(z[:, 1:].ravel(), z[:, :-1].ravel())[0, 1]) < bound


def test_fitted_ar_is_stationary(world):
    _, dz = world
    assert dz.phi.shape == (P.n_persons, 3)
    assert np.all(spectrum.max_root_modulus(dz.phi) <= spectrum.MAX_ROOT + 1e-9)
    assert np.all(dz.unit_var >= 1.0) and np.all(np.isfinite(dz.unit_var))
    assert np.allclose(dz.fresh_frac, 1.0 / dz.unit_var)


def test_fit_ar_recovers_an_ar1_and_shrinks_explosive_fits():
    rng = np.random.default_rng(1)
    x = lfilter([1.0], [1.0, -0.6], rng.normal(size=(20, 4000)), axis=1)
    phi = spectrum.fit_ar(x, 0, 4000, p=3)
    assert np.allclose(phi.mean(0), [0.6, 0.0, 0.0], atol=0.03)
    walk = np.cumsum(rng.normal(size=(20, 300)), axis=1) + np.arange(300) * 0.5
    assert np.all(spectrum.max_root_modulus(spectrum.fit_ar(walk, 0, 300)) <= spectrum.MAX_ROOT + 1e-9)


def test_ar_irf_is_the_filter_impulse_response():
    phi = np.array([[0.5, 0.2, -0.1], [0.9, 0.0, 0.0]])
    impulse = np.zeros(50); impulse[0] = 1.0
    want = np.stack([lfilter([1.0], np.r_[1.0, -p], impulse) for p in phi])
    assert np.allclose(spectrum.ar_irf(phi, 50), want)


def test_matched_layer_can_use_an_ar1_fit(world):
    d, dz = world
    one = laws.Dither(dz.keys, dz.beacons, d["U"], A0, P.private_window, P.irf_len, P.prf_mapping,
                      P.matched_init, ar_order=1)
    assert one.phi.shape == (P.n_persons, 1) and np.all(np.abs(one.phi) <= spectrum.MAX_ROOT + 1e-9)
    (_, a) = one.design("matched", D).streams[-1]
    assert np.allclose(a[:, 0] ** 2 * one.unit_var, D)
    assert np.allclose(a[:, 1], a[:, 0] * one.phi[:, 0])


def test_transmit_is_integer_and_clipped_to_three_bpm(world):
    d, dz = world
    U = d["U"]
    xi = dz.design("twolayer", 8.0).xi
    raw = laws.transmit(U, xi, clip=None)
    assert np.array_equal(raw, U + np.rint(xi))
    assert np.abs(raw - U).max() > 3
    Up = laws.transmit(U, xi)
    assert np.abs(Up - U).max() == 3
    assert np.array_equal(Up, np.rint(Up))
    assert np.array_equal(Up[:, :A0], U[:, :A0])
    inside = np.abs(np.rint(xi)) <= 3
    assert np.array_equal(Up[inside], raw[inside])
    assert laws.DEFAULT_CLIP == 3


def test_distortion_stats(world):
    _, dz = world
    xi = dz.design("twolayer", D).xi
    s = laws.distortion_stats(xi, A0)
    assert s["max_abs"] <= 3 and 0.5 < s["realised_mse"] < 0.65
    assert 0.4 < s["frac_days_changed"] < 0.55
    big = dz.design("twolayer", 8.0).xi
    assert laws.distortion_stats(big, A0)["days_clipped"] > 0
    assert laws.distortion_stats(big, A0, clip=None)["days_clipped"] == 0
    assert laws.distortion_stats(big, A0, clip=None)["max_abs"] > 3


def test_unknown_design_is_rejected(world):
    _, dz = world
    with pytest.raises(ValueError):
        dz.design("spike", D)


def test_same_keys_and_beacons_give_the_same_dither(world):
    d, dz = world
    again = laws.Dither(dz.keys, dz.beacons, d["U"], A0, P.private_window, P.irf_len, P.prf_mapping,
                        P.matched_init)
    assert np.array_equal(again.design("twolayer", D).xi, dz.design("twolayer", D).xi)
    other = laws.Dither(dz.keys[::-1], dz.beacons, d["U"], A0, P.private_window, P.irf_len, P.prf_mapping,
                        P.matched_init)
    assert not np.array_equal(other.eta_w, dz.eta_w)


@pytest.fixture(scope="module")
def start_worlds():
    p = SimParams(seed=8, n_persons=400, audit_days=120, horizons=(120,))
    rng = np.random.default_rng(p.seed)
    d = streams.generate(rng, p.n_persons, p.n_days, A0)
    keys, beacons = laws.draw_keys_and_beacons(rng, p.n_persons, p.n_days)
    make = lambda init: laws.Dither(keys, beacons, d["U"], A0, p.private_window, p.irf_len,
                                    p.prf_mapping, init)
    return make("stationary"), make("zero")


def test_stationary_start_gives_the_full_variance_from_day_one(start_worlds):
    stat, zero = start_worlds
    xs, xz = stat.design("matched", D).xi, zero.design("matched", D).xi
    first_week = slice(A0, A0 + 7)
    assert abs((xs[:, first_week] ** 2).mean() / D - 1.0) < 0.15
    assert (xz[:, first_week] ** 2).mean() / D < 0.85
    assert abs((xs[:, A0] ** 2).mean() / D - 1.0) < 0.2
    assert (xz[:, A0] ** 2).mean() / D < 0.7


def test_start_mode_changes_only_the_matched_path(start_worlds):
    stat, zero = start_worlds
    assert np.array_equal(stat.eta_w, zero.eta_w) and np.array_equal(stat.eta_m, zero.eta_m)
    assert np.array_equal(stat.phi, zero.phi)
    for name in laws.DESIGNS:
        assert np.array_equal(stat.design(name, D).zeta, zero.design(name, D).zeta)
    assert np.array_equal(stat.design("white", D).xi, zero.design("white", D).xi)
    assert not np.array_equal(stat.design("matched", D).xi, zero.design("matched", D).xi)
    assert np.all(stat.xm_unit[:, :A0] == 0)


def test_burn_in_component_decays_and_is_independent_of_audit_innovations(start_worlds):
    stat, zero = start_worlds
    extra = stat.xm_unit - zero.xm_unit
    t = np.arange(A0 + 3, extra.shape[1])
    pred = sum(stat.phi[:, j:j + 1] * extra[:, t - 1 - j] for j in range(3))
    assert np.allclose(extra[:, t], pred, atol=1e-9)
    bound = 4 / np.sqrt(extra[:, A0:A0 + 30].size)
    for eta in (stat.eta_m, stat.eta_w):
        assert abs(np.corrcoef(extra[:, A0:A0 + 30].ravel(), eta[:, A0:A0 + 30].ravel())[0, 1]) < bound
    assert (extra[:, -1] ** 2).mean() < (extra[:, A0] ** 2).mean()


def test_burn_in_innovations_are_keyed_and_standard_normal():
    from scipy import stats as st
    from healthtwin.dither.prf import prf_normals, prf_normals_for_labels
    rng = np.random.default_rng(3)
    keys = [rng.bytes(32) for _ in range(20)]; beacon = rng.bytes(32)
    labels = [laws.LABEL_MATCHED_INIT + j.to_bytes(2, "big") for j in range(1500)]
    eta = prf_normals_for_labels(keys, beacon, labels)
    assert eta.shape == (20, 1500) and st.kstest(eta.ravel(), "norm").pvalue > 0.01
    assert np.array_equal(eta, prf_normals_for_labels(keys, beacon, labels))
    assert eta[3, 7] == prf_normals([keys[3]], [beacon], labels[7])[0, 0]
    assert len(set(labels)) == 1500
    other = prf_normals_for_labels(keys, rng.bytes(32), labels)
    assert not np.array_equal(eta, other)


def test_unknown_start_mode_is_rejected(world):
    d, dz = world
    with pytest.raises(ValueError):
        laws.Dither(dz.keys, dz.beacons, d["U"], A0, P.private_window, P.irf_len, P.prf_mapping, "warm")
