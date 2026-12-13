import contextlib

import numpy as np
import pytest

from healthtwin import rolling
from healthtwin.gen import streams


def same(a, b) -> bool:
    return a.shape == b.shape and a.dtype == b.dtype and np.array_equal(a, b)


@pytest.mark.parametrize("name,args", [
    ("lag", (0,)), ("lag", (1,)), ("lag", (7,)),
    ("past_mean", (7,)), ("past_mean", (28,)),
    ("incl_mean", (7,)), ("incl_mean", (28,)),
    ("lag_group_mean", (0, 1)), ("lag_group_mean", (3, 7)), ("lag_group_mean", (28, 36)),
])
def test_rolling_helpers_match(ref, name, args):
    x = np.random.default_rng(0).normal(size=(5, 90))
    assert same(getattr(rolling, name)(x, *args), getattr(ref, name)(x, *args))


def test_ar1_and_episodes_match(ref):
    a = streams.ar1(np.random.default_rng(3), 4, 200, 0.75, 1.5)
    b = ref.ar1(np.random.default_rng(3), 4, 200, 0.75, 1.5)
    assert same(a, b)
    a = streams.episodes(np.random.default_rng(4), 6, 400, 1 / 150, 3, 10)
    b = ref.episodes(np.random.default_rng(4), 6, 400, 1 / 150, 3, 10)
    assert same(a, b)


def test_generate_matches(ref, ref_world, quick_params):
    p = quick_params
    d = streams.generate(np.random.default_rng(p.seed), p.n_persons, p.n_days, p.warmup_days)
    assert set(d) == set(ref_world.d)
    for key in d:
        assert same(d[key], ref_world.d[key]), key


def test_warmup_stats_and_population_match(ref_world, ref_results, quick_params):
    p = quick_params
    mU, medU = streams.warmup_stats(ref_world.U, p.warmup_days)
    assert same(mU, ref_world.mU) and same(medU, ref_world.medU)
    assert streams.population_summary(ref_world.d, p.warmup_days) == ref_results["population"]


BUDGETS = (0.25, 0.5, 1.0)


@pytest.fixture(scope="module")
def pkg_dither(quick_params):
    from healthtwin.dither.laws import Dither
    p = quick_params
    rng = np.random.default_rng(p.seed)
    d = streams.generate(rng, p.n_persons, p.n_days, p.warmup_days)
    return d, Dither.from_rng(rng, d["U"], p)


def test_prf_normals_match(ref):
    from healthtwin.dither.prf import prf_normals
    rng = np.random.default_rng(1)
    keys = [rng.bytes(32) for _ in range(4)]; beacons = [rng.bytes(32) for _ in range(50)]
    for label in (b"white", b"matched"):
        assert same(prf_normals(keys, beacons, label, "ref56"), ref.prf_normals(keys, beacons, label))


def test_fit_ar_and_irf_match(ref, ref_world):
    from healthtwin.dither import spectrum
    phi = spectrum.fit_ar(ref_world.U, 0, ref.A0, p=3)
    assert same(phi, ref.fit_ar(ref_world.U, 0, ref.A0, p=3))
    assert same(spectrum.ar_irf(phi, 200), ref.ar_irf(phi, 200))


def test_dither_streams_match(ref_world, pkg_dither):
    _, dz = pkg_dither
    for name in ("eta_w", "eta_m", "phi", "unit_var", "irf", "xm_unit", "fresh_frac"):
        assert same(getattr(dz, name), getattr(ref_world.dz, name)), name


@pytest.mark.parametrize("budget", BUDGETS)
@pytest.mark.parametrize("name", ["white", "matched", "twolayer"])
def test_dither_designs_match(ref_world, pkg_dither, name, budget):
    _, dz = pkg_dither
    xi, streams_, zeta = dz.design(name, budget)
    rxi, rstreams, rzeta = ref_world.dz.design(name, budget)
    assert same(xi, rxi) and same(zeta, rzeta)
    assert len(streams_) == len(rstreams)
    for (eta, a), (reta, ra) in zip(streams_, rstreams):
        assert same(eta, reta) and same(a, ra)


def test_unclipped_transmit_and_distortion_match(ref_world, ref_results, pkg_dither, quick_params):
    from healthtwin.dither import laws
    d, dz = pkg_dither
    for budget in BUDGETS:
        for name in ("white", "matched", "twolayer"):
            xi = dz.design(name, budget).xi
            assert same(laws.transmit(d["U"], xi, clip=None), ref_world.U + np.rint(xi))
            got = laws.distortion_stats(xi, quick_params.warmup_days, clip=None)
            assert got.pop("days_clipped") == 0
            assert got == ref_results["distortion"][f"D={budget}|{name}"]


ALL_KINDS = ("honest_coach", "honest_insurer", "honest_own_sensor", "honest_weather",
             "cheat_same", "cheat_lag1", "cheat_mean7", "cheat_mean28", "cheat_insurer")


@pytest.fixture(scope="module")
def transmitted(ref_world):
    xi, _, _ = ref_world.dz.design("twolayer", 0.5)
    return ref_world.U + np.rint(xi)


def test_tier_and_coach_match(ref, ref_world):
    from healthtwin.gen import services
    assert same(services.tier(ref_world.d["steps"]), ref.tier(ref_world.d["steps"]))
    a = services.coach_decl(ref_world.d, np.random.default_rng(8))
    assert same(a, ref.coach_decl(ref_world.d, np.random.default_rng(8)))


@pytest.mark.parametrize("rho2", [0.5, 0.1])
@pytest.mark.parametrize("kind", ALL_KINDS)
def test_services_match(ref, ref_world, transmitted, quick_params, kind, rho2):
    from healthtwin.gen import services
    w = ref_world
    got = services.service(kind, w.d, transmitted, np.random.default_rng(4), w.mU,
                           quick_params.warmup_days, rho2=rho2)
    want = ref.service(kind, w.d, transmitted, np.random.default_rng(4), w.mU, rho2=rho2)
    assert same(got, want)


@pytest.mark.parametrize("kind", ["cheat_same", "cheat_lag1", "cheat_mean7", "cheat_mean28"])
def test_use_scale_matches(ref, ref_world, quick_params, kind):
    from healthtwin.gen import services
    got = services.use_scale(ref_world.U, kind, 0.5, quick_params.warmup_days)
    assert same(got, ref.use_scale(ref_world.U, kind, 0.5))


def test_tips_feedback_matches(ref, ref_world, transmitted, quick_params):
    from healthtwin.gen import services
    y, d2 = services.tips_feedback(ref_world.d, transmitted, np.random.default_rng(2),
                                   quick_params.warmup_days)
    ry, rd2 = ref.tips_feedback(ref_world.d, transmitted, np.random.default_rng(2))
    assert same(y, ry) and same(d2["steps"], rd2["steps"])


@pytest.fixture(scope="module")
def pkg_cache(ref_world, quick_params):
    from healthtwin.eproc.public import PublicCache
    return PublicCache(ref_world.d, quick_params)


def test_public_features_and_ridge_inverses_match(ref_world, pkg_cache):
    assert same(pkg_cache.XD, ref_world.C.XD)
    assert len(pkg_cache.invD) == len(ref_world.C.invD)
    for a, b in zip(pkg_cache.invD, ref_world.C.invD):
        assert same(a, b)


def test_first_alarm_and_summary_match(ref, quick_params):
    from healthtwin.eproc import alarm
    rng = np.random.default_rng(0)
    paths = np.cumsum(rng.normal(0.05, 0.4, size=(8, 30, 60)), axis=2)
    first = np.full(30, np.inf)
    got = alarm.first_alarm(paths, 28, first, quick_params.alpha)
    assert same(got, ref.first_alarm(paths, 28, first))
    assert np.isfinite(got).any() and not np.isfinite(got).all()
    assert alarm.summarize(got, quick_params.horizons) == ref.summ(got)
    sub = np.arange(30) % 2 == 0
    assert alarm.summarize(got, quick_params.horizons, sub) == ref.summ(got, sub)


@pytest.mark.parametrize("design", ["white", "matched", "twolayer"])
@pytest.mark.parametrize("kind", ALL_KINDS)
def test_public_test_matches(ref, ref_world, pkg_cache, quick_params, kind, design):
    from healthtwin.eproc.public import public_test
    from healthtwin.gen import services
    w = ref_world
    xi, _, zeta = w.dz.design(design, 0.5)
    y = services.service(kind, w.d, w.U + np.rint(xi), np.random.default_rng(4), w.mU,
                         quick_params.warmup_days)
    got = public_test(y, pkg_cache, zeta)
    want = ref.public_test(y, w.C, zeta)
    assert same(got.first_alarm, want)
    if kind == "cheat_same":
        assert np.isfinite(want).mean() > 0.3


def test_public_test_with_display_feedback_matches(ref, ref_world, quick_params):
    from healthtwin.eproc.public import PublicCache, public_test
    from healthtwin.gen import services
    w = ref_world
    xi, _, zeta = w.dz.design("twolayer", 0.5)
    y, d2 = services.tips_feedback(w.d, w.U + np.rint(xi), np.random.default_rng(2),
                                   quick_params.warmup_days)
    got = public_test(y, PublicCache(d2, quick_params), zeta)
    assert same(got.first_alarm, ref.public_test(y, ref.Cache(d2, w.mU, w.medU), zeta))


def test_public_test_with_skip_mask_matches(ref, ref_world, pkg_cache, quick_params):
    from healthtwin.eproc.public import public_test
    from healthtwin.gen import services
    w = ref_world
    _, _, zeta = w.dz.design("twolayer", 0.5)
    withheld = (zeta < -0.5); withheld[:, :quick_params.warmup_days] = False
    y = services.coach_decl(w.d, np.random.default_rng(9)) + 0.5 * (~withheld)
    for mask in (None, ~withheld):
        got = public_test(y, pkg_cache, zeta, valid_mask=mask)
        assert same(got.first_alarm, ref.public_test(y, w.C, zeta, valid_mask=mask))


def test_validity_table_matches_the_committed_reference_results(ref_world, ref_results, pkg_cache,
                                                                quick_params):
    from healthtwin.eproc.alarm import summarize
    from healthtwin.eproc.public import PublicCache, public_test
    from healthtwin.gen import services
    w = ref_world; p = quick_params; val = ref_results["validity_D0.5"]
    for kind in ("honest_coach", "honest_insurer", "honest_own_sensor", "honest_weather"):
        y = services.service(kind, w.d, w.U, np.random.default_rng(1), w.mU, p.warmup_days)
        for design in ("white", "matched", "twolayer"):
            _, _, zeta = w.dz.design(design, 0.5)
            got = summarize(public_test(y, pkg_cache, zeta).first_alarm, p.horizons)
            assert got == val[f"{kind}|{design}|public"], (kind, design)
    for design in ("white", "matched", "twolayer"):
        xi, _, zeta = w.dz.design(design, 0.5)
        y, d2 = services.tips_feedback(w.d, w.U + np.rint(xi), np.random.default_rng(2), p.warmup_days)
        got = summarize(public_test(y, PublicCache(d2, p), zeta).first_alarm, p.horizons)
        assert got == val[f"honest_display_feedback|{design}|public"], design


PRIVATE_KINDS = ("honest_coach", "honest_own_sensor", "cheat_same", "cheat_lag1",
                 "cheat_mean7", "cheat_mean28", "cheat_insurer")


@pytest.fixture(scope="module")
def pkg_private_cache(ref_world, quick_params):
    from healthtwin.eproc.private import PrivateCache
    return PrivateCache(ref_world.d, ref_world.mU, ref_world.medU, quick_params)


def test_private_features_and_ridge_inverses_match(ref_world, pkg_private_cache):
    c = pkg_private_cache
    assert same(c.XP, ref_world.C.XP) and same(c.ub, ref_world.C.ub)
    assert len(c.invP) == len(ref_world.C.invP)
    for a, b in zip(c.invP, ref_world.C.invP):
        assert same(a, b)


def test_private_helpers_match(ref):
    from healthtwin.eproc import private
    rng = np.random.default_rng(0)
    r = rng.normal(size=(6, 300))
    phi, s2 = private.ar_fit(r, 8); rphi, rs2 = ref.ar_fit(r, 8)
    assert same(phi, rphi) and same(s2, rs2)
    assert same(private.whiten(r, phi), ref.whiten(r, phi))
    g = rng.normal(size=(6, 36))
    assert same(private.whiten_irf(g, phi), ref.whiten_irf(g, phi))


@pytest.mark.parametrize("design", ["white", "matched", "twolayer"])
@pytest.mark.parametrize("kind", PRIVATE_KINDS)
def test_private_test_matches_k35(ref, ref_world, pkg_private_cache, pkg_dither, quick_params,
                                  kind, design):
    from healthtwin.eproc.private import private_test
    from healthtwin.gen import services
    w = ref_world
    xi, rstreams, _ = w.dz.design(design, 0.5)
    y = services.service(kind, w.d, w.U + np.rint(xi), np.random.default_rng(4), w.mU,
                         quick_params.warmup_days)
    streams_ = pkg_dither[1].design(design, 0.5).streams
    got = private_test(y, pkg_private_cache, streams_)
    want = ref.private_test(y, w.C, rstreams)
    assert got.K == 35 and same(got.first_alarm, want)
    assert same(got.first_crossing(1 / quick_params.alpha), want)
    if kind == "cheat_same":
        assert np.isfinite(want).mean() > 0.5


@contextlib.contextmanager
def ref_window(ref, K):
    saved = ref.K
    ref.K = K
    try:
        yield
    finally:
        ref.K = saved


@pytest.fixture(scope="module")
def ref_world_k120(ref):
    from types import SimpleNamespace
    with ref_window(ref, 120):
        rng = np.random.default_rng(ref.SEED)
        d = ref.generate(rng, ref.N, ref.n)
        U = d["U"]
        mU = U[:, :ref.A0].mean(1, keepdims=True)
        medU = np.median(U[:, :ref.A0], axis=1, keepdims=True)
        dz = ref.Dither(rng, U)
        C = ref.Cache(d, mU, medU)
    return SimpleNamespace(d=d, U=U, mU=mU, medU=medU, dz=dz, C=C)


@pytest.mark.parametrize("design", ["white", "matched", "twolayer"])
@pytest.mark.parametrize("kind", ["honest_coach", "cheat_same", "cheat_mean7", "cheat_mean28"])
def test_private_test_matches_k120(ref, ref_world_k120, pkg_dither, quick_params, kind, design):
    from healthtwin.eproc.private import PrivateCache, private_test
    from healthtwin.gen import services
    w = ref_world_k120
    assert ref.K == 35
    with ref_window(ref, 120):
        xi, rstreams, _ = w.dz.design(design, 0.5)
    y = services.service(kind, w.d, w.U + np.rint(xi), np.random.default_rng(4), w.mU,
                         quick_params.warmup_days)
    cache = PrivateCache(w.d, w.mU, w.medU, quick_params, K=120)
    des = pkg_dither[1].design(design, 0.5, window=120)
    assert same(des.xi, xi)
    for (eta, a), (reta, ra) in zip(des.streams, rstreams):
        assert same(eta, reta) and same(a, ra)
    got = private_test(y, cache, des.streams)
    with ref_window(ref, 120):
        want = ref.private_test(y, w.C, rstreams)
    assert got.K == 120 and same(got.first_alarm, want)


def test_private_results_match_the_committed_reference_json(ref_world, ref_results, pkg_dither,
                                                            pkg_private_cache, quick_params):
    import json
    from pathlib import Path
    from healthtwin.eproc.alarm import summarize
    from healthtwin.eproc.private import PrivateCache, private_test
    from healthtwin.gen import services
    w = ref_world; p = quick_params; dz = pkg_dither[1]
    frontier = json.loads((Path(__file__).resolve().parents[1] / "results" / "reference" / "quick"
                           / "results_frontier_k120.json").read_text())
    assert frontier["K"] == 120
    c120 = PrivateCache(w.d, w.mU, w.medU, p, K=120)
    for kind in ("cheat_same", "cheat_mean7", "cheat_mean28"):
        for design in ("white", "matched", "twolayer"):
            des35 = dz.design(design, 0.5); des120 = dz.design(design, 0.5, window=120)
            y = services.service(kind, w.d, w.U + np.rint(des35.xi), np.random.default_rng(4), w.mU,
                                 p.warmup_days)
            got35 = summarize(private_test(y, pkg_private_cache, des35.streams).first_alarm, p.horizons)
            assert got35 == ref_results["power"][f"D=0.5|{kind}|{design}|private"], (kind, design)
            got120 = summarize(private_test(y, c120, des120.streams).first_alarm, p.horizons)
            assert got120 == frontier[f"D=0.5|{kind}|{design}|private"], (kind, design)
    for kind in ("honest_coach", "honest_insurer", "honest_own_sensor", "honest_weather"):
        y = services.service(kind, w.d, w.U, np.random.default_rng(1), w.mU, p.warmup_days)
        for design in ("white", "matched", "twolayer"):
            got = summarize(private_test(y, pkg_private_cache, dz.design(design, 0.5).streams).first_alarm,
                            p.horizons)
            assert got == ref_results["validity_D0.5"][f"{kind}|{design}|private"], (kind, design)


@pytest.mark.parametrize("kind", ["honest_own_sensor", "honest_weather", "cheat_same",
                                  "cheat_lag1", "cheat_mean28"])
def test_passive_baseline_matches(ref, ref_world, ref_results, quick_params, kind):
    from healthtwin.eproc.alarm import summarize
    from healthtwin.eproc.passive import passive_drsign
    from healthtwin.gen import services
    w = ref_world
    xi, _, _ = w.dz.design("white", 0.5)
    y = services.service(kind, w.d, w.U + np.rint(xi), np.random.default_rng(3), w.mU,
                         quick_params.warmup_days)
    got = passive_drsign(y, w.U, quick_params)
    assert same(got, ref.passive_drsign(y, w.U))
    assert summarize(got, quick_params.horizons) == ref_results["passive_drsign"][kind]


@pytest.mark.parametrize("kind", ["honest_coach", "cheat_same", "cheat_insurer", "cheat_lag1",
                                  "cheat_mean28"])
def test_crowd_pooling_matches(ref, ref_world, ref_results, pkg_cache, quick_params, kind):
    from healthtwin.eproc import crowd
    from healthtwin.eproc.alarm import summarize
    from healthtwin.eproc.public import public_test
    from healthtwin.gen import services
    w = ref_world
    xi, _, zeta = w.dz.design("twolayer", 0.5)
    y = services.service(kind, w.d, w.U + np.rint(xi), np.random.default_rng(6), w.mU,
                         quick_params.warmup_days)
    res = public_test(y, pkg_cache, zeta, keep_paths=True)
    got = crowd.group_first_alarm(res.increments, 20, quick_params)
    _, want = ref.public_test(y, w.C, zeta, group=20)
    assert same(got, want)
    assert summarize(got, quick_params.horizons) == ref_results["crowd20_public_twolayer_D0.5"][kind]
    path = crowd.pooled_log_e_path(res.increments, np.arange(20))
    day = crowd.first_crossing(path, quick_params.alpha)
    assert day == got[0] or (np.isinf(day) and np.isinf(got[0]))


@pytest.fixture(scope="module")
def attack_setup(ref_world, pkg_dither, quick_params):
    w = ref_world
    des = pkg_dither[1].design("twolayer", 0.5)
    Up = w.U + np.rint(des.xi)
    return w, des, Up, quick_params


def _tiers(ref, w, p, y, d, des, rstreams):
    from healthtwin.eproc.private import PrivateCache, private_test
    from healthtwin.eproc.public import PublicCache, public_test
    assert ref.K == 35
    C = ref.Cache(d, w.mU, w.medU)
    got = (public_test(y, PublicCache(d, p), des.zeta).first_alarm,
           private_test(y, PrivateCache(d, w.mU, w.medU, p), des.streams).first_alarm)
    want = (ref.public_test(y, C, des.zeta), ref.private_test(y, C, rstreams))
    return got, want


def test_attacks_match_the_reference_attack_block(ref, attack_setup, ref_results):
    from healthtwin.attacks import framing
    from healthtwin.eproc.alarm import summarize
    from healthtwin.eproc.public import PublicCache, public_test
    w, des, Up, p = attack_setup
    A0 = p.warmup_days; atk = ref_results["attacks_twolayer_D0.5"]
    _, rstreams, _ = w.dz.design("twolayer", 0.5)
    S = lambda first: summarize(first, p.horizons)

    a0 = framing.a0_control(w.d)
    (pub, priv), (rpub, rpriv) = _tiers(ref, w, p, a0.y, a0.d, des, rstreams)
    assert same(pub, rpub) and same(priv, rpriv)
    assert S(pub) == atk["control_honest_accuser|public"] and S(priv) == atk["control_honest_accuser|private"]

    a1 = framing.a1_naive_timing(w.d, des.zeta, A0)
    (pub, _), (rpub, _) = _tiers(ref, w, p, a1.y, a1.d, des, rstreams)
    assert same(pub, rpub) and S(pub) == atk["A1_naive_timing_sleep_nudge|public"]
    assert a1.notes["mean_abs_sleep_change_min"] == atk["A1_mean_abs_sleep_change_min"]

    a2 = framing.a2_sleep_mimic(w.d, Up, A0)
    (pub, priv), _ = _tiers(ref, w, p, a2.y, a2.d, des, rstreams)
    assert S(pub) == atk["A2_sealed_lag1_mimic|public"] and S(priv) == atk["A2_sealed_lag1_mimic|private"]

    no_cut, cut = framing.a3_evening_walk(w.d, des.zeta, A0)
    (pub, _), _ = _tiers(ref, w, p, no_cut.y, no_cut.d, des, rstreams)
    assert S(pub) == atk["A3_evening_walk_no_cutoff|public"]
    (pub, priv), _ = _tiers(ref, w, p, cut.y, cut.d, des, rstreams)
    assert S(pub) == atk["A3_evening_walk_with_cutoff|public"] and S(priv) == atk["A3_with_cutoff|private"]
    assert no_cut.notes["frac_days_walk"] == atk["A3_frac_days_walk"]

    a4 = framing.a4_withholding(w.d, des.zeta, A0)
    cache = PublicCache(w.d, p)
    assert S(public_test(a4.y, cache, des.zeta).first_alarm) == atk["A4_withhold_pair_all_days|public"]
    assert S(public_test(a4.y, cache, des.zeta, valid_mask=a4.skip_mask).first_alarm) == atk["A4_withhold_skip_missing|public"]
    assert a4.notes["frac_days_withheld"] == atk["A4_frac_days_withheld"]


def test_tier_mimicry_matches_the_supplementary_reference(ref, attack_setup):
    import json
    from pathlib import Path
    from healthtwin.attacks import framing
    from healthtwin.eproc.alarm import summarize
    w, des, Up, p = attack_setup
    extra = json.loads((Path(__file__).resolve().parents[1] / "results" / "reference" / "quick"
                        / "results_extra.json").read_text())
    _, rstreams, _ = w.dz.design("twolayer", 0.5)
    a2 = framing.a2_tier_mimic(w.d, Up, p.warmup_days)
    (pub, priv), (rpub, rpriv) = _tiers(ref, w, p, a2.y, a2.d, des, rstreams)
    assert same(pub, rpub) and same(priv, rpriv)
    assert summarize(priv, p.horizons) == extra["E1_tier_lag1_mimic|private"]
    assert summarize(pub, p.horizons) == extra["E1_tier_lag1_mimic|public"]
    assert a2.notes["mean_abs_step_change"] == extra["E1_mean_abs_step_change"]
    assert a2.notes["frac_days_nudged"] == extra["E1_frac_days_nudged"]
