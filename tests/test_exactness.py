import math

import numpy as np
import pytest

from healthtwin.config import SimParams
from healthtwin.dither import laws
from healthtwin.eproc.alarm import mixture_daily_multiplier
from healthtwin.eproc.feedback_check import feedback_check
from healthtwin.eproc.private import (IU0, IUB, PrivateCache, feats_private, private_test,
                                      union_first_alarm)
from healthtwin.eproc.public import PublicCache, public_test
from healthtwin.gen import services, streams

N_PERSONS = 2000
BATCH = 500
BUDGET = 0.5
HONEST = services.HONEST_KINDS + ("honest_display_feedback",)
NULL_CELLS = [(kind, design) for kind in HONEST for design in laws.DESIGNS]


WINDOWS = SimParams().private_windows
LEAK = "regress_on_transmitted"


def private_caches(d, mU, medU, p) -> dict:
    XP, ub = feats_private(d, mU, medU, p.lag_groups)
    return {K: PrivateCache.from_features(XP, ub, IU0, IUB, p, K) for K in WINDOWS}


def run_cells(audit_days: int, horizons: tuple[int, ...], seed: int) -> dict:
    acc: dict = {}

    def add(kind, design, res):
        cell = acc.setdefault((kind, design), {"mix": [], "comp": [], "first": []})
        cell["mix"].append(mixture_daily_multiplier(res.increments).mean(1))
        cell["comp"].append(np.exp(res.increments).mean(2))
        cell["first"].append(res.first_alarm)

    def add_private(key, results, alpha):
        cell = acc.setdefault(("private",) + key, {"union": [], **{f"mix{K}": [] for K in results},
                                                   **{f"first{K}": [] for K in results}})
        for K, res in results.items():
            cell[f"mix{K}"].append(mixture_daily_multiplier(res.increments).mean(1))
            cell[f"first{K}"].append(res.first_alarm)
        cell["union"].append(union_first_alarm(list(results.values()), alpha))

    for b in range(N_PERSONS // BATCH):
        p = SimParams(seed=seed + b, n_persons=BATCH, audit_days=audit_days, horizons=horizons)
        rng = np.random.default_rng(p.seed)
        d = streams.generate(rng, p.n_persons, p.n_days, p.warmup_days)
        mU, medU = streams.warmup_stats(d["U"], p.warmup_days)
        dz = laws.Dither.from_rng(rng, d["U"], p)
        cache = PublicCache(d, p)
        pcache = private_caches(d, mU, medU, p)
        designs = {name: dz.design(name, BUDGET) for name in laws.DESIGNS}
        pstreams = {name: {K: dz.design(name, BUDGET, window=K).streams for K in WINDOWS}
                    for name in laws.DESIGNS}
        for kind in services.HONEST_KINDS + ("cheat_same",):
            for name, des in designs.items():
                Up = laws.transmit(d["U"], des.xi)
                y = services.service(kind, d, Up, np.random.default_rng(100 + b), mU, p.warmup_days)
                add(kind, name, public_test(y, cache, des.zeta, keep_paths=True))
                add_private((kind, name), {K: private_test(y, pcache[K], pstreams[name][K],
                                                           keep_increments=True) for K in WINDOWS}, p.alpha)
        for name, des in designs.items():
            Up = laws.transmit(d["U"], des.xi)
            y, d2 = services.tips_feedback(d, Up, np.random.default_rng(200 + b), p.warmup_days)
            add("honest_display_feedback", name,
                public_test(y, PublicCache(d2, p), des.zeta, keep_paths=True))
            c2 = private_caches(d2, mU, medU, p)
            add_private(("honest_display_feedback", name),
                        {K: private_test(y, c2[K], pstreams[name][K], keep_increments=True)
                         for K in WINDOWS}, p.alpha)
            del c2
        junk = np.random.default_rng(300 + b)
        A0 = p.warmup_days
        d_bad = dict(d)
        d_bad["steps"] = d["steps"].copy(); d_bad["steps"][:, :A0] = junk.uniform(300, 30000, size=(BATCH, A0))
        d_bad["sleep"] = d["sleep"].copy(); d_bad["sleep"][:, :A0] = junk.uniform(0, 900, size=(BATCH, A0))
        bad_cache = PublicCache(d_bad, p)
        for name, des in designs.items():
            y = services.service("honest_coach", d, laws.transmit(d["U"], des.xi), np.random.default_rng(100 + b),
                                 mU, p.warmup_days)
            y[:, :A0] = junk.normal(0, 5, size=(BATCH, A0))
            add("warmup_corrupted", name, public_test(y, bad_cache, des.zeta, keep_paths=True))
        for name in laws.DESIGNS:
            chk = feedback_check(d, mU, medU, pstreams[name][35], p)
            acc.setdefault(("feedback", name), {"first": []})["first"].append(chk.first_alarm)
        Up = laws.transmit(d["U"], designs["twolayer"].xi)
        leak_cache = PrivateCache(dict(d, U=Up), mU, medU, p, 35)
        for kind in ("honest_own_sensor", "cheat_same"):
            y = services.service(kind, d, Up, np.random.default_rng(100 + b), mU, p.warmup_days)
            add_private((LEAK, kind), {35: private_test(y, leak_cache, pstreams["twolayer"][35],
                                                        keep_increments=True)}, p.alpha)
    return {key: {k: np.concatenate(v, axis=1 if k == "comp" else 0) for k, v in cell.items()}
            for key, cell in acc.items()}


def mean_and_se(per_person: np.ndarray) -> tuple[float, float]:
    return float(per_person.mean()), float(per_person.std(ddof=1) / math.sqrt(per_person.size))


def check_multiplier_mean_is_one(cells: dict, kind: str, design: str) -> None:
    mean, se = mean_and_se(cells[(kind, design)]["mix"])
    assert abs(mean - 1.0) <= 3 * se, f"{kind}|{design}: mean multiplier {mean:.6f}, SE {se:.6f}"


def check_false_alarm_rate(cells: dict, kind: str, design: str, horizons: tuple[int, ...]) -> None:
    first = cells[(kind, design)]["first"]
    assert first.size == N_PERSONS
    bound = 0.05 + 2 * math.sqrt(0.05 * 0.95 / N_PERSONS)
    for h in horizons:
        rate = float(np.mean(first < h))
        assert rate <= bound, f"{kind}|{design}: false-alarm rate {rate:.4f} by day {h}"


HORIZONS_2Y = (365, 730)


@pytest.fixture(scope="module")
def cells_2y():
    return run_cells(audit_days=730, horizons=HORIZONS_2Y, seed=20261201)


@pytest.mark.parametrize("kind,design", NULL_CELLS)
def test_public_daily_multiplier_has_mean_one(cells_2y, kind, design):
    check_multiplier_mean_is_one(cells_2y, kind, design)


@pytest.mark.parametrize("kind,design", NULL_CELLS)
def test_public_false_alarm_rate_is_at_most_alpha(cells_2y, kind, design):
    check_false_alarm_rate(cells_2y, kind, design, HORIZONS_2Y)


def test_public_component_multipliers_have_mean_one(cells_2y):
    comp = cells_2y[("honest_coach", "twolayer")]["comp"]
    assert comp.shape == (len(SimParams().public_lambdas), N_PERSONS)
    for lam, per_person in zip(SimParams().public_lambdas, comp):
        mean, se = mean_and_se(per_person)
        assert abs(mean - 1.0) <= 3 * se, f"lambda {lam}: mean multiplier {mean:.6f}, SE {se:.6f}"


@pytest.mark.parametrize("design", laws.DESIGNS)
def test_negative_control_cheating_service_is_noticed(cells_2y, design):
    mean, se = mean_and_se(cells_2y[("cheat_same", design)]["mix"])
    assert mean - 1.0 > 5 * se
    rate = float(np.mean(cells_2y[("cheat_same", design)]["first"] < 730))
    assert rate > 0.25


HORIZONS_5Y = (365, 730, 1825)


@pytest.fixture(scope="module")
def cells_5y():
    return run_cells(audit_days=1825, horizons=HORIZONS_5Y, seed=20270101)


@pytest.mark.slow
@pytest.mark.parametrize("kind,design", NULL_CELLS)
def test_public_exactness_over_five_years(cells_5y, kind, design):
    check_multiplier_mean_is_one(cells_5y, kind, design)
    check_false_alarm_rate(cells_5y, kind, design, HORIZONS_5Y)


FA_BOUND = 0.05 + 2 * math.sqrt(0.05 * 0.95 / N_PERSONS)
PRIVATE_NULL_CELLS = [(kind, design) for kind in services.HONEST_KINDS for design in laws.DESIGNS]


def check_private_multiplier_mean_is_one(cells: dict, kind: str, design: str) -> None:
    cell = cells[("private", kind, design)]
    for K in WINDOWS:
        mean, se = mean_and_se(cell[f"mix{K}"])
        assert abs(mean - 1.0) <= 3 * se, f"{kind}|{design}|K={K}: mean multiplier {mean:.6f}, SE {se:.6f}"


def check_private_false_alarm_rate(cells: dict, kind: str, design: str, horizons) -> None:
    cell = cells[("private", kind, design)]
    assert cell["union"].size == N_PERSONS
    for h in horizons:
        for label in [f"first{K}" for K in WINDOWS] + ["union"]:
            rate = float(np.mean(cell[label] < h))
            assert rate <= FA_BOUND, f"{kind}|{design}|{label}: false-alarm rate {rate:.4f} by day {h}"


@pytest.mark.parametrize("kind,design", PRIVATE_NULL_CELLS)
def test_private_daily_multiplier_has_mean_one(cells_2y, kind, design):
    check_private_multiplier_mean_is_one(cells_2y, kind, design)


@pytest.mark.parametrize("kind,design", PRIVATE_NULL_CELLS)
def test_private_false_alarm_rate_is_at_most_alpha(cells_2y, kind, design):
    check_private_false_alarm_rate(cells_2y, kind, design, HORIZONS_2Y)


@pytest.mark.parametrize("design", laws.DESIGNS)
def test_private_two_window_rule_never_alarms_before_a_single_window_would(cells_2y, design):
    cell = cells_2y[("private", "cheat_same", design)]
    assert np.all(cell["union"] >= np.minimum(cell["first35"], cell["first120"]))


@pytest.mark.parametrize("design", laws.DESIGNS)
def test_private_negative_control_cheating_service_is_noticed(cells_2y, design):
    cell = cells_2y[("private", "cheat_same", design)]
    for K in WINDOWS:
        mean, se = mean_and_se(cell[f"mix{K}"])
        assert mean - 1.0 > 5 * se
    assert float(np.mean(cell["union"] < 730)) > 0.5


def test_regressing_on_the_transmitted_field_breaks_the_test(cells_2y):
    leak = cells_2y[("private", LEAK, "honest_own_sensor")]
    mean, se = mean_and_se(leak["mix35"])
    assert abs(mean - 1.0) > 5 * se
    proper = float(np.mean(cells_2y[("private", "cheat_same", "twolayer")]["first35"] < 730))
    leaky = float(np.mean(cells_2y[("private", LEAK, "cheat_same")]["first35"] < 730))
    assert proper > 0.5 and leaky < proper / 4


@pytest.mark.parametrize("design", laws.DESIGNS)
def test_private_stress_display_feedback_false_alarms(cells_2y, design):
    check_private_false_alarm_rate(cells_2y, "honest_display_feedback", design, HORIZONS_2Y)


@pytest.mark.slow
@pytest.mark.parametrize("kind,design", PRIVATE_NULL_CELLS)
def test_private_exactness_over_five_years(cells_5y, kind, design):
    check_private_multiplier_mean_is_one(cells_5y, kind, design)
    check_private_false_alarm_rate(cells_5y, kind, design, HORIZONS_5Y)


@pytest.mark.parametrize("design", laws.DESIGNS)
def test_feedback_check_false_flag_rate_is_at_most_alpha(cells_2y, design):
    first = cells_2y[("feedback", design)]["first"]
    assert first.size == N_PERSONS
    for h in HORIZONS_2Y:
        assert float(np.mean(first < h)) <= FA_BOUND


def corrupted_warmup_cell(seed: int, n_persons: int, audit_days: int = 730) -> dict:
    p = SimParams(seed=seed, n_persons=n_persons, audit_days=audit_days, horizons=(audit_days,))
    A0 = p.warmup_days
    rng = np.random.default_rng(seed)
    d = streams.generate(rng, n_persons, p.n_days, A0)
    mU, _ = streams.warmup_stats(d["U"], A0)
    dz = laws.Dither.from_rng(rng, d["U"], p)
    y = services.service("honest_coach", d, d["U"], np.random.default_rng(seed + 1), mU, A0)
    junk = np.random.default_rng(seed + 2)
    d = dict(d)
    d["steps"] = d["steps"].copy(); d["steps"][:, :A0] = junk.uniform(300, 30000, size=(n_persons, A0))
    d["sleep"] = d["sleep"].copy(); d["sleep"][:, :A0] = junk.uniform(0, 900, size=(n_persons, A0))
    y[:, :A0] = junk.normal(0, 5, size=(n_persons, A0))
    cache = PublicCache(d, p)
    out = {}
    for name in laws.DESIGNS:
        res = public_test(y, cache, dz.design(name, BUDGET).zeta, keep_paths=True)
        out[name] = (mixture_daily_multiplier(res.increments).mean(1), res.first_alarm)
    return out


@pytest.mark.parametrize("design", laws.DESIGNS)
def test_corrupted_warmup_records_do_not_break_the_public_tier(cells_2y, design):
    check_false_alarm_rate(cells_2y, "warmup_corrupted", design, HORIZONS_2Y)
    comp = cells_2y[("warmup_corrupted", design)]["comp"]
    for lam, per_person in zip(SimParams().public_lambdas, comp):
        mean, se = mean_and_se(per_person)
        assert abs(mean - 1.0) <= 3 * se, f"{design}, lambda {lam}: mean multiplier {mean:.6f}, SE {se:.6f}"


@pytest.mark.slow
def test_corrupted_warmup_mixture_multiplier_is_unbiased_over_replications():
    reps = [corrupted_warmup_cell(9000 + 10 * i, 500) for i in range(24)]
    for name in laws.DESIGNS:
        z = np.array([(m.mean() - 1.0) / (m.std(ddof=1) / math.sqrt(m.size)) for m, _ in (r[name] for r in reps)])
        assert abs(z.sum() / math.sqrt(len(z))) < 3.0, f"{name}: pooled z {z.sum() / math.sqrt(len(z)):.2f}"
        alarms = np.concatenate([first for _, first in (r[name] for r in reps)])
        assert float(np.mean(alarms < 730)) <= 0.05, name
