import math

import numpy as np
import pytest

from healthtwin.config import SimParams
from healthtwin.dither import laws
from healthtwin.eproc.alarm import mixture_daily_multiplier
from healthtwin.eproc.private import IU0, IUB, PrivateCache, feats_private, private_test
from healthtwin.eproc.public import PublicCache, public_test
from healthtwin.gen import services, streams

BUDGET = 0.5
WINDOW = 35
STRONG_USE = 2.0
NULL_CELLS = [(kind, design) for kind in services.HONEST_KINDS for design in laws.DESIGNS]


def run_cells(n_persons: int, audit_days: int, seed: int) -> dict:
    p = SimParams(seed=seed, n_persons=n_persons, audit_days=audit_days, horizons=(audit_days,),
                  private_window=WINDOW, private_windows=(WINDOW,), private_primary_window=WINDOW,
                  population="reference", innovation_source="vrf")
    rng = np.random.default_rng(p.seed)
    d = streams.generate(rng, p.n_persons, p.n_days, p.warmup_days)
    mU, medU = streams.warmup_stats(d["U"], p.warmup_days)
    dz = laws.Dither.from_rng(rng, d["U"], p)
    assert dz.source == "vrf" and len(dz.proofs) == n_persons
    cache = PublicCache(d, p)
    XP, ub = feats_private(d, mU, medU, p.lag_groups)
    pcache = PrivateCache.from_features(XP, ub, IU0, IUB, p, WINDOW)
    out: dict = {"n": n_persons, "days": audit_days}
    for design in laws.DESIGNS:
        des = dz.design(design, BUDGET, window=WINDOW)
        Up = laws.transmit(d["U"], des.xi)
        for kind in services.HONEST_KINDS + ("cheat_same",):
            rho2 = STRONG_USE if kind == "cheat_same" else p.rho2_moderate
            y = services.service(kind, d, Up, np.random.default_rng(100), mU, p.warmup_days, rho2=rho2)
            pub = public_test(y, cache, des.zeta, keep_paths=True)
            priv = private_test(y, pcache, des.streams, keep_increments=True)
            out[(kind, design)] = dict(
                public_mix=mixture_daily_multiplier(pub.increments).mean(1), public_first=pub.first_alarm,
                private_mix=mixture_daily_multiplier(priv.increments).mean(1), private_first=priv.first_alarm)
    return out


def mean_and_se(per_person: np.ndarray) -> tuple[float, float]:
    return float(per_person.mean()), float(per_person.std(ddof=1) / math.sqrt(per_person.size))


def check_null(cells: dict, kind: str, design: str) -> None:
    cell, n = cells[(kind, design)], cells["n"]
    bound = 0.05 + 2 * math.sqrt(0.05 * 0.95 / n)
    for tier in ("public", "private"):
        mean, se = mean_and_se(cell[f"{tier}_mix"])
        assert abs(mean - 1.0) <= 3 * se, f"{kind}|{design}|{tier}: mean multiplier {mean:.6f}, SE {se:.6f}"
        rate = float(np.mean(np.isfinite(cell[f"{tier}_first"])))
        assert rate <= bound, f"{kind}|{design}|{tier}: false-alarm rate {rate:.4f}"


@pytest.fixture(scope="module")
def cells():
    return run_cells(n_persons=240, audit_days=150, seed=20261301)


@pytest.mark.parametrize("kind,design", NULL_CELLS)
def test_vrf_innovations_keep_both_tiers_exact(cells, kind, design):
    check_null(cells, kind, design)


@pytest.mark.parametrize("design", laws.DESIGNS)
def test_vrf_negative_control_strong_same_day_use_is_noticed(cells, design):
    cell = cells[("cheat_same", design)]
    for tier in ("public", "private"):
        mean, se = mean_and_se(cell[f"{tier}_mix"])
        assert mean - 1.0 > 5 * se, f"{design}|{tier}: mean multiplier {mean:.6f}, SE {se:.6f}"
    assert float(np.mean(np.isfinite(cell["private_first"]))) > 0.25


@pytest.fixture(scope="module")
def cells_one_year():
    return run_cells(n_persons=1000, audit_days=365, seed=20261302)


@pytest.mark.slow
@pytest.mark.parametrize("kind,design", NULL_CELLS)
def test_vrf_exactness_over_one_year(cells_one_year, kind, design):
    check_null(cells_one_year, kind, design)
