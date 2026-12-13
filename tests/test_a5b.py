import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from healthtwin.attacks import framing
from healthtwin.config import SimParams, load_params
from healthtwin.dither import laws
from healthtwin.gen import services
from healthtwin.simulate import build_world

ROOT = Path(__file__).resolve().parents[1]
KINDS = tuple(framing.USE_LAGS)


@pytest.fixture(scope="module")
def small():
    p = SimParams(seed=17, n_persons=12, audit_days=300, horizons=(300,))
    world = build_world(p)
    return world, world.design("twolayer", 0.5)


def late(world, des, kind, delay, **kw):
    return framing.a5b_late_traces(world.d, world.U, des.Up, world.mU, world.params.warmup_days, kind, delay, **kw)


def test_the_lags_are_those_the_services_read(small):
    world, _ = small
    n = world.U.shape[1]
    for kind, (first, last) in framing.USE_LAGS.items():
        x = np.zeros((1, n)); x[0, 250] = 1.0
        moved = np.flatnonzero(services.USES[kind](x)[0]) - 250
        assert moved.tolist() == list(range(first, last + 1)), kind


@pytest.mark.parametrize("kind", KINDS)
def test_known_shift_is_the_sum_over_the_lags_that_are_old_enough(small, kind):
    rng = np.random.default_rng(3)
    A0 = 60
    shift = np.zeros((2, 200)); shift[:, A0:] = rng.integers(-3, 4, size=(2, 200 - A0))
    first, last = framing.USE_LAGS[kind]
    for delay in (0, 1, 2, 6, 7, 28, 29, 120):
        got = framing.known_shift_in_use(shift, kind, delay, A0)
        want = np.zeros_like(shift)
        for t in range(200):
            for k in range(max(first, delay), last + 1):
                if t - k >= 0:
                    want[:, t] += shift[:, t - k]
        assert np.allclose(got, want / (last - first + 1), atol=1e-12), (kind, delay)
        if delay > last:
            assert not got.any()
    with pytest.raises(ValueError, match="warm-up"):
        framing.known_shift_in_use(shift, "cheat_mean28", 1, 20)


@pytest.mark.parametrize("kind", KINDS)
def test_sealed_and_late_enough_services_are_exactly_the_ordinary_cheating_service(small, kind):
    world, des = small
    A0 = world.params.warmup_days
    sealed = services.service(kind, world.d, des.Up, np.random.default_rng(4), world.mU, A0)
    oldest = framing.USE_LAGS[kind][1]
    assert np.array_equal(late(world, des, kind, None).y, sealed)
    for delay in (oldest + 1, oldest + 30, 400):
        assert np.array_equal(late(world, des, kind, delay).y, sealed)
    assert not np.array_equal(late(world, des, kind, oldest).y, sealed) or oldest == 0


@pytest.mark.parametrize("kind", KINDS)
def test_a_service_that_knows_every_trace_in_its_window_uses_the_true_field(small, kind):
    world, des = small
    A0 = world.params.warmup_days
    blind = services.service(kind, world.d, world.U, np.random.default_rng(4), world.mU, A0)
    first = framing.USE_LAGS[kind][0]
    for delay in range(first + 1):
        y = late(world, des, kind, delay).y
        assert np.allclose(y, blind, atol=1e-10)
        if kind in ("cheat_same", "cheat_lag1"):
            assert np.array_equal(y, blind)
    assert not np.array_equal(des.Up, world.U)


def test_what_stays_in_the_use_is_the_dither_of_the_fresh_days_only(small):
    world, des = small
    A0, T = world.params.warmup_days, world.params.audit_days
    shift = des.Up - world.U
    kind, delay = "cheat_mean28", 7
    b = services.use_scale(world.d["U"], kind, 0.5, A0)
    blind = services.service(kind, world.d, world.U, np.random.default_rng(4), world.mU, A0)
    left = (late(world, des, kind, delay).y - blind) / b
    want = sum(np.roll(shift, k, axis=1) for k in range(1, delay)) / 28
    assert np.allclose(left[:, A0 + 30:A0 + T], want[:, A0 + 30:A0 + T], atol=1e-9)


@pytest.mark.parametrize("kind", KINDS)
def test_the_prediction_of_the_strong_service_is_what_old_innovations_carry(small, kind):
    world, _ = small
    dz, A0 = world.dz, world.params.warmup_days
    first, last = framing.USE_LAGS[kind]
    for delay in (1, 7, 30, 120):
        pred = framing.predicted_shift_in_use(dz, "twolayer", 0.5, kind, delay, A0)
        assert not pred[:, :A0].any()
        if delay <= first:
            assert not pred.any()
        for i, t in ((1, A0 + 140), (7, A0 + 290)):
            scale = np.sqrt(0.5 * 0.5 / dz.unit_var[i])
            want = 0.0
            for k in range(first, min(last, delay - 1) + 1):
                s = t - k
                unknown = sum(dz.irf_long[i, j] * dz.eta_m[i, s - j] for j in range(delay - k))
                want += scale * (dz.xm_unit[i, s] - unknown)
            assert pred[i, t] == pytest.approx(want / (last - first + 1), abs=1e-9), (kind, delay)
    assert not framing.predicted_shift_in_use(dz, "white", 0.5, kind, 7, A0).any()


def test_the_strong_service_leaves_less_dither_in_its_use_and_only_fresh_innovations(small):
    world, des = small
    A0, T = world.params.warmup_days, world.params.audit_days
    audit = slice(A0 + 150, A0 + T)
    for kind, delay in (("cheat_same", 1), ("cheat_lag1", 7), ("cheat_mean7", 7), ("cheat_mean28", 7)):
        b = services.use_scale(world.d["U"], kind, 0.5, A0)
        blind = services.service(kind, world.d, world.U, np.random.default_rng(4), world.mU, A0)
        plain = (late(world, des, kind, delay).y - blind) / b
        pred = framing.predicted_shift_in_use(world.dz, "twolayer", 0.5, kind, delay, A0)
        strong = (late(world, des, kind, delay, predicted=pred).y - blind) / b
        assert strong[:, audit].var() < plain[:, audit].var(), kind
        old = np.roll(world.dz.eta_m, delay + 3, axis=1)[:, audit].ravel()
        assert abs(np.corrcoef(strong[:, audit].ravel(), old)[0, 1]) < 4 / np.sqrt(old.size)
    with pytest.raises(ValueError, match="A5b is defined for"):
        late(world, des, "cheat_insurer", 1)


@pytest.fixture(scope="module")
def experiment():
    sys.path.insert(0, str(ROOT / "experiments"))
    try:
        spec = importlib.util.spec_from_file_location("a5b_disclosure", ROOT / "experiments" / "a5b_disclosure.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(ROOT / "experiments"))
    params, doc = load_params(ROOT / "configs" / "quick.toml")
    return module, module.run(params, doc["e3"]["design"], doc["e3"]["budget_bpm2"])


def test_the_sealed_rows_are_the_cells_of_experiment_e2(experiment):
    _, res = experiment
    e2 = json.loads((ROOT / "results" / "quick" / "e2_frontier.json").read_text())["package_profile"]["power"]
    for kind in ("cheat_lag1", "cheat_mean7", "cheat_mean28", "cheat_same"):
        for label in ("private", "private_k35", "public"):
            assert res["cells"][f"{kind}|sealed|{label}"] == e2[f"D=0.5|{kind}|twolayer|{label}"], (kind, label)


def test_a_delay_longer_than_the_memory_of_the_service_changes_nothing(experiment):
    module, res = experiment
    c = res["cells"]
    assert module.DELAYS == (1, 7, 30, 120)
    for kind, harmless in (("cheat_lag1", (7, 30, 120)), ("cheat_mean7", (7, 30, 120)), ("cheat_mean28", (30, 120))):
        for delay in harmless:
            for label in ("private", "private_k35", "public"):
                assert c[f"{kind}|d{delay}|plain|{label}"] == c[f"{kind}|sealed|{label}"], (kind, delay, label)


def test_a_short_delay_hides_delayed_use_from_the_private_tier(experiment):
    _, res = experiment
    c, last = res["cells"], "by_730d"
    n = res["setup"]["n_persons"]
    noise = 0.05 + 2 * (0.05 * 0.95 / n) ** 0.5
    for key in ("cheat_lag1|d1|plain", "cheat_lag1|d0", "cheat_mean28|d1|plain", "cheat_mean28|d0", "cheat_same|d0"):
        assert c[f"{key}|private"][last] <= noise, key
    assert c["cheat_lag1|sealed|private"][last] > 0.5 and c["cheat_same|sealed|private"][last] > 0.5
    assert c["cheat_mean28|d7|plain|private"][last] < c["cheat_mean28|sealed|private"][last]
    for kind, delay in (("cheat_same", 1), ("cheat_lag1", 7), ("cheat_mean7", 7)):
        assert c[f"{kind}|d{delay}|strong|private"][last] <= c[f"{kind}|d{delay}|plain|private"][last], kind


def test_the_table_has_one_row_per_service_and_delay(experiment):
    module, res = experiment
    rows = module.table_rows(res)
    assert len(rows) == 4 * (1 + len(module.DELAYS) + 1)
    assert [r["delay"] for r in rows[:6]] == ["sealed", "1 d", "7 d", "30 d", "120 d", "0 d (key leaked)"]
    assert rows[0]["private_strong"] is None and rows[1]["private_strong"] is not None
