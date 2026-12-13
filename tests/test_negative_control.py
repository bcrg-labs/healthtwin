import importlib.util
import json
import sys
import tomllib
from pathlib import Path

import numpy as np
import pytest

from healthtwin.config import SimParams, load_params
from healthtwin.eproc.private import IU0, IUB, N_U_BINS, feats_private
from healthtwin.gen import services
from healthtwin.simulate import build_world, run_audit

ROOT = Path(__file__).resolve().parents[1]
KINDS = ("cheat_same", "cheat_mean28")


@pytest.fixture(scope="module")
def module():
    sys.path.insert(0, str(ROOT / "experiments"))
    try:
        spec = importlib.util.spec_from_file_location("negative_control", ROOT / "experiments" / "negative_control.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        sys.path.remove(str(ROOT / "experiments"))
    return mod


@pytest.fixture(scope="module")
def quick(module):
    params, doc = load_params(ROOT / "configs" / "quick.toml")
    return doc, module.run(params, doc["negative_control"])


def test_both_profiles_run_the_main_design_with_the_service_seed_of_e2():
    claims = tomllib.loads((ROOT / "configs" / "claims.toml").read_text())["meta"]
    for name in ("quick", "reproduce"):
        _, doc = load_params(ROOT / "configs" / f"{name}.toml")
        nc = doc["negative_control"]
        assert (nc["design"], nc["budget_bpm2"]) == (claims["main_design"], claims["main_budget_bpm2"])
        assert tuple(nc["kinds"]) == KINDS
        assert nc["service_seed"] == doc["e2"]["service_seed"]


def test_the_correct_set_up_gives_the_cells_of_experiment_e2(quick):
    _, res = quick
    e2 = json.loads((ROOT / "results" / "quick" / "e2_frontier.json").read_text())["package_profile"]["power"]
    for kind in KINDS:
        assert res["cells"][f"{kind}|true_value|private"] == e2[f"D=0.5|{kind}|twolayer|private"], kind


def test_the_results_hold_every_field_the_claims_file_reads(quick):
    _, res = quick
    claim = next(c for c in tomllib.loads((ROOT / "configs" / "claims.toml").read_text())["claim"]
                 if c["id"] == "negative_control")
    assert claim["kind"] == "pre-specified"
    for check in claim["check"]:
        assert check["file"] == "negative_control.json"
        table = res[check["path"]]
        for cell in check["cells"]:
            for stat in check["quick"]:
                assert stat in table[cell], (cell, stat)
    assert res["setup"]["private_window"] == SimParams().private_primary_window == 120
    assert all(v["n"] == res["setup"]["n_persons"] for v in res["cells"].values())


def test_only_the_heart_rate_columns_of_the_prediction_differ():
    p = SimParams(seed=17, n_persons=8, audit_days=300, horizons=(300,))
    world = build_world(p)
    des = world.design("twolayer", 0.5)
    A0 = p.warmup_days
    assert np.array_equal(des.Up[:, :A0], world.U[:, :A0])
    assert not np.array_equal(des.Up[:, A0:], world.U[:, A0:])
    true, ub_true = feats_private(world.d, world.mU, world.medU, p.lag_groups)
    sent, ub_sent = feats_private(dict(world.d, U=des.Up), world.mU, world.medU, p.lag_groups)
    heart = np.zeros(true.shape[2], dtype=bool)
    heart[IU0:IU0 + len(p.lag_groups)] = True
    heart[IUB:IUB + N_U_BINS] = True
    assert np.array_equal(true[:, :, ~heart], sent[:, :, ~heart])
    assert np.array_equal(true[:, :A0], sent[:, :A0]) and np.array_equal(ub_true[:, :A0], ub_sent[:, :A0])
    assert not np.array_equal(true[:, A0:, IU0], sent[:, A0:, IU0])
    assert not np.array_equal(ub_true[:, A0:], ub_sent[:, A0:])


def test_the_correct_set_up_is_the_private_verdict_of_the_package(module):
    p = SimParams(seed=17, n_persons=12, audit_days=400, horizons=(200, 400))
    nc = dict(design="twolayer", budget_bpm2=0.5, kinds=list(KINDS), service_seed=4)
    res = module.run(p, nc)
    world = build_world(p)
    des = world.design("twolayer", 0.5)
    for kind in KINDS:
        y = services.service(kind, world.d, des.Up, np.random.default_rng(4), world.mU, p.warmup_days,
                             rho2=p.rho2_moderate)
        assert res["cells"][f"{kind}|true_value|private"] == run_audit(world, y, des, public=False).summaries()["private"]
    assert set(res["cells"]) == set(res["mean_daily_multiplier"]) == {
        f"{kind}|{setup}|private" for kind in KINDS for setup in module.SETUPS}


def test_the_experiment_needs_the_window_of_the_private_verdict(module):
    p = SimParams(seed=17, n_persons=4, audit_days=100, horizons=(100,))
    with pytest.raises(ValueError, match="does not fit"):
        module.run(p, dict(design="twolayer", budget_bpm2=0.5, kinds=["cheat_same"], service_seed=4))


def test_the_verdict_compares_the_last_horizon_with_the_bound(module):
    def result(shares):
        return {"setup": dict(horizons=[365, 730], kinds=list(shares), bound=0.1063),
                "cells": {f"{k}|sent_value|private": {"by_365d": 0.9, "by_730d": v} for k, v in shares.items()}}

    ok = module.verdict(result({"cheat_same": 0.1063, "cheat_mean28": 0.0}))
    assert ok["horizon"] == "by_730d" and ok["all_within_bound"]
    bad = module.verdict(result({"cheat_same": 0.0, "cheat_mean28": 0.1064}))
    assert not bad["all_within_bound"]
    assert bad["services"]["cheat_same"]["within_bound"] and not bad["services"]["cheat_mean28"]["within_bound"]


def test_the_forbidden_set_up_is_not_an_option_of_the_package():
    import inspect

    from healthtwin import simulate
    assert "U" not in inspect.signature(simulate.run_audit).parameters
    assert "Up" not in inspect.signature(simulate.World.private_caches).parameters
    source = inspect.getsource(simulate)
    assert "U=des.Up" not in source and "U=Up" not in source


@pytest.mark.parametrize("profile", ("quick", "reproduce"))
def test_the_committed_results_agree_with_the_committed_e2_and_with_the_config(profile):
    res = json.loads((ROOT / "results" / profile / "negative_control.json").read_text())
    e2 = json.loads((ROOT / "results" / profile / "e2_frontier.json").read_text())["package_profile"]
    for kind in KINDS:
        assert res["cells"][f"{kind}|true_value|private"] == e2["power"][f"D=0.5|{kind}|twolayer|private"], kind
    _, doc = load_params(ROOT / "configs" / f"{profile}.toml")
    s, nc = res["setup"], doc["negative_control"]
    assert (s["design"], s["budget_bpm2"], s["kinds"], s["service_seed"]) == (
        nc["design"], nc["budget_bpm2"], nc["kinds"], nc["service_seed"])
    assert (s["seed"], s["n_persons"], s["audit_days"], s["horizons"]) == (
        e2["setup"]["seed"], e2["setup"]["n_persons"], e2["setup"]["audit_days"], e2["setup"]["horizons"])
    assert s["private_window"] == 120
    assert res["verdict"]["horizon"] == f"by_{s['horizons'][-1]}d"


def test_the_committed_quick_cells_are_what_the_experiment_gives(quick):
    _, res = quick
    committed = json.loads((ROOT / "results" / "quick" / "negative_control.json").read_text())
    assert res["cells"] == committed["cells"]
