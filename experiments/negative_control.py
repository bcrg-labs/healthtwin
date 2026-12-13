from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np

from healthtwin.config import SimParams, load_params
from healthtwin.eproc.alarm import mixture_daily_multiplier, summarize
from healthtwin.eproc.private import IU0, IUB, PrivateCache, feats_private, private_test
from healthtwin.gen import services
from healthtwin.simulate import build_world

from common import ROOT, audit_dates, package_params, write_json

SETUPS = ("true_value", "sent_value")


def run(params: SimParams, nc: dict) -> dict:
    A0 = params.warmup_days
    world = build_world(params)
    des = world.design(nc["design"], nc["budget_bpm2"])
    K = params.private_primary_window
    if K not in world.windows:
        raise ValueError(f"the private window of {K} days does not fit an audit of {params.audit_days} days")
    bound = params.alpha + 2 * math.sqrt(params.alpha * (1 - params.alpha) / params.n_persons)
    res: dict = {
        "experiment": "negative control: the sent value in the prediction of the score",
        "setup": dict(seed=params.seed, n_persons=params.n_persons, audit_days=params.audit_days,
                      warmup_days=A0, population=params.population, audit_dates=audit_dates(world),
                      design=nc["design"], budget_bpm2=nc["budget_bpm2"], kinds=list(nc["kinds"]),
                      rho2=params.rho2_moderate, service_seed=nc["service_seed"], private_window=K,
                      horizons=list(params.horizons), alpha=params.alpha, bound=round(bound, 4)),
        "cells": {}, "mean_daily_multiplier": {},
    }
    outputs = {kind: services.service(kind, world.d, des.Up, np.random.default_rng(nc["service_seed"]),
                                      world.mU, A0, rho2=params.rho2_moderate)
               for kind in nc["kinds"]}
    fields = {"true_value": world.d, "sent_value": dict(world.d, U=des.Up)}
    for setup in SETUPS:
        XP, ub = feats_private(fields[setup], world.mU, world.medU, params.lag_groups)
        cache = PrivateCache.from_features(XP, ub, IU0, IUB, params, K)
        for kind in nc["kinds"]:
            out = private_test(outputs[kind], cache, des.streams[K], keep_increments=True)
            per_person = mixture_daily_multiplier(out.increments).mean(1)
            key = f"{kind}|{setup}|private"
            res["cells"][key] = summarize(out.first_alarm, params.horizons)
            res["mean_daily_multiplier"][key] = dict(
                mean=round(float(per_person.mean()), 6),
                se=round(float(per_person.std(ddof=1) / math.sqrt(per_person.size)), 6),
                n=int(per_person.size))
        del XP, ub, cache
    return res


def verdict(res: dict) -> dict:
    s = res["setup"]; last = f"by_{s['horizons'][-1]}d"
    rows = {kind: dict(share=res["cells"][f"{kind}|sent_value|private"][last],
                       within_bound=res["cells"][f"{kind}|sent_value|private"][last] <= s["bound"])
            for kind in s["kinds"]}
    return dict(horizon=last, bound=s["bound"], services=rows,
                all_within_bound=all(r["within_bound"] for r in rows.values()))


def print_report(res: dict, ver: dict) -> None:
    s = res["setup"]; last = ver["horizon"]
    dates = f" ({s['audit_dates'][0]} to {s['audit_dates'][1]})" if s["audit_dates"] else ""
    print(f"Negative control: {s['n_persons']} {s['population']} persons, {s['audit_days']} audit days{dates}, "
          f"seed {s['seed']}")
    print(f"  {s['design']} nudge, D = {s['budget_bpm2']} bpm^2, moderate use rho2 = {s['rho2']}; "
          f"private verdict: one window of {s['private_window']} days, alarm at e >= {1 / s['alpha']:.0f}")
    print(f"  share of persons with an alarm by day {s['horizons'][-1]}, and the mean daily multiplier of the bet")
    print(f"\n{'service':16s}{'in the prediction':>26s}{'alarm':>9s}{'multiplier':>13s}{'SE':>10s}")
    names = {"true_value": "true value (the design)", "sent_value": "sent value (forbidden)"}
    for kind in s["kinds"]:
        for setup in SETUPS:
            key = f"{kind}|{setup}|private"
            m = res["mean_daily_multiplier"][key]
            print(f"{kind:16s}{names[setup]:>26s}{res['cells'][key][last]:9.4f}{m['mean']:13.6f}{m['se']:10.6f}")
    print(f"\ntarget (configs/claims.toml): with the sent value, at most 5% + 2 SE = {ver['bound']}")
    for kind, row in ver["services"].items():
        print(f"  {kind}: {row['share']:.4f} -> {'within the bound' if row['within_bound'] else 'ABOVE the bound'}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Negative control: the audit run in the one way the design forbids.")
    ap.add_argument("--config", default=str(ROOT / "configs" / "quick.toml"))
    ap.add_argument("--out", default=str(ROOT / "results" / "quick"))
    args = ap.parse_args()
    t0 = time.time()
    params, doc = load_params(args.config)
    res = run(package_params(params, doc), doc["negative_control"])
    ver = verdict(res)
    res["verdict"] = ver
    print_report(res, ver)
    path = write_json(res, Path(args.out), "negative_control.json")
    print(f"\nwrote {path} in {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
