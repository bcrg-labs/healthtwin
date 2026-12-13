from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from healthtwin.config import SimParams, load_params
from healthtwin.eproc import crowd
from healthtwin.eproc.alarm import summarize
from healthtwin.eproc.public import public_test
from healthtwin.gen import services
from healthtwin.simulate import build_world

from common import ROOT, audit_dates, load_reference, package_params, write_json

REFERENCE_BLOCK = "crowd20_public_twolayer_D0.5"


def run(params: SimParams, e5: dict) -> dict:
    A0 = params.warmup_days
    world = build_world(params)
    des = world.design(e5["design"], e5["budget_bpm2"])
    res: dict = {
        "experiment": "E5 crowd",
        "setup": dict(seed=params.seed, n_persons=params.n_persons, audit_days=params.audit_days,
                      warmup_days=A0, alpha=params.alpha, design=e5["design"], budget_bpm2=e5["budget_bpm2"],
                      population=params.population, audit_dates=audit_dates(world),
                      group_sizes=list(e5["group_sizes"]), kinds=list(e5["kinds"]), horizons=list(params.horizons)),
        "crowd": {},
    }
    for kind in e5["kinds"]:
        y = services.service(kind, world.d, des.Up, np.random.default_rng(e5["service_seed"]), world.mU, A0,
                             rho2=params.rho2_moderate, scale_from=params.scale_from_day)
        inc = public_test(y, world.public_cache(), des.zeta, keep_paths=True).increments
        for size in e5["group_sizes"]:
            if size <= params.n_persons:
                res["crowd"][f"{kind}|group{size}"] = summarize(crowd.group_first_alarm(inc, size, params), params.horizons)
    return res


def compare_with_reference(refp: dict, ref: dict | None) -> dict | None:
    if ref is None or REFERENCE_BLOCK not in ref:
        return None
    rows = {}
    for kind, want in ref[REFERENCE_BLOCK].items():
        got = refp["crowd"].get(f"{kind}|group20")
        if got is not None:
            rows[kind] = {"package": got, "reference": want, "match": got == want}
    return {"rows": rows, "cells_compared": len(rows), "all_match": all(v["match"] for v in rows.values())}


def print_report(pkg: dict, refp: dict | None, cmp: dict | None) -> None:
    s = pkg["setup"]; last = f"by_{s['horizons'][-1]}d"
    sizes = [g for g in s["group_sizes"] if any(k.endswith(f"|group{g}") for k in pkg["crowd"])]
    print(f"E5 crowd: {s['n_persons']} {s['population']} persons, {s['audit_days']} audit days, "
          f"{s['design']} dither, D = {s['budget_bpm2']} bpm^2; public tier pooled over registered groups")
    print(f"  each cell: share of groups with an alarm by day {s['horizons'][-1]} / median alarm day / number of groups")
    print(f"{'service':16s}" + "".join(f"{'groups of ' + str(g):>22s}" for g in sizes))
    for kind in s["kinds"]:
        line = f"{kind:16s}"
        for g in sizes:
            v = pkg["crowd"][f"{kind}|group{g}"]
            med = "-" if v["median_day"] is None else str(v["median_day"])
            cell = f"{v[last]:.2f} / {med} / {v['n']}"
            line += f"{cell:>22s}"
        print(line)
    if refp is None:
        return
    if cmp is None:
        print("\n(no comparable reference results found)")
    else:
        print(f"\nreference profile against the reference results: {cmp['cells_compared']} cells compared, "
              f"all equal: {cmp['all_match']}")


def main() -> None:
    ap = argparse.ArgumentParser(description="E5 crowd: how fast does a registered group prove same-day use to a third party?")
    ap.add_argument("--config", default=str(ROOT / "configs" / "quick.toml"))
    ap.add_argument("--out", default=str(ROOT / "results" / "quick"))
    ap.add_argument("--reference-dir", default=str(ROOT / "results" / "reference"))
    ap.add_argument("--no-reference-profile", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    params, doc = load_params(args.config)
    pkg = run(package_params(params, doc), doc["e5"])
    res = {"package_profile": pkg}
    refp = cmp = None
    if not args.no_reference_profile:
        refp = run(params.as_reference(), doc["e5"])
        cmp = compare_with_reference(refp, load_reference(Path(args.reference_dir), refp["setup"]))
        res["reference_profile"] = refp
        if cmp is not None:
            res["reference_comparison"] = cmp
    print_report(pkg, refp, cmp)
    path = write_json(res, Path(args.out), "e5_crowd.json")
    print(f"\nwrote {path} in {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
