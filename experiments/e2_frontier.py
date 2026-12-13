from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from healthtwin.config import SimParams, load_params
from healthtwin.dither import laws
from healthtwin.gen import services
from healthtwin.simulate import build_world, run_audit

from common import ROOT, audit_dates, load_reference, package_params, write_json

LABELS = ("public", "private", "private_k35", "private_two_window")
REFERENCE_CELLS = {"public": ("power", "public"), "private_k35": ("power", "private"),
                   "private_k120": ("frontier_k120", "private")}


def run(params: SimParams, e2: dict) -> dict:
    A0 = params.warmup_days
    world = build_world(params)
    d, mU = world.d, world.mU
    res: dict = {
        "experiment": "E2 frontier",
        "setup": dict(seed=params.seed, n_persons=params.n_persons, audit_days=params.audit_days,
                      warmup_days=A0, alpha=params.alpha, budgets_bpm2=list(e2["budgets_bpm2"]),
                      designs=list(e2["designs"]), kinds=list(e2["kinds"]),
                      rho2_moderate=params.rho2_moderate, rho2_weak=e2["rho2_weak"],
                      clip_bpm=params.clip_bpm, prf_mapping=params.prf_mapping,
                      matched_init=params.matched_init, population=params.population,
                      audit_dates=audit_dates(world),
                      private_windows=list(world.windows), horizons=list(params.horizons)),
        "distortion": {}, "power": {},
    }
    for budget in e2["budgets_bpm2"]:
        for name in e2["designs"]:
            des = world.design(name, budget)
            res["distortion"][f"D={budget}|{name}"] = laws.distortion_stats(des.xi, A0, params.clip_bpm)
            for kind in e2["kinds"]:
                y = services.service(kind, d, des.Up, np.random.default_rng(e2["service_seed"]), mU, A0,
                                     rho2=params.rho2_moderate)
                for label, summ in run_audit(world, y, des).summaries().items():
                    res["power"][f"D={budget}|{kind}|{name}|{label}"] = summ
            if budget == e2["weak_budget_bpm2"]:
                for kind in e2["weak_kinds"]:
                    y = services.service(kind, d, des.Up, np.random.default_rng(e2["weak_seed"]), mU, A0,
                                         rho2=e2["rho2_weak"])
                    for label, summ in run_audit(world, y, des).summaries().items():
                        res["power"][f"D={budget}|{kind}_weak|{name}|{label}"] = summ
    return res


def compare_with_reference(refp: dict, ref: dict | None) -> dict | None:
    if ref is None:
        return None
    rows = {}
    for key, val in refp["power"].items():
        head, label = key.rsplit("|", 1)
        if label not in REFERENCE_CELLS:
            continue
        block, suffix = REFERENCE_CELLS[label]
        want = ref.get(block, {}).get(f"{head}|{suffix}")
        if want is not None:
            rows[key] = {"package": val, "reference": want, "match": val == want}
    return {"rows": rows, "cells_compared": len(rows),
            "all_match": all(v["match"] for v in rows.values())}


def cell(v: dict, last: str) -> str:
    med = "-" if v["median_day"] is None else str(v["median_day"])
    return f"{v[last]:.2f}/{med}"


def dates(s: dict) -> str:
    return f" ({s['audit_dates'][0]} to {s['audit_dates'][1]})" if s["audit_dates"] else ""


def print_report(pkg: dict, refp: dict | None, cmp: dict | None) -> None:
    s = pkg["setup"]; last = f"by_{s['horizons'][-1]}d"
    labels = [l for l in LABELS if any(k.endswith("|" + l) for k in pkg["power"])]
    main = s["designs"][0]
    print(f"E2 frontier: {s['n_persons']} persons, {s['audit_days']} audit days, seed {s['seed']}, "
          f"moderate use rho2 = {s['rho2_moderate']}, weak use rho2 = {s['rho2_weak']}")
    print(f"  package profile: {s['population']} population{dates(s)}, PRF map {s['prf_mapping']}, clip {s['clip_bpm']} bpm, matched start {s['matched_init']}, windows {s['private_windows']}")
    print(f"  each cell: share of persons detected by day {s['horizons'][-1]} / median alarm day ('-' = under half)")
    print("  private = the private verdict, a single 120-day window; all alarm at e >= 20,")
    print("  except private_two_window (sensitivity): both windows, each at e >= 40")
    print(f"\nMain design ({main})")
    print(f"{'budget':8s}{'service':20s}" + "".join(f"{l:>20s}" for l in labels))
    for budget in s["budgets_bpm2"]:
        rows = [k for k in s["kinds"]] + sorted({key.split("|")[1] for key in pkg["power"]
                                                 if key.startswith(f"D={budget}|") and key.split("|")[1].endswith("_weak")})
        for kind in rows:
            line = f"D={budget:<6}{kind:20s}"
            for l in labels:
                line += f"{cell(pkg['power'][f'D={budget}|{kind}|{main}|{l}'], last):>20s}"
            print(line)
    print(f"\nDesigns compared, private verdict, share by day {s['horizons'][-1]} / median alarm day")
    print(f"{'budget':8s}{'service':20s}" + "".join(f"{n:>14s}" for n in s["designs"]))
    for budget in s["budgets_bpm2"]:
        for kind in s["kinds"]:
            line = f"D={budget:<6}{kind:20s}"
            for n in s["designs"]:
                line += f"{cell(pkg['power'][f'D={budget}|{kind}|{n}|private'], last):>14s}"
            print(line)
    if refp is None:
        return
    if cmp is None:
        print("\n(no comparable reference results found)")
    else:
        bad = [k for k, v in cmp["rows"].items() if not v["match"]]
        print(f"\nreference profile against the reference results: {cmp['cells_compared']} cells compared, "
              f"all equal: {cmp['all_match']}" + (f"\n  MISMATCH: {bad}" if bad else ""))
    changed = [k for k in pkg["power"] if pkg["power"][k] != refp["power"][k]]
    print(f"cells where the package profile differs from the reference profile: {len(changed)} of {len(pkg['power'])}")
    for k in changed[:12]:
        print(f"    {k}: package {pkg['power'][k]}  reference profile {refp['power'][k]}")


def main() -> None:
    ap = argparse.ArgumentParser(description="E2 frontier: how fast each tier detects cheating services.")
    ap.add_argument("--config", default=str(ROOT / "configs" / "quick.toml"))
    ap.add_argument("--out", default=str(ROOT / "results" / "quick"))
    ap.add_argument("--reference-dir", default=str(ROOT / "results" / "reference"))
    ap.add_argument("--no-reference-profile", action="store_true",
                    help="skip the second run in the reference profile")
    args = ap.parse_args()

    t0 = time.time()
    params, doc = load_params(args.config)
    pkg = run(package_params(params, doc), doc["e2"])
    res = {"package_profile": pkg}
    refp = cmp = None
    if not args.no_reference_profile:
        refp = run(params.as_reference(), doc["e2"])
        cmp = compare_with_reference(refp, load_reference(Path(args.reference_dir), refp["setup"]))
        res["reference_profile"] = refp
        if cmp is not None:
            res["reference_comparison"] = cmp
        res["cells_changed_by_package_profile"] = sorted(
            k for k in pkg["power"] if pkg["power"][k] != refp["power"][k])
    print_report(pkg, refp, cmp)
    path = write_json(res, Path(args.out), "e2_frontier.json")
    print(f"\nwrote {path} in {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
