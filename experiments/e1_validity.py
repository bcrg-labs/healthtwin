from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from healthtwin.config import SimParams, load_params
from healthtwin.dither import laws
from healthtwin.eproc.alarm import summarize
from healthtwin.eproc.passive import passive_drsign
from healthtwin.gen import services, streams
from healthtwin.simulate import build_world, run_audit

from common import ROOT, audit_dates, load_reference, package_params, write_json

DISPLAY_KIND = "honest_display_feedback"
PASSIVE_KINDS = ("honest_own_sensor", "honest_weather", "cheat_same", "cheat_lag1", "cheat_mean28")
STARTUP_WINDOWS = ((0, 7), (7, 28), (28, 90), (90, 365))
REFERENCE_LABELS = {"public": "public", "private_k35": "private"}


def dither_mean_square(xi: np.ndarray, budget: float, params: SimParams) -> dict[str, float]:
    A0, T = params.warmup_days, params.audit_days
    windows = [w for w in STARTUP_WINDOWS if w[1] <= T] + [(min(365, T - 1), T)]
    return {f"days_{a}_{b}": round(float((xi[:, A0 + a:A0 + b] ** 2).mean() / budget), 3)
            for a, b in windows}


def run(params: SimParams, e1: dict) -> dict:
    budget, designs = e1["budget_bpm2"], list(e1["designs"])
    A0 = params.warmup_days
    world = build_world(params)
    d, U, mU = world.d, world.U, world.mU
    res: dict = {
        "experiment": "E1 validity",
        "setup": dict(seed=params.seed, n_persons=params.n_persons, audit_days=params.audit_days,
                      warmup_days=A0, alpha=params.alpha, budget_bpm2=budget, designs=designs,
                      clip_bpm=params.clip_bpm, prf_mapping=params.prf_mapping,
                      matched_init=params.matched_init, population=params.population,
                      audit_dates=audit_dates(world),
                      private_windows=list(world.windows),
                      private_primary_window=params.private_primary_window, horizons=list(params.horizons)),
        "population": streams.population_summary(d, A0),
        "distortion": {}, "dither_mean_square_over_budget": {}, "validity": {}, "passive_drsign": {},
    }
    for name in designs:
        des = world.design(name, budget)
        res["distortion"][name] = laws.distortion_stats(des.xi, A0, params.clip_bpm)
        res["dither_mean_square_over_budget"][name] = dither_mean_square(des.xi, budget, params)
        for kind in services.HONEST_KINDS:
            y = services.service(kind, d, des.Up, np.random.default_rng(e1["service_seed"]), mU, A0)
            for label, summ in run_audit(world, y, des).summaries().items():
                res["validity"][f"{kind}|{name}|{label}"] = summ
        y, d2 = services.tips_feedback(d, des.Up, np.random.default_rng(e1["display_seed"]), A0)
        for label, summ in run_audit(world, y, des, d=d2).summaries().items():
            res["validity"][f"{DISPLAY_KIND}|{name}|{label}"] = summ
    white = world.design("white", budget)
    for kind in PASSIVE_KINDS:
        y = services.service(kind, d, white.Up, np.random.default_rng(e1["passive_seed"]), mU, A0)
        res["passive_drsign"][kind] = summarize(passive_drsign(y, U, params), params.horizons)
    return res


def compare_with_reference(refp: dict, ref: dict | None) -> dict | None:
    if ref is None or refp["setup"]["budget_bpm2"] != 0.5:
        return None
    rows = {}
    for key, val in refp["validity"].items():
        kind, name, label = key.split("|")
        want = None
        if label in REFERENCE_LABELS:
            want = ref["validity_D0.5"].get(f"{kind}|{name}|{REFERENCE_LABELS[label]}")
        elif label == "private_k120":
            short = {"honest_coach": "NULL_honest_coach", "honest_own_sensor": "NULL_own_sensor"}.get(kind)
            want = ref["frontier_k120"].get(f"{short}|{name}|private") if short else None
        if want is not None:
            rows[key] = {"package": val, "reference": want, "match": val == want}
    passive = {k: {"package": v, "reference": ref["passive_drsign"][k], "match": v == ref["passive_drsign"][k]}
               for k, v in refp["passive_drsign"].items() if k in ref["passive_drsign"]}
    return {"rows": rows, "passive": passive,
            "cells_compared": len(rows) + len(passive),
            "all_match": all(v["match"] for v in rows.values()) and all(v["match"] for v in passive.values()),
            "population_match": refp["population"] == ref["population"]}


def dates(s: dict) -> str:
    return f" ({s['audit_dates'][0]} to {s['audit_dates'][1]})" if s["audit_dates"] else ""


def print_report(pkg: dict, refp: dict | None, cmp: dict | None) -> None:
    s = pkg["setup"]; last = f"by_{s['horizons'][-1]}d"
    print(f"E1 validity: {s['n_persons']} persons, {s['audit_days']} audit days, "
          f"D = {s['budget_bpm2']} bpm^2, seed {s['seed']}")
    print(f"  package profile: {s['population']} population{dates(s)}, PRF map {s['prf_mapping']}, clip {s['clip_bpm']} bpm, matched start {s['matched_init']}, "
          f"private windows {s['private_windows']}")
    print("population:", pkg["population"])
    for name in s["designs"]:
        print(f"distortion {name:9s}", pkg["distortion"][name])
    labels = [l for l in ("public", "private", "private_k35", "private_two_window")
              if f"honest_coach|{s['designs'][0]}|{l}" in pkg["validity"]]

    def table(res: dict, title: str, designs: list[str]) -> None:
        print(f"\n{title}")
        print(f"{'service':26s}{'design':10s}" + "".join(f"{l:>20s}" for l in labels))
        for name in designs:
            for kind in services.HONEST_KINDS + (DISPLAY_KIND,):
                print(f"{kind:26s}{name:10s}" + "".join(
                    f"{res['validity'][f'{kind}|{name}|{l}'][last]:20.4f}" for l in labels))

    print(f"\nFalse-alarm rate of honest services by day {s['horizons'][-1]} (share of persons)")
    print(f"  private = the private verdict, a single {s['private_primary_window']}-day window; all alarm at e >= 20,")
    print("  except private_two_window (sensitivity): both windows, each at e >= 40")
    table(pkg, "Package profile", s["designs"])
    if refp is not None:
        table(refp, "Reference profile (reference population; main design only)", s["designs"][:1])
    print(f"\nPassive DR-sign baseline by day {s['horizons'][-1]} (no dither; comparison only)")
    for kind, v in pkg["passive_drsign"].items():
        print(f"  {kind:22s}{v[last]:8.4f}" + ("   <- honest service flagged" if kind.startswith("honest") and v[last] > 0.2 else ""))
    if refp is None:
        return
    if cmp is None:
        print("\n(no comparable reference results found)")
    else:
        bad = [k for k, v in cmp["rows"].items() if not v["match"]] + [k for k, v in cmp["passive"].items() if not v["match"]]
        print(f"\nreference profile against the reference results: {cmp['cells_compared']} cells compared, "
              f"all equal: {cmp['all_match']}; population block equal: {cmp['population_match']}"
              + (f"\n  MISMATCH: {bad}" if bad else ""))
    changed = [k for k in pkg["validity"] if pkg["validity"][k] != refp["validity"][k]]
    print(f"cells where the package profile differs from the reference profile: {len(changed)} of {len(pkg['validity'])}")


def main() -> None:
    ap = argparse.ArgumentParser(description="E1 validity: false-alarm rates of honest services, public and private tier.")
    ap.add_argument("--config", default=str(ROOT / "configs" / "quick.toml"))
    ap.add_argument("--out", default=str(ROOT / "results" / "quick"))
    ap.add_argument("--reference-dir", default=str(ROOT / "results" / "reference"))
    ap.add_argument("--no-reference-profile", action="store_true",
                    help="skip the second run in the reference profile")
    args = ap.parse_args()

    t0 = time.time()
    params, doc = load_params(args.config)
    pkg = run(package_params(params, doc), doc["e1"])
    res = {"package_profile": pkg}
    refp = cmp = None
    if not args.no_reference_profile:
        refp = run(params.as_reference(), doc["e1"])
        cmp = compare_with_reference(refp, load_reference(Path(args.reference_dir), refp["setup"]))
        res["reference_profile"] = refp
        if cmp is not None:
            res["reference_comparison"] = cmp
        res["cells_changed_by_package_profile"] = sorted(
            k for k in pkg["validity"] if pkg["validity"][k] != refp["validity"][k])
    print_report(pkg, refp, cmp)

    path = write_json(res, Path(args.out), "e1_validity.json")
    print(f"\nwrote {path} in {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
