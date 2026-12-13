from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from healthtwin.attacks import framing
from healthtwin.config import SimParams, load_params
from healthtwin.simulate import build_world, run_audit

from common import ROOT, audit_dates, package_params, write_json

DELAYS = (1, 7, 30, 120)
KINDS = ("cheat_lag1", "cheat_mean7", "cheat_mean28")
EXTRA_KINDS = ("cheat_same",)
SERVICE_SEED = 4
LABELS = ("private", "private_k35", "public")


def run(params: SimParams, design: str, budget: float) -> dict:
    A0 = params.warmup_days
    world = build_world(params)
    des = world.design(design, budget)
    cells: dict = {}
    removed: dict = {}

    def audit(key: str, attack: framing.Framing) -> None:
        summaries = run_audit(world, attack.y, des).summaries()
        for label in LABELS:
            if label in summaries:
                cells[f"{key}|{label}"] = summaries[label]
        removed.update({f"{key}|{k}": v for k, v in attack.notes.items()})

    for kind in KINDS + EXTRA_KINDS:
        make = lambda delay, predicted=None: framing.a5b_late_traces(
            world.d, world.U, des.Up, world.mU, A0, kind, delay, seed=SERVICE_SEED, rho2=params.rho2_moderate,
            scale_from=params.scale_from_day, predicted=predicted)
        audit(f"{kind}|sealed", make(None))
        for delay in DELAYS:
            audit(f"{kind}|d{delay}|plain", make(delay))
            audit(f"{kind}|d{delay}|strong", make(delay, framing.predicted_shift_in_use(
                world.dz, design, budget, kind, delay, A0)))
        audit(f"{kind}|d0", make(0))
    return {
        "experiment": "A5b late traces",
        "setup": dict(seed=params.seed, n_persons=params.n_persons, audit_days=params.audit_days, warmup_days=A0,
                      alpha=params.alpha, design=design, budget_bpm2=budget, population=params.population,
                      audit_dates=audit_dates(world), delays_days=list(DELAYS), kinds=list(KINDS),
                      extra_kinds=list(EXTRA_KINDS), service_seed=SERVICE_SEED, rho2=params.rho2_moderate,
                      private_primary_window=params.private_primary_window, horizons=list(params.horizons),
                      lags_read=dict((k, list(framing.USE_LAGS[k])) for k in KINDS + EXTRA_KINDS)),
        "cells": cells,
        "mean_abs_dither_removed_from_the_use": removed,
    }


def table_rows(res: dict) -> list[dict]:
    s, c = res["setup"], res["cells"]
    last = f"by_{s['horizons'][-1]}d"
    rows = []
    for kind in s["kinds"] + s["extra_kinds"]:
        first, oldest = s["lags_read"][kind]
        rows.append(dict(service=kind, lags_read=f"{first} to {oldest}" if oldest > first else str(first), delay="sealed",
                         private=c[f"{kind}|sealed|private"][last], private_strong=None,
                         median_day=c[f"{kind}|sealed|private"]["median_day"]))
        for delay in s["delays_days"]:
            rows.append(dict(service=kind, lags_read="", delay=f"{delay} d",
                             private=c[f"{kind}|d{delay}|plain|private"][last],
                             private_strong=c[f"{kind}|d{delay}|strong|private"][last],
                             median_day=c[f"{kind}|d{delay}|plain|private"]["median_day"]))
        rows.append(dict(service=kind, lags_read="", delay="0 d (key leaked)", private=c[f"{kind}|d0|private"][last],
                         private_strong=None, median_day=c[f"{kind}|d0|private"]["median_day"]))
    return rows


def print_report(res: dict) -> None:
    s = res["setup"]
    print(f"A5b late traces: {s['n_persons']} {s['population']} persons, {s['audit_days']} audit days, "
          f"{s['design']} dither, D = {s['budget_bpm2']} bpm^2")
    print(f"  share of persons whose private audit detects the cheating service by day {s['horizons'][-1]}")
    print("  plain = undoes the dither of the days whose trace it knows; strong = also removes what old innovations carry")
    print(f"{'service':16s}{'lags read':>11s}{'trace known after':>20s}{'plain':>9s}{'strong':>9s}{'median day (plain)':>21s}")
    for r in table_rows(res):
        strong = "" if r["private_strong"] is None else f"{r['private_strong']:.3f}"
        median = "-" if r["median_day"] is None else str(r["median_day"])
        print(f"{r['service']:16s}{r['lags_read']:>11s}{r['delay']:>20s}{r['private']:9.3f}{strong:>9s}{median:>21s}")


def main() -> None:
    ap = argparse.ArgumentParser(description="A5b: what a cheating service gains when it learns the dither late.")
    ap.add_argument("--config", default=str(ROOT / "configs" / "quick.toml"))
    ap.add_argument("--out", default=str(ROOT / "results" / "quick"))
    args = ap.parse_args()
    t0 = time.time()
    params, doc = load_params(args.config)
    res = run(package_params(params, doc), doc["e3"]["design"], doc["e3"]["budget_bpm2"])
    res["table"] = table_rows(res)
    print_report(res)
    path = write_json(res, Path(args.out), "a5b_disclosure.json")
    print(f"\nwrote {path} in {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
