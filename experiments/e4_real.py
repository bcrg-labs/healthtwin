from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from healthtwin.config import ConfigError, SimParams
from healthtwin.dither.spectrum import MAX_ROOT, fit_ar, max_root_modulus
from healthtwin.eproc.alarm import summarize
from healthtwin.real import pmdata, replay
from healthtwin.simulate import World, build_world, run_audit

from common import ROOT, write_json

SEED = 20261115
KINDS = ("honest_coach", "honest_own_sensor", "cheat_same", "cheat_lag1", "cheat_mean7", "cheat_mean28")
DESIGN, BUDGET = "twolayer", 0.5
DESIGNS_AR1 = ("twolayer", "white", "matched")
DESIGNS_AR3 = ("twolayer", "matched")
AUDIT_DAYS = 1825
HORIZONS = (365, 730, 1825)
REDRAWS = 500
REPLICATES = 40
SYNTHETIC_PERSONS = 400
AR_BLOCK_DAYS = 7
AR_BOOTSTRAP_DRAWS = 2000
DETECTABLE_SHARE = 0.10
DETECTABLE_SHARE_CHOSEN_AFTER_THE_RESULTS = True
TIERS = ("public", "private")
CITATION = ("PMData: Thambawita et al., PMData: A Sports Logging Dataset, MMSys 2020, "
            "doi 10.1145/3339825.3394926. Licensed CC BY 4.0. Daily values were derived from the Fitbit files.")


def seed_of(kind: str) -> int:
    return 1 if kind.startswith("honest") else 4


def audit_cells(world: World, design: str, budget: float, kinds=KINDS) -> tuple[dict, dict]:
    des = world.design(design, budget)
    cells, firsts = {}, {}
    for kind in kinds:
        first = run_audit(world, replay.service_output(world, kind, des, seed_of(kind)), des).first_alarms()
        for tier in TIERS:
            cells[f"{kind}|{tier}"] = summarize(first[tier], world.params.horizons)
            firsts[f"{kind}|{tier}"] = first[tier]
    return cells, firsts


def recorded_length(usable: dict[str, replay.RealSeries], redraws: int, seed: int) -> dict:
    per = {}
    for i, (pid, s) in enumerate(usable.items()):
        rates = replay.rerandomisation_rates(s, KINDS, DESIGN, BUDGET, redraws, seed + 100 + i)
        per[pid] = {"recorded_days": s.n_days, "audit_days": s.n_days - replay.WARMUP_DAYS,
                    "filled_days": s.filled_days, "rates": rates}
    mean = {k: {t: round(float(np.mean([p["rates"][k][t] for p in per.values()])), 4) for t in TIERS} for k in KINDS}
    sd = [float(np.rint(s.frame["rhr"].to_numpy(dtype=float)).std()) for s in usable.values()]
    return {"redraws": redraws, "participants": per, "mean_over_participants": mean,
            "median_sd_of_heart_rate_bpm": round(float(np.median(sd)), 2)}


def resampled_world(usable: dict[str, replay.RealSeries], audit_days: int, replicates: int, seed: int,
                    **overrides) -> World:
    n = replay.WARMUP_DAYS + audit_days
    frames = [replay.bootstrap_frame(s.frame, n, np.random.default_rng([seed, 2, i, r]))
              for i, s in enumerate(usable.values()) for r in range(replicates)]
    horizons = tuple(h for h in HORIZONS if h < audit_days) + (audit_days,)
    return replay.world_from_frames(frames, seed, horizons=horizons, **overrides)


def resampled_power(usable: dict[str, replay.RealSeries], audit_days: int, replicates: int, seed: int) -> dict:
    out: dict = {"audit_days": audit_days, "replicates_per_participant": replicates,
                 "block_days": replay.BLOCK_DAYS, "designs": {}, "ar3_sensitivity": {}}
    world = resampled_world(usable, audit_days, replicates, seed)
    last = world.params.horizons[-1]
    for design in DESIGNS_AR1:
        cells, firsts = audit_cells(world, design, BUDGET)
        out["designs"][design] = cells
        if design == DESIGN:
            rows = np.arange(world.params.n_persons) // replicates
            out["by_participant"] = {
                pid: {key: round(float((first[rows == i] < last).mean()), 4) for key, first in firsts.items()}
                for i, pid in enumerate(usable)}
    world3 = resampled_world(usable, audit_days, replicates, seed, matched_ar_order=3)
    for design in DESIGNS_AR3:
        out["ar3_sensitivity"][design] = audit_cells(world3, design, BUDGET)[0]
    out["horizons"] = list(world.params.horizons)
    return out


def synthetic_same_rules(n_persons: int, audit_days: int, seed: int) -> dict:
    rules = {k: v for k, v in replay.REAL_OVERRIDES.items() if k != "population"}
    horizons = tuple(h for h in HORIZONS if h < audit_days) + (audit_days,)
    world = build_world(SimParams(seed=seed, n_persons=n_persons, audit_days=audit_days, horizons=horizons, **rules))
    return {"n_persons": n_persons, "population": world.params.population, "audit_days": audit_days,
            "median_sd_of_heart_rate_bpm": round(float(np.median(world.U.std(1))), 2),
            "cells": audit_cells(world, DESIGN, BUDGET)[0]}


def interval(x: np.ndarray) -> list[float]:
    lo, mid, hi = np.percentile(x, [2.5, 50, 97.5])
    return [round(float(lo), 3), round(float(mid), 3), round(float(hi), 3)]


def ar_noise(usable: dict[str, replay.RealSeries], seed: int, draws: int = AR_BOOTSTRAP_DRAWS) -> dict:
    W, B = replay.WARMUP_DAYS, AR_BLOCK_DAYS
    per = {}
    for i, (pid, s) in enumerate(usable.items()):
        U = np.rint(s.frame["rhr"].to_numpy(dtype=float))
        warm = U[None, :W]
        windows = np.lib.stride_tricks.sliding_window_view(U, W).copy()
        rng = np.random.default_rng([seed, 5, i])
        starts = rng.integers(0, W - B + 1, size=(draws, W // B))
        boot = np.concatenate([U[starts[:, [j]] + np.arange(B)] for j in range(W // B)], axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            per[pid] = ar_table(U, warm, windows, boot)
    width = lambda key: float(np.median([p["ar1"][key][2] - p["ar1"][key][0] for p in per.values()]))
    median = lambda key: round(float(np.median([p["ar1"][key] for p in per.values()])), 3)
    return {"warmup_days": W, "block_days": B, "bootstrap_draws": draws, "participants": per,
            "median_ar1": {"warmup": median("warmup"), "all_days": median("all_days")},
            "median_width_of_95_interval": {"bootstrap": round(width("bootstrap_95"), 3),
                                            "windows": round(width("windows_95"), 3)}}


def ar_table(U: np.ndarray, warm: np.ndarray, windows: np.ndarray, boot: np.ndarray) -> dict:
    W = warm.shape[1]
    phi3_windows = fit_ar(windows, 0, W, 3)
    return {
        "ar1": {"warmup": round(float(fit_ar(warm, 0, W, 1)[0, 0]), 3),
                "bootstrap_95": interval(fit_ar(boot, 0, W, 1)[:, 0]),
                "windows_95": interval(fit_ar(windows, 0, W, 1)[:, 0]),
                "all_days": round(float(fit_ar(U[None, :], 0, len(U), 1)[0, 0]), 3),
                "n_windows": int(len(windows))},
        "ar3": {"warmup": [round(float(v), 3) for v in fit_ar(warm, 0, W, 3)[0]],
                "windows_95": [interval(phi3_windows[:, j]) for j in range(3)],
                "all_days": [round(float(v), 3) for v in fit_ar(U[None, :], 0, len(U), 3)[0]],
                "share_of_windows_shrunk": round(float((max_root_modulus(phi3_windows) >= MAX_ROOT - 1e-9).mean()), 3)}}


def comparison(resampled: dict, synthetic: dict) -> dict:
    last = f"by_{resampled['horizons'][-1]}d"
    cells = {}
    for kind in KINDS:
        if kind.startswith("honest"):
            continue
        for tier in TIERS:
            real, synth = resampled["designs"][DESIGN][f"{kind}|{tier}"], synthetic["cells"][f"{kind}|{tier}"]
            cells[f"{kind}|{tier}"] = {
                "real_share": real[last], "synthetic_share": synth[last],
                "real_median_day": real["median_day"], "synthetic_median_day": synth["median_day"],
                "detectable": bool(max(real[last], synth[last]) > DETECTABLE_SHARE),
                "real_not_lower": bool(real[last] >= synth[last])}
    compared = [c for c in cells.values() if c["detectable"]]
    return {"detectable_share": DETECTABLE_SHARE,
            "detectable_share_chosen_after_the_results": DETECTABLE_SHARE_CHOSEN_AFTER_THE_RESULTS,
            "cells": cells, "cells_compared": len(compared),
            "real_not_lower_in_every_compared_cell": all(c["real_not_lower"] for c in compared)}


def reading(n_participants: int, replicates: int, comp: dict, sd_real: float, sd_synthetic: float) -> list[str]:
    block = replay.BLOCK_DAYS
    if comp["cells_compared"] == 0:
        result = "Result: no cheating service is detected on either side, so the two cannot be compared."
    elif comp["real_not_lower_in_every_compared_cell"]:
        result = ("Result: on real spectra the power is not lower than on the synthetic population under the "
                  f"same rules. This holds in each of the {comp['cells_compared']} cheating cells in which either "
                  f"side detects the use in more than {100 * comp['detectable_share']:.0f}% of the series.")
    else:
        lower = sorted(k for k, c in comp["cells"].items() if c["detectable"] and not c["real_not_lower"])
        result = ("Result: on real spectra the power is lower than on the synthetic population under the same "
                  f"rules in {len(lower)} of {comp['cells_compared']} compared cheating cells: {', '.join(lower)}.")
    return [
        result,
        f"The {100 * comp['detectable_share']:.0f}% threshold that selects the compared cells was chosen after "
        "these results had been seen; it was not fixed in advance. The table lists every cell, compared or not.",
        f"Limits of that result: it rests on {n_participants} participants, and the {replicates} resampled series "
        "of one participant are not independent persons. The series are resampled, not recorded: blocks of "
        f"{block} days keep the heart-rate spectrum up to {block} days and lose slower changes, which matters "
        "most for the 28-day mean service.",
        "The question is power. Alarm shares of honest services are reported, but with this few "
        "participants they do not test the 5% bound; the exactness tests do.",
        "Untested interpretation, not a finding: the services are simulated and scaled to each person's own "
        f"heart-rate variance, and the real heart rate varies less from day to day (median SD {sd_real} bpm "
        f"against {sd_synthetic} bpm), so the same dither budget is larger relative to the field. No run here "
        "changes that spread on its own, so the cause of the difference is not established.",
    ]


def run(usable: dict[str, replay.RealSeries], redraws: int = REDRAWS, replicates: int = REPLICATES,
        audit_days: int = AUDIT_DAYS, synthetic_persons: int = SYNTHETIC_PERSONS, seed: int = SEED,
        ar_draws: int = AR_BOOTSTRAP_DRAWS) -> dict:
    if not usable:
        raise SystemExit("no usable participant: nothing to analyse")
    recorded = recorded_length(usable, redraws, seed)
    resampled = resampled_power(usable, audit_days, replicates, seed)
    synthetic = synthetic_same_rules(synthetic_persons, audit_days, seed)
    comp = comparison(resampled, synthetic)
    return {
        "experiment": "E4 real spectra",
        "data": {"source": "PMData", "citation": CITATION, "participants": list(usable),
                 "rule": f"longest stretch with gaps of at most {replay.MAX_GAP_DAYS} days, filled forward, "
                         f"at least {replay.MIN_DAYS} days"},
        "setup": {"seed": seed, "design": DESIGN, "budget_bpm2": BUDGET, "kinds": list(KINDS),
                  "warmup_days": replay.WARMUP_DAYS, "private_window": replay.REAL_OVERRIDES["private_window"],
                  "matched_ar_order": replay.REAL_OVERRIDES["matched_ar_order"], "alpha": SimParams().alpha},
        "recorded_length": recorded,
        "resampled": resampled,
        "synthetic_same_rules": synthetic,
        "real_against_synthetic": comp,
        "ar_noise": ar_noise(usable, seed, ar_draws),
        "reading": reading(len(usable), replicates, comp, recorded["median_sd_of_heart_rate_bpm"],
                           synthetic["median_sd_of_heart_rate_bpm"]),
    }


def fmt(cell: dict, last: str) -> str:
    med = "-" if cell["median_day"] is None else str(cell["median_day"])
    return f"{cell[last]:.2f} / {med}"


def print_report(res: dict) -> None:
    s, rec, rs, syn, ar = res["setup"], res["recorded_length"], res["resampled"], res["synthetic_same_rules"], res["ar_noise"]
    last = f"by_{rs['horizons'][-1]}d"
    print(f"E4 real spectra: {len(res['data']['participants'])} PMData participants, {s['design']} dither, "
          f"D = {s['budget_bpm2']} bpm^2, warm-up {s['warmup_days']} days, private window {s['private_window']} days")
    print(f"\n1. Recorded length: share of {rec['redraws']} key redraws with an alarm (public / private)")
    print(f"{'participant':12s}{'audit days':>11s}" + "".join(f"{k:>20s}" for k in s["kinds"]))
    for pid, p in rec["participants"].items():
        print(f"{pid:12s}{p['audit_days']:>11d}" + "".join(
            f"{p['rates'][k]['public']:>12.3f} / {p['rates'][k]['private']:.3f}" for k in s["kinds"]))
    print(f"{'mean':12s}{'':>11s}" + "".join(
        f"{rec['mean_over_participants'][k]['public']:>12.3f} / {rec['mean_over_participants'][k]['private']:.3f}"
        for k in s["kinds"]))
    print(f"\n2 and 3. {rs['audit_days']} audit days: share with an alarm by the last day / median alarm day")
    print(f"   real = RESAMPLED PMData ({rs['replicates_per_participant']} series per participant, "
          f"{rs['block_days']}-day blocks); synthetic = {syn['n_persons']} {syn['population']} persons, same rules")
    print(f"   median day-to-day SD of the heart rate: real {rec['median_sd_of_heart_rate_bpm']} bpm, "
          f"synthetic {syn['median_sd_of_heart_rate_bpm']} bpm")
    print(f"{'service':20s}{'real public':>16s}{'synth public':>16s}{'real private':>16s}{'synth private':>16s}{'real private AR(3)':>20s}")
    for k in s["kinds"]:
        cell = lambda block, tier: fmt(block[f"{k}|{tier}"], last)
        print(f"{k:20s}{cell(rs['designs'][DESIGN], 'public'):>16s}{cell(syn['cells'], 'public'):>16s}"
              f"{cell(rs['designs'][DESIGN], 'private'):>16s}{cell(syn['cells'], 'private'):>16s}"
              f"{cell(rs['ar3_sensitivity'][DESIGN], 'private'):>20s}")
    print("\n   other designs on the resampled series (public / private share by the last day):")
    for design in rs["designs"]:
        print(f"   {design:10s}" + "".join(
            f"{k}: {rs['designs'][design][k + '|public'][last]:.2f} / {rs['designs'][design][k + '|private'][last]:.2f}   "
            for k in ("cheat_same", "cheat_lag1", "cheat_mean28")))
    print(f"\n4. AR(1) coefficient fitted on {ar['warmup_days']} days: value used, 95% bootstrap interval, "
          "95% range over all 28-day stretches, fit on all days")
    for pid, p in ar["participants"].items():
        a = p["ar1"]
        print(f"   {pid:6s}{a['warmup']:>7.2f}   [{a['bootstrap_95'][0]:>5.2f}, {a['bootstrap_95'][2]:>5.2f}]"
              f"   [{a['windows_95'][0]:>5.2f}, {a['windows_95'][2]:>5.2f}]{a['all_days']:>8.2f}"
              f"   AR(3) shrunk in {100 * p['ar3']['share_of_windows_shrunk']:.0f}% of stretches")
    w = ar["median_width_of_95_interval"]
    print(f"   median width of the 95% interval: bootstrap {w['bootstrap']:.2f}, stretches {w['windows']:.2f}; "
          f"median coefficient: {ar['median_ar1']['warmup']:.2f} on the warm-up, {ar['median_ar1']['all_days']:.2f} on all days")
    print("\nReading:")
    for line in res["reading"]:
        print(f"- {line}")


def main() -> None:
    ap = argparse.ArgumentParser(description="E4 real spectra: how does the power change on real wearable series?")
    ap.add_argument("--out", default=str(ROOT / "results" / "real"))
    ap.add_argument("--redraws", type=int, default=REDRAWS)
    ap.add_argument("--replicates", type=int, default=REPLICATES)
    args = ap.parse_args()
    t0 = time.time()
    try:
        frames = pmdata.load_all()
    except ConfigError as err:
        raise SystemExit(f"{err}\nRun scripts/get_real_data.sh first.")
    res = run(replay.usable_series(frames), redraws=args.redraws, replicates=args.replicates)
    print_report(res)
    path = write_json(res, Path(args.out), "e4_real.json")
    print(f"\nwrote {path} in {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
