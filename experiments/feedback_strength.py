from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np

from healthtwin.config import SimParams, load_params
from healthtwin.eproc.alarm import summarize
from healthtwin.eproc.feedback_check import feedback_check
from healthtwin.gen import services
from healthtwin.simulate import build_world, run_audit

from common import ROOT, audit_dates, package_params, write_json

LABELS = ("public", "private", "private_k35", "private_two_window")


def run(params: SimParams, fb: dict) -> dict:
    A0 = params.warmup_days
    world = build_world(params)
    des = world.design(fb["design"], fb["budget_bpm2"])
    res: dict = {
        "experiment": "feedback strength",
        "setup": dict(seed=params.seed, n_persons=params.n_persons, audit_days=params.audit_days,
                      population=params.population, audit_dates=audit_dates(world), design=fb["design"],
                      budget_bpm2=fb["budget_bpm2"], horizons=list(params.horizons), alpha=params.alpha,
                      private_windows=list(world.windows),
                      bound=round(params.alpha + 2 * math.sqrt(params.alpha * (1 - params.alpha) / params.n_persons), 4)),
        "levels": [],
    }
    for level in fb["levels"]:
        kw = dict(tip_bpm=level["tip_bpm"], react_prob=level["react_prob"], step_drop=level["step_drop"])
        y, d2 = services.display_feedback(world.d, des.Up, np.random.default_rng(fb["display_seed"]), A0, **kw)
        change = (world.d["steps"] - d2["steps"])[:, A0:A0 + params.audit_days]
        row = dict(name=level["name"], **kw,
                   share_of_days_with_reaction=round(float((change > 0).mean()), 4),
                   mean_step_drop_on_those_days=round(float(change[change > 0].mean()), 0) if (change > 0).any() else 0.0)
        for label, summ in run_audit(world, y, des, d=d2).summaries().items():
            row[label] = summ
        check = feedback_check(d2, world.mU, world.medU, des.streams[35], params)
        row["check"] = summarize(check.first_alarm, params.horizons)
        res["levels"].append(row)
    null = feedback_check(world.d, world.mU, world.medU, des.streams[35], params)
    res["check_without_feedback"] = summarize(null.first_alarm, params.horizons)
    return res


def verdict(res: dict) -> dict:
    out = {}
    for h in res["setup"]["horizons"]:
        key = f"by_{h}d"; rows = []
        for lv in res["levels"]:
            worst = max(lv[l][key] for l in LABELS if l.startswith("private") and l in lv)
            if worst > res["setup"]["alpha"]:
                rows.append(dict(level=lv["name"], private_false_alarm=worst, check_flags=lv["check"][key],
                                 check_flags_most=lv["check"][key] > 0.5))
        out[key] = dict(levels_where_private_exceeds_alpha=rows,
                        adequate=all(r["check_flags_most"] for r in rows))
    return out


def print_report(res: dict, ver: dict) -> None:
    s = res["setup"]
    print(f"Feedback strength: {s['n_persons']} {s['population']} persons, {s['audit_days']} audit days, "
          f"{s['design']} dither, D = {s['budget_bpm2']} bpm^2; honest display service")
    print(f"  alarm shares by day; a rate of 5% is the guarantee without feedback, 5% + 2 SE = {s['bound']}")
    for h in s["horizons"]:
        key = f"by_{h}d"
        print(f"\nBy day {h}")
        print(f"{'level':30s}{'react':>6s}{'drop':>6s}{'tip':>5s}{'days':>7s} |{'public':>8s}{'private':>9s}{'priv 35':>9s}"
              f"{'2 windows':>10s} |{'check':>7s}")
        for lv in res["levels"]:
            print(f"{lv['name']:30s}{lv['react_prob']:6.2f}{lv['step_drop']:6.0f}{lv['tip_bpm']:5.1f}"
                  f"{lv['share_of_days_with_reaction']:7.3f} |" + "".join(
                      f"{lv[l][key]:{w}.4f}" for l, w in zip(LABELS, (8, 9, 9, 10))) + f" |{lv['check'][key]:7.4f}")
        print(f"{'no feedback (check only)':30s}{'':24s} |{'':36s} |{res['check_without_feedback'][key]:7.4f}")
        v = ver[key]
        if not v["levels_where_private_exceeds_alpha"]:
            print("  no level pushes a private false-alarm rate above 5%")
        else:
            for r in v["levels_where_private_exceeds_alpha"]:
                print(f"  private exceeds 5% at '{r['level']}' ({r['private_false_alarm']:.4f}); "
                      f"check flags {r['check_flags']:.4f} -> {'most' if r['check_flags_most'] else 'NOT most'}")
            print(f"  check adequate at this horizon: {v['adequate']}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Feedback strength: does the feedback check fire where the private tier would break?")
    ap.add_argument("--config", default=str(ROOT / "configs" / "quick.toml"))
    ap.add_argument("--out", default=str(ROOT / "results" / "quick"))
    args = ap.parse_args()
    t0 = time.time()
    params, doc = load_params(args.config)
    res = run(package_params(params, doc), doc["feedback"])
    ver = verdict(res)
    res["verdict"] = ver
    print_report(res, ver)
    path = write_json(res, Path(args.out), "feedback_strength.json")
    print(f"\nwrote {path} in {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
