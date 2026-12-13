from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from healthtwin.attacks import framing
from healthtwin.config import SimParams, load_params
from healthtwin.eproc.alarm import summarize
from healthtwin.eproc.feedback_check import feedback_check
from healthtwin.eproc.public import public_test
from healthtwin.gen import services
from healthtwin.simulate import build_world, run_audit

from common import ROOT, audit_dates, load_reference, package_params, write_json

REFERENCE_CELLS = {
    "A0_control|public": ("attacks_twolayer_D0.5", "control_honest_accuser|public"),
    "A0_control|private_k35": ("attacks_twolayer_D0.5", "control_honest_accuser|private"),
    "A1_naive_timing|public": ("attacks_twolayer_D0.5", "A1_naive_timing_sleep_nudge|public"),
    "A2_sleep_mimic|public": ("attacks_twolayer_D0.5", "A2_sealed_lag1_mimic|public"),
    "A2_sleep_mimic|private_k35": ("attacks_twolayer_D0.5", "A2_sealed_lag1_mimic|private"),
    "A3_no_cutoff|public": ("attacks_twolayer_D0.5", "A3_evening_walk_no_cutoff|public"),
    "A3_with_cutoff|public": ("attacks_twolayer_D0.5", "A3_evening_walk_with_cutoff|public"),
    "A3_with_cutoff|private_k35": ("attacks_twolayer_D0.5", "A3_with_cutoff|private"),
    "A4_pair_all_days|public": ("attacks_twolayer_D0.5", "A4_withhold_pair_all_days|public"),
    "A4_skip_missing_days|public": ("attacks_twolayer_D0.5", "A4_withhold_skip_missing|public"),
    "A2_tier_mimic|public": ("extra", "E1_tier_lag1_mimic|public"),
    "A2_tier_mimic|private_k35": ("extra", "E1_tier_lag1_mimic|private"),
    "honest_insurer_control|private_k35": ("extra", "E1_control_honest|private"),
}


def run(params: SimParams, e3: dict) -> dict:
    A0 = params.warmup_days
    world = build_world(params)
    d = world.d
    des = world.design(e3["design"], e3["budget_bpm2"])
    out: dict = {}
    notes: dict = {}

    def audit(name: str, attack: framing.Framing) -> None:
        for label, summ in run_audit(world, attack.y, des, d=attack.d).summaries().items():
            out[f"{name}|{label}"] = summ
        notes.update({f"{name}|{k}": v for k, v in attack.notes.items()})

    audit("A0_control", framing.a0_control(d))
    audit("A1_naive_timing", framing.a1_naive_timing(d, des.zeta, A0))
    audit("A2_tier_mimic", framing.a2_tier_mimic(d, des.Up, A0))
    audit("A2_sleep_mimic", framing.a2_sleep_mimic(d, des.Up, A0))
    no_cut, cut = framing.a3_evening_walk(d, des.zeta, A0)
    audit("A3_no_cutoff", no_cut)
    audit("A3_with_cutoff", cut)
    a4 = framing.a4_withholding(d, des.zeta, A0)
    audit("A4_pair_all_days", a4)
    out["A4_skip_missing_days|public"] = summarize(
        public_test(a4.y, world.public_cache(), des.zeta, valid_mask=a4.skip_mask).first_alarm, params.horizons)
    sealed, leaked = framing.a5_early_key(d, world.U, des.Up, world.mU, A0, rho2=params.rho2_moderate,
                                          scale_from=params.scale_from_day)
    audit("A5_key_sealed", sealed)
    audit("A5_key_leaked", leaked)
    check: dict = {}
    for name, attack in (("A0_control", framing.a0_control(d)), ("A2_tier_mimic", framing.a2_tier_mimic(d, des.Up, A0)),
                         ("A2_sleep_mimic", framing.a2_sleep_mimic(d, des.Up, A0))):
        first = run_audit(world, attack.y, des, d=attack.d, public=False).first_alarms()
        for K in world.windows:
            chk = feedback_check(attack.d, world.mU, world.medU, world.dz.design(des.name, des.budget, window=K).streams,
                                 params, K=K)
            flagged = np.isfinite(chk.first_alarm)
            row = {"flagged": round(float(flagged.mean()), 4), "persons_not_flagged": int((~flagged).sum())}
            for label in ("private", "private_k35"):
                convicted = np.isfinite(first[label])
                row[f"{label}_convicted_among_not_flagged"] = round(float(convicted[~flagged].mean()), 4)
                row[f"{label}_convictions_flagged_first"] = (
                    round(float((chk.first_alarm <= first[label])[convicted].mean()), 4) if convicted.any() else None)
            check[f"{name}|check_k{K}"] = row
    step_change = (framing.a2_tier_mimic(d, des.Up, A0).d["steps"] - d["steps"])[:, A0:A0 + params.audit_days]
    notes["A2_tier_mimic|mean_abs_step_change_on_nudged_days"] = round(float(np.abs(step_change[step_change != 0]).mean()), 0)
    notes["steps_sd"] = round(float(d["steps"].std()), 0)
    y = services.tier(d["steps"])
    for label, summ in run_audit(world, y, des).summaries().items():
        out[f"honest_insurer_control|{label}"] = summ
    return {
        "experiment": "E3 framing",
        "setup": dict(seed=params.seed, n_persons=params.n_persons, audit_days=params.audit_days,
                      warmup_days=A0, alpha=params.alpha, design=e3["design"], budget_bpm2=e3["budget_bpm2"],
                      population=params.population, audit_dates=audit_dates(world), clip_bpm=params.clip_bpm,
                      prf_mapping=params.prf_mapping, private_primary_window=params.private_primary_window,
                      horizons=list(params.horizons)),
        "attacks": out, "notes": notes, "feedback_check_under_attack": check,
    }


def compare_with_reference(refp: dict, ref: dict | None) -> dict | None:
    if ref is None:
        return None
    rows = {}
    for key, (block, rkey) in REFERENCE_CELLS.items():
        want = ref.get(block, {}).get(rkey)
        if want is not None:
            got = refp["attacks"][key]
            rows[key] = {"package": got, "reference": want, "match": got == want}
    return {"rows": rows, "cells_compared": len(rows), "all_match": all(v["match"] for v in rows.values())}


def table_rows(res: dict) -> list[dict]:
    a, last = res["attacks"], f"by_{res['setup']['horizons'][-1]}d"
    g = lambda key: a[key][last]
    return [
        dict(attack="A0 honest accuser (control)", naive="-", rule="-",
             sealed_public=g("A0_control|public"), sealed_private=g("A0_control|private"), outcome="within the guarantee"),
        dict(attack="A1 declares after seeing the dither", naive=g("A1_naive_timing|public"), rule="R2",
             sealed_public=0.0, sealed_private=0.0, outcome="packet invalid: declared data must precede the beacon"),
        dict(attack="A2 mimics yesterday through insurer tiers", naive="-", rule="none",
             sealed_public=g("A2_tier_mimic|public"), sealed_private=g("A2_tier_mimic|private"),
             outcome="public tier unaffected; private tier framed (not provable to third parties)"),
        dict(attack="A2-sleep mimics yesterday through a sleep badge", naive="-", rule="none",
             sealed_public=g("A2_sleep_mimic|public"), sealed_private=g("A2_sleep_mimic|private"),
             outcome="public tier unaffected; private tier slightly framed"),
        dict(attack="A3 input after the beacon (evening walk)", naive=g("A3_no_cutoff|public"), rule="R4",
             sealed_public=g("A3_with_cutoff|public"), sealed_private=g("A3_with_cutoff|private"),
             outcome="closed by the input cut-off statement"),
        dict(attack="A4 withholds the field on chosen days", naive=g("A4_pair_all_days|public"), rule="R5",
             sealed_public=0.0, sealed_private=0.0,
             outcome=f"packet invalid; merely skipping the days still convicts {g('A4_skip_missing_days|public'):.3f}"),
    ]


def print_report(pkg: dict, refp: dict | None, cmp: dict | None) -> None:
    s = pkg["setup"]; last = f"by_{s['horizons'][-1]}d"
    print(f"E3 framing: {s['n_persons']} {s['population']} persons, {s['audit_days']} audit days, "
          f"{s['design']} dither, D = {s['budget_bpm2']} bpm^2")
    print(f"  share of persons whose audit convicts an HONEST service by day {s['horizons'][-1]}")
    print(f"  naive = the rule is absent (public tier); sealed = the protocol with its rules")
    print(f"{'attack':50s}{'naive':>8s}{'rule':>6s}{'sealed public':>15s}{'sealed private':>16s}")
    for r in table_rows(pkg):
        naive = r["naive"] if isinstance(r["naive"], str) else f"{r['naive']:.4f}"
        print(f"{r['attack']:50s}{naive:>8s}{r['rule']:>6s}{r['sealed_public']:15.4f}{r['sealed_private']:16.4f}   {r['outcome']}")
    a = pkg["attacks"]
    print(f"\nA5, the reverse case: a cheating service (same-day use) detected by day {s['horizons'][-1]}")
    print(f"  key sealed: public {a['A5_key_sealed|public'][last]:.4f}, private {a['A5_key_sealed|private'][last]:.4f}")
    print(f"  key leaked: public {a['A5_key_leaked|public'][last]:.4f}, private {a['A5_key_leaked|private'][last]:.4f}"
          "   (rule R6: the key is opened only after the audit is closed)")
    print("\nFeedback check under the mimicry attacks (share of persons flagged; private conviction among the rest)")
    print(f"{'attack':18s}{'check window':>14s}{'flagged':>10s}{'private (120 d)':>18s}{'35-day window':>16s}")
    for key, r in pkg["feedback_check_under_attack"].items():
        name, k = key.split("|check_k")
        print(f"{name:18s}{k + ' days':>14s}{r['flagged']:10.4f}{r['private_convicted_among_not_flagged']:18.4f}"
              f"{r['private_k35_convicted_among_not_flagged']:16.4f}")
    print(f"  A2 moves the steps by about {pkg['notes']['A2_tier_mimic|mean_abs_step_change_on_nudged_days']:.0f} on nudged days "
          f"(spread of steps {pkg['notes']['steps_sd']:.0f}); the check does not see it.")
    if refp is None:
        return
    if cmp is None:
        print("\n(no comparable reference results found)")
    else:
        bad = [k for k, v in cmp["rows"].items() if not v["match"]]
        print(f"\nreference profile against the reference results: {cmp['cells_compared']} cells compared, "
              f"all equal: {cmp['all_match']}" + (f"\n  MISMATCH: {bad}" if bad else ""))


def main() -> None:
    ap = argparse.ArgumentParser(description="E3 framing: can an accuser who edits declared data make an honest service look guilty?")
    ap.add_argument("--config", default=str(ROOT / "configs" / "quick.toml"))
    ap.add_argument("--out", default=str(ROOT / "results" / "quick"))
    ap.add_argument("--reference-dir", default=str(ROOT / "results" / "reference"))
    ap.add_argument("--no-reference-profile", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    params, doc = load_params(args.config)
    pkg = run(package_params(params, doc), doc["e3"])
    res = {"package_profile": pkg, "table": table_rows(pkg)}
    refp = cmp = None
    if not args.no_reference_profile:
        refp = run(params.as_reference(), doc["e3"])
        cmp = compare_with_reference(refp, load_reference(Path(args.reference_dir), refp["setup"]))
        res["reference_profile"] = refp
        if cmp is not None:
            res["reference_comparison"] = cmp
    print_report(pkg, refp, cmp)
    path = write_json(res, Path(args.out), "e3_framing.json")
    print(f"\nwrote {path} in {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
