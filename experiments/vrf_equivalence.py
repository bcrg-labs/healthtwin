from __future__ import annotations

import argparse
import math
import platform
import time
from pathlib import Path

import numpy as np
from scipy import stats

from healthtwin.config import SimParams
from healthtwin.dither import laws, vrf, vrf_stream
from healthtwin.gen import services
from healthtwin.protocol import drand
from healthtwin.simulate import World, build_world, run_audit

from common import ROOT, write_json

SEED = 20261115
N_PERSONS = 728
AUDIT_DAYS = 730
HORIZONS = (365, 730)
DESIGN, BUDGET = "twolayer", 0.5
KINDS = ("honest_coach", "honest_own_sensor", "cheat_same", "cheat_lag1", "cheat_mean28")
SERVICE_SEED = {"honest": 1, "cheat": 4}
TIERS = ("public", "private", "private_k35")
LEVEL = 0.05
ARMS = {"A": "keyed hash, simulated beacon", "B": "keyed hash, real drand rounds", "C": "VRF, real drand rounds"}
COMPARISONS = (("C", "A"), ("B", "A"), ("C", "B"))
PROOF_CHECK_PERSONS = 5


def real_rounds(params: SimParams, cache: drand.DrandCache) -> tuple[list[bytes], list[bytes], list[int]]:
    A0 = params.warmup_days
    need = params.n_days - (A0 - 1)
    numbers = cache.round_numbers[:need]
    if len(numbers) < need:
        raise SystemExit(f"the rounds file holds {len(cache.round_numbers)} rounds; this run needs {need}")
    beacons = [bytes(32)] * (A0 - 1) + [drand.randomness(cache.signature(r)) for r in numbers]
    contexts = [b""] * (A0 - 1) + [vrf_stream.drand_context(cache.chain.chain_hash, r) for r in numbers]
    return beacons, contexts, numbers


def arm_world(base: World, beacons: list[bytes], source: str, contexts: list[bytes] | None = None) -> World:
    p = base.params
    dz = laws.Dither(base.dz.keys, beacons, base.U, p.warmup_days, p.private_window, p.irf_len, p.prf_mapping,
                     p.matched_init, p.matched_ar_order, source=source, contexts=contexts)
    world = World(params=p, d=base.d, mU=base.mU, medU=base.medU, dz=dz, persons=base.persons, calendar=base.calendar)
    world._public, world._private = base.public_cache(), base.private_caches()
    return world


def first_alarms(world: World) -> dict[str, np.ndarray]:
    p = world.params
    des = world.design(DESIGN, BUDGET)
    out = {}
    for kind in KINDS:
        seed = SERVICE_SEED["honest" if kind.startswith("honest") else "cheat"]
        y = services.service(kind, world.d, des.Up, np.random.default_rng(seed), world.mU, p.warmup_days,
                             rho2=p.rho2_moderate, scale_from=p.scale_from_day)
        first = run_audit(world, y, des).first_alarms()
        out.update({f"{kind}|{tier}": first[tier] for tier in TIERS})
    return out


def compare(first_x: np.ndarray, first_y: np.ndarray, horizon: int) -> dict:
    x, y = first_x < horizon, first_y < horizon
    n = len(x)
    only_x, only_y = int((x & ~y).sum()), int((~x & y).sum())
    p_value = 1.0 if only_x + only_y == 0 else float(stats.binomtest(only_x, only_x + only_y, 0.5).pvalue)
    diff = (only_x - only_y) / n
    half = 1.96 * math.sqrt(max(only_x + only_y - (only_x - only_y) ** 2 / n, 0.0)) / n
    return dict(rate_first=round(float(x.mean()), 4), rate_second=round(float(y.mean()), 4),
                only_first=only_x, only_second=only_y, difference=round(diff, 4),
                ci95=[round(diff - half, 4), round(diff + half, 4)], p_value=round(p_value, 6))


def comparison_block(arms: dict[str, dict[str, np.ndarray]], x: str, y: str, horizons=HORIZONS) -> dict:
    cells = {f"{key}|by_{h}d": compare(arms[x][key], arms[y][key], h) for key in arms[x] for h in horizons}
    threshold = LEVEL / len(cells)
    rejected = sorted(k for k, c in cells.items() if c["p_value"] < threshold)
    return dict(first=x, second=y, cells=cells, n_cells=len(cells), bonferroni_threshold=round(threshold, 6),
                cells_rejected=rejected, not_distinguishable=not rejected,
                smallest_p_value=min(c["p_value"] for c in cells.values()),
                widest_ci_half_width=round(max((c["ci95"][1] - c["ci95"][0]) / 2 for c in cells.values()), 4))


def run(n_persons: int = N_PERSONS, audit_days: int = AUDIT_DAYS, verify_rounds: bool = True,
        cache: drand.DrandCache | None = None, verbose: bool = True) -> dict:
    horizons = tuple(h for h in HORIZONS if h <= audit_days) or (audit_days,)
    params = SimParams(seed=SEED, n_persons=n_persons, audit_days=audit_days, horizons=horizons)
    cache = drand.DrandCache.load() if cache is None else cache
    say = (lambda *a: print(*a, flush=True)) if verbose else (lambda *a: None)
    t0 = time.time()
    base = build_world(params)
    beacons, contexts, numbers = real_rounds(params, cache)
    verified = None
    if verify_rounds:
        bad = [r for r in numbers if not drand.verify_round(r, cache.signature(r), cache.chain)]
        if bad:
            raise SystemExit(f"rounds that do not verify: {bad[:5]}")
        verified = len(numbers)
        say(f"  {verified} real rounds verified against the pinned key ({time.time() - t0:.0f} s)")
    worlds = {"A": base, "B": arm_world(base, beacons, "hmac")}
    t1 = time.time()
    worlds["C"] = arm_world(base, beacons, "vrf", contexts)
    say(f"  VRF innovations of {n_persons} persons and {params.n_days - params.warmup_days} days ({time.time() - t1:.0f} s)")
    dz, A0 = worlds["C"].dz, params.warmup_days
    for i in range(min(PROOF_CHECK_PERSONS, n_persons)):
        rebuilt = vrf_stream.innovations_from_proofs(vrf.public_key(dz.keys[i]), beacons[A0:], dz.proofs[i], contexts[A0:])
        if rebuilt is None or not (np.array_equal(rebuilt[0], dz.eta_w[i, A0:]) and np.array_equal(rebuilt[1], dz.eta_m[i, A0:])):
            raise SystemExit(f"the proofs of person {i} do not rebuild the innovations")
    arms = {name: first_alarms(world) for name, world in worlds.items()}
    blocks = {f"{x}_against_{y}": comparison_block(arms, x, y, horizons) for x, y in COMPARISONS}
    rates = {name: {f"{key}|by_{h}d": round(float(np.mean(first < h)), 4) for key, first in arm.items() for h in horizons}
             for name, arm in arms.items()}
    head = blocks["C_against_A"]
    return {
        "experiment": "VRF equivalence",
        "label": "Prototype. The cryptography here has not been independently audited.",
        "setup": dict(seed=SEED, n_persons=n_persons, audit_days=audit_days, warmup_days=params.warmup_days,
                      horizons=list(horizons), design=DESIGN, budget_bpm2=BUDGET, population=params.population,
                      kinds=list(KINDS), tiers=list(TIERS), arms=ARMS, level=LEVEL,
                      vrf="ECVRF-EDWARDS25519-SHA512-TAI (RFC 9381)", chain=cache.chain.name,
                      first_round=numbers[0], last_round=numbers[-1], rounds_used=len(numbers),
                      rounds_verified_in_this_run=verified,
                      persons_whose_proofs_were_verified=min(PROOF_CHECK_PERSONS, n_persons)),
        "rates": rates,
        "comparisons": blocks,
        "result": dict(
            criterion="no cell of arm C against arm A rejects at 5% after the Bonferroni correction",
            not_distinguishable=head["not_distinguishable"], cells=head["n_cells"],
            cells_rejected=head["cells_rejected"], smallest_p_value=head["smallest_p_value"],
            a_difference_this_run_could_have_missed=head["widest_ci_half_width"],
            yardstick_two_keyed_hash_arms_not_distinguishable=blocks["B_against_A"]["not_distinguishable"]),
    }


def timing(evaluations: int = 300) -> dict:
    rng = np.random.default_rng(1)
    key, alphas = rng.bytes(32), [vrf_stream.day_alpha(rng.bytes(32)) for _ in range(evaluations)]
    pk = vrf.public_key(key)
    t0 = time.perf_counter(); out = [vrf.evaluate(key, a) for a in alphas]; t1 = time.perf_counter()
    assert all(vrf.verify(pk, a, pi) == beta for a, (beta, pi) in zip(alphas, out)); t2 = time.perf_counter()
    prove_ms, verify_ms = 1000 * (t1 - t0) / evaluations, 1000 * (t2 - t1) / evaluations
    return dict(note="measured on one machine; not reproducible from a seed", evaluations=evaluations,
                prove_ms_per_person_day=round(prove_ms, 2), verify_ms_per_person_day=round(verify_ms, 2),
                one_process_minutes_for_728_persons_5_years=round(728 * 1834 * prove_ms / 60000, 1),
                python=platform.python_version(), machine=f"{platform.system()} {platform.machine()}")


def print_report(res: dict, clock: dict | None) -> None:
    s = res["setup"]
    print(f"\nVRF equivalence: {s['n_persons']} {s['population']} persons, {s['audit_days']} audit days, {s['design']} dither, "
          f"D = {s['budget_bpm2']} bpm^2")
    for name, text in s["arms"].items():
        print(f"  arm {name}: {text}")
    last = f"by_{s['horizons'][-1]}d"
    print(f"\nshare of persons with an alarm by day {s['horizons'][-1]}: arm A / B / C, and C against A")
    print(f"{'service':20s}{'tier':14s}{'A':>8s}{'B':>8s}{'C':>8s}{'C - A':>9s}{'95% interval':>20s}{'p':>9s}")
    cells = res["comparisons"]["C_against_A"]["cells"]
    for kind in s["kinds"]:
        for tier in s["tiers"]:
            key = f"{kind}|{tier}|{last}"
            c = cells[key]
            print(f"{kind:20s}{tier:14s}{res['rates']['A'][key]:8.3f}{res['rates']['B'][key]:8.3f}{res['rates']['C'][key]:8.3f}"
                  f"{c['difference']:9.3f}{'[' + format(c['ci95'][0], '.3f') + ', ' + format(c['ci95'][1], '.3f') + ']':>20s}"
                  f"{c['p_value']:9.3f}")
    r = res["result"]
    print(f"\nCriterion: {r['criterion']} ({r['cells']} cells, threshold {res['comparisons']['C_against_A']['bonferroni_threshold']}).")
    print(f"Result: arm C is {'NOT distinguishable' if r['not_distinguishable'] else 'DISTINGUISHABLE'} from arm A; "
          f"smallest p-value {r['smallest_p_value']}" + (f"; rejected: {r['cells_rejected']}" if r["cells_rejected"] else "") + ".")
    print(f"A difference of up to about {100 * r['a_difference_this_run_could_have_missed']:.1f} percentage points in a cell "
          "could have been missed. Not rejecting is not a proof of equality.")
    b = res["comparisons"]["B_against_A"]
    print(f"Yardstick, two keyed-hash arms (B against A): {'not distinguishable' if b['not_distinguishable'] else 'DISTINGUISHABLE'}; "
          f"smallest p-value {b['smallest_p_value']}.")
    if clock:
        print(f"\nVRF time per person and day on this machine: proof {clock['prove_ms_per_person_day']} ms, "
              f"verification {clock['verify_ms_per_person_day']} ms; 728 persons over 5 years would take about "
              f"{clock['one_process_minutes_for_728_persons_5_years']:.0f} minutes in one process.")


def main() -> None:
    ap = argparse.ArgumentParser(description="VRF equivalence: does the audit behave the same when the innovations come from the VRF?")
    ap.add_argument("--out", default=str(ROOT / "results" / "vrf"))
    ap.add_argument("--persons", type=int, default=N_PERSONS)
    ap.add_argument("--audit-days", type=int, default=AUDIT_DAYS)
    ap.add_argument("--no-verify-rounds", action="store_true", help="skip the BLS check of the rounds (about 2 minutes)")
    args = ap.parse_args()
    t0 = time.time()
    res = run(args.persons, args.audit_days, verify_rounds=not args.no_verify_rounds)
    clock = timing()
    print_report(res, clock)
    path = write_json(res, Path(args.out), "equivalence.json")
    clock_path = write_json(clock, Path(args.out), "timing.json")
    print(f"\nwrote {path} and {clock_path} in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
