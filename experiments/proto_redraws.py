from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np

from healthtwin.config import SimParams
from healthtwin.dither import laws, vrf_stream
from healthtwin.gen import services, streams
from healthtwin.proto import twin as tw
from healthtwin.protocol import drand
from healthtwin.real.replay import REAL_OVERRIDES
from healthtwin.simulate import World, build_world, run_audit

from common import ROOT, write_json

SEED = 20261115
AUDIT_DAYS = 730
POPULATION_PERSONS = 300
HMAC_REDRAWS, HMAC_REDRAW_SEED = 400, 99
VRF_REDRAWS, VRF_REDRAW_SEED = 200, 123
KIND, SERVICE_SEED = "cheat_same", 4
DESIGN, BUDGET = "twolayer", 0.5
CONSTANTS = ("short", "experiment")


class _SameNoise:
    def __init__(self, noise: np.ndarray):
        self.noise = noise

    def normal(self, size):
        return np.repeat(self.noise[:, :size[1]], size[0], axis=0)


def population_params(constants: str, n_persons: int, audit_days: int) -> SimParams:
    extra = dict(REAL_OVERRIDES, population="synthea") if constants == "short" else {}
    return SimParams(seed=SEED, n_persons=n_persons, audit_days=audit_days, **dict(extra, horizons=(audit_days,)))


def e_summary(first: np.ndarray, log_e_last: np.ndarray, at_or_below: float | None = None) -> dict:
    e = np.exp(log_e_last)
    out = dict(alarm_share=round(float(np.isfinite(first).mean()), 4), median_e=float(np.median(e)),
               share_below_0_1=round(float((e < 0.1).mean()), 4), share_below_1=round(float((e < 1).mean()), 4))
    if at_or_below is not None:
        out["share_at_or_below_the_seeded_run"] = round(float((e <= at_or_below).mean()), 4)
    return out


def tiers(audit, seeded: dict | None = None) -> dict:
    first = audit.first_alarms()
    at = (lambda key: None) if seeded is None else (lambda key: seeded[key])
    out = {"public": e_summary(first["public"], audit.log_e_public()[:, -1], at("public_e"))}
    for K, path in audit.log_e_private().items():
        out[f"private_k{K}"] = e_summary(first[f"private_k{K}"], path[:, -1], at(f"private_e_k{K}"))
    return out


def population(constants: str, n_persons: int, audit_days: int) -> dict:
    p = population_params(constants, n_persons, audit_days)
    world = build_world(p)
    des = world.design(DESIGN, BUDGET)
    y = services.service(KIND, world.d, des.Up, np.random.default_rng(SERVICE_SEED), world.mU, p.warmup_days,
                         rho2=p.rho2_moderate, scale_from=p.scale_from_day)
    return dict(n_persons=n_persons, innovations="keyed hash, simulated beacon",
                tiers=tiers(run_audit(world, y, des, keep_paths=True)))


def real_rounds(p: SimParams, cache: drand.DrandCache) -> tuple[list[bytes], list[bytes]]:
    A0 = p.warmup_days
    numbers = cache.round_numbers[:p.n_days - (A0 - 1)]
    if len(numbers) < p.n_days - (A0 - 1):
        raise SystemExit("the rounds file is too short for this audit")
    beacons = [bytes(32)] * (A0 - 1) + [drand.randomness(cache.signature(r)) for r in numbers]
    contexts = [b""] * (A0 - 1) + [vrf_stream.drand_context(cache.chain.chain_hash, r) for r in numbers]
    return beacons, contexts


def audit_rows(p: SimParams, d1: dict, dz: laws.Dither):
    R, A0 = len(dz.keys), p.warmup_days
    d = {k: np.repeat(v, R, axis=0) for k, v in d1.items()}
    mU, medU = streams.warmup_stats(d["U"], A0)
    world = World(params=p, d=d, mU=mU, medU=medU, dz=dz)
    des = world.design(DESIGN, BUDGET)
    noise = np.random.default_rng(SERVICE_SEED).normal(size=(1, p.n_days))
    y = services.service(KIND, d, des.Up, _SameNoise(noise), mU, A0, rho2=p.rho2_moderate, scale_from=p.scale_from_day)
    return run_audit(world, y, des, keep_paths=True), des, 0.8 * noise[0]


def dither(p: SimParams, U: np.ndarray, keys: list[bytes], beacons: list[bytes], source: str,
           contexts: list[bytes] | None = None) -> laws.Dither:
    return laws.Dither(keys, beacons, np.repeat(U, len(keys), axis=0), p.warmup_days, p.private_window, p.irf_len,
                       p.prf_mapping, p.matched_init, p.matched_ar_order, source=source, contexts=contexts)


def seeded_run(p: SimParams, d1: dict, key: bytes, beacons: list[bytes], contexts: list[bytes]) -> dict:
    A0, T = p.warmup_days, p.audit_days
    audit, des, noise = audit_rows(p, d1, dither(p, d1["U"], [key], beacons, "vrf", contexts))
    first = audit.first_alarms()
    public, private = audit.log_e_public()[0], {K: path[0] for K, path in audit.log_e_private().items()}
    day = lambda label: None if not np.isfinite(first[label][0]) else int(first[label][0])
    marks = sorted(set(range(29, T, 30)) | {T - 1})
    out = dict(innovations="VRF, real drand rounds", public_e=math.exp(float(public[-1])), public_alarm_day=day("public"),
               along_the_audit={"audit_day": [m + 1 for m in marks], "public_e": [float(np.exp(public[m])) for m in marks]})
    for K, path in private.items():
        e = np.exp(path)
        out[f"private_e_k{K}"] = float(e[-1])
        out[f"private_alarm_day_k{K}"] = day(f"private_k{K}")
        out[f"private_k{K}_lowest"] = {"e": float(e.min()), "audit_day": int(e.argmin()) + 1,
                                       "growth_from_lowest_to_last": float(e[-1] / e.min())}
        out["along_the_audit"][f"private_e_k{K}"] = [float(e[m]) for m in marks]
    shift = (des.Up - np.repeat(d1["U"], 1, axis=0))[0, A0:A0 + T]
    eps = noise[A0:A0 + T]
    b = float(services.use_scale(d1["U"], KIND, p.rho2_moderate, A0, p.scale_from_day)[0, 0])
    corr = float(np.corrcoef(shift, eps)[0, 1])
    added, against = b * float((shift ** 2).sum()), float((shift * eps).sum())
    out["dither_against_service_noise"] = dict(
        use_coefficient_b=round(b, 4), correlation=round(corr, 4), in_standard_deviations=round(corr * math.sqrt(T), 2),
        sum_of_b_times_shift_squared=round(added, 1), sum_of_shift_times_noise=round(against, 1),
        share_of_the_use_term_cancelled=round(-against / added, 3))
    return out


def run(audit_days: int = AUDIT_DAYS, population_persons: int = POPULATION_PERSONS, hmac_redraws: int = HMAC_REDRAWS,
        vrf_redraws: int = VRF_REDRAWS, cache: drand.DrandCache | None = None, verbose: bool = True) -> dict:
    cache = drand.DrandCache.load() if cache is None else cache
    say = (lambda *a: print(*a, flush=True)) if verbose else (lambda *a: None)
    res: dict = {
        "experiment": "prototype: one person, one key",
        "label": "Prototype. The cryptography here has not been independently audited.",
        "setup": dict(seed=SEED, audit_days=audit_days, service=KIND, service_seed=SERVICE_SEED, design=DESIGN,
                      budget_bpm2=BUDGET, population_persons=population_persons, hmac_redraws=hmac_redraws,
                      hmac_redraw_seed=HMAC_REDRAW_SEED, vrf_redraws=vrf_redraws, vrf_redraw_seed=VRF_REDRAW_SEED,
                      note="seeds were fixed before the results were seen and are not to be changed afterwards"),
        "constants": {},
    }
    for constants in CONSTANTS:
        t0 = time.time()
        p = tw.prototype_params(audit_days, SEED, "synthea", constants)
        d1, key = tw.simulated_person(p)
        beacons, contexts = real_rounds(p, cache)
        block = dict(warmup_days=p.warmup_days, private_windows_days=[K for K in p.private_windows if K < audit_days],
                     population=population(constants, population_persons, audit_days),
                     seeded_run=seeded_run(p, d1, key, beacons, contexts))
        seeded = block["seeded_run"]
        rng = np.random.default_rng(HMAC_REDRAW_SEED)
        keys, sim_beacons = laws.draw_keys_and_beacons(rng, hmac_redraws, p.n_days)
        audit, _, _ = audit_rows(p, d1, dither(p, d1["U"], keys, sim_beacons, "hmac"))
        block["key_drawn_again_keyed_hash"] = dict(redraws=hmac_redraws, innovations="keyed hash, simulated beacon",
                                                   tiers=tiers(audit, seeded))
        if constants == "experiment" and vrf_redraws:
            rng = np.random.default_rng(VRF_REDRAW_SEED)
            vrf_keys = [key] + [rng.bytes(32) for _ in range(vrf_redraws - 1)]
            audit, _, _ = audit_rows(p, d1, dither(p, d1["U"], vrf_keys, beacons, "vrf", contexts))
            first_public = math.exp(float(audit.log_e_public()[0, -1]))
            if first_public != seeded["public_e"]:
                raise SystemExit("the first redraw is not the seeded run")
            block["key_drawn_again_vrf"] = dict(redraws=vrf_redraws, innovations="VRF, the same real drand rounds",
                                                first_key_is_the_seeded_run=True, tiers=tiers(audit, seeded))
        res["constants"][constants] = block
        say(f"  {constants} constants done ({time.time() - t0:.0f} s)")
    return res


def print_report(res: dict) -> None:
    s = res["setup"]
    print(f"\nOne person, one key: service {s['service']}, {s['audit_days']} audit days, {s['design']} dither")
    for constants, block in res["constants"].items():
        run_, windows = block["seeded_run"], block["private_windows_days"]
        print(f"\n{constants} constants ({block['warmup_days']} warm-up days, private windows {windows})")
        print(f"  seeded run (VRF, real rounds): public e {run_['public_e']:.4g} (alarm day {run_['public_alarm_day']}); "
              + "; ".join(f"private K={K}: e {run_[f'private_e_k{K}']:.4g} (alarm day {run_[f'private_alarm_day_k{K}']})" for K in windows))
        n = run_["dither_against_service_noise"]
        print(f"    dither against the service's noise: correlation {n['correlation']} ({n['in_standard_deviations']} sd); "
              f"{100 * n['share_of_the_use_term_cancelled']:.0f}% of the use term cancelled")
        rows = [("population of %d (keyed hash)" % block["population"]["n_persons"], block["population"]["tiers"]),
                ("this person, %d keys (keyed hash)" % block["key_drawn_again_keyed_hash"]["redraws"], block["key_drawn_again_keyed_hash"]["tiers"])]
        if "key_drawn_again_vrf" in block:
            rows.append(("this person, %d keys (VRF)" % block["key_drawn_again_vrf"]["redraws"], block["key_drawn_again_vrf"]["tiers"]))
        print(f"  {'':36s}{'tier':>13s}{'alarm':>8s}{'median e':>10s}{'e < 0.1':>9s}{'e < 1':>8s}{'<= seeded':>11s}")
        for name, t in rows:
            for tier, v in t.items():
                seeded = v.get("share_at_or_below_the_seeded_run")
                print(f"  {name:36s}{tier:>13s}{v['alarm_share']:8.3f}{v['median_e']:10.3g}{v['share_below_0_1']:9.3f}"
                      f"{v['share_below_1']:8.3f}{'' if seeded is None else format(seeded, '11.3f')}")
                name = ""


def main() -> None:
    ap = argparse.ArgumentParser(description="One person, one key: how much does a single prototype run say?")
    ap.add_argument("--out", default=str(ROOT / "results" / "proto"))
    args = ap.parse_args()
    t0 = time.time()
    res = run()
    print_report(res)
    path = write_json(res, Path(args.out), "redraws.json")
    print(f"\nwrote {path} in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
