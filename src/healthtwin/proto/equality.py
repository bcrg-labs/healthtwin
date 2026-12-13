from __future__ import annotations

import hashlib
import inspect
import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from healthtwin.dither import laws, vrf_stream
from healthtwin.gen import services, streams
from healthtwin.proto import twin as twin_mod
from healthtwin.proto.service import ServiceCore
from healthtwin.proto.wire import LABEL, Schedule
from healthtwin.protocol import drand
from healthtwin.simulate import World, run_audit

PROTOTYPE_NOTICE = "Prototype. The cryptography here has not been independently audited."

DESIGN, BUDGET = "twolayer", 0.5
NOISE_SEED = inspect.signature(ServiceCore.__init__).parameters["noise_seed"].default
RUN_FILES = ("packet.json", "verify.json", "timings.json", twin_mod.RECORD_FILE)


def experiment_code(params, schedule: Schedule, kind: str, cache: drand.DrandCache | None = None):
    if params.innovation_source != "vrf":
        raise ValueError("the prototype draws its innovations from the VRF")
    cache = drand.DrandCache.load() if cache is None else cache
    d, key = twin_mod.simulated_person(params)
    A0 = params.warmup_days
    numbers = [schedule.round_of(k) for k in range(params.n_days - A0 + 1)]
    beacons = [bytes(32)] * (A0 - 1) + [drand.randomness(cache.signature(r)) for r in numbers]
    contexts = [b""] * (A0 - 1) + [vrf_stream.drand_context(cache.chain.chain_hash, r) for r in numbers]
    dz = laws.Dither([key], beacons, d["U"], A0, params.private_window, params.irf_len, params.prf_mapping,
                     params.matched_init, params.matched_ar_order, source="vrf", contexts=contexts, workers=1)
    mU, medU = streams.warmup_stats(d["U"], A0)
    world = World(params=params, d=d, mU=mU, medU=medU, dz=dz)
    des = world.design(DESIGN, BUDGET)
    y = services.service(kind, d, des.Up, np.random.default_rng(NOISE_SEED), mU, A0, rho2=params.rho2_moderate,
                         scale_from=params.scale_from_day)
    return des, y, run_audit(world, y, des, keep_paths=True)


def compare(prototype: Sequence[Any], experiment: Sequence[Any]) -> dict:
    a, b = list(prototype), [None if v is None else float(v) for v in experiment]
    if len(a) != len(b):
        return {"numbers": max(len(a), len(b)), "differ": max(len(a), len(b)), "largest_difference": None,
                "equal": False, "note": f"lengths {len(a)} and {len(b)}"}
    gaps = [None if x is None or y is None else abs(x - y) for x, y in zip(a, b) if x != y]
    known = [g for g in gaps if g is not None and not math.isnan(g)]
    return {"numbers": len(a), "differ": len(gaps), "largest_difference": max(known) if known else None,
            "equal": not gaps}


def compare_run(folder: str | Path, cache: drand.DrandCache | None = None) -> dict:
    folder = Path(folder)
    missing = [name for name in RUN_FILES if not (folder / name).is_file()]
    if missing:
        raise SystemExit(f"{folder} is not a finished prototype run: {', '.join(missing)} missing")
    read = lambda name: json.loads((folder / name).read_text(encoding="utf-8"))
    packet, verdict, run, record = (read(name) for name in RUN_FILES)
    params = twin_mod.prototype_params(run["audit_days"], run["seed"], run["population"], run["constants"])
    des, y, audit = experiment_code(params, Schedule.from_json(run["schedule"]), run["service"], cache)
    private = audit.log_e_private()
    first = audit.first_alarms()
    parts = {
        "heart rate that was sent, every day": compare(record["sent_heart_rate"], des.Up[0]),
        "score that the twin received, every day": compare(record["score"], y[0]),
        "score in the packet, every day": compare(packet["outputs"], y[0]),
        "public vault of the twin, every audit day": compare(record["log_e_public"], audit.log_e_public()[0]),
        "public vault recomputed by the verifier, every audit day":
            compare(verdict["log_e_public"] or [], audit.log_e_public()[0]),
    }
    for K in sorted(set(private) | {int(k) for k in record["log_e_private"]}):
        parts[f"private vault, {K}-day window, every audit day"] = compare(
            record["log_e_private"].get(str(K), []), private[K][0] if K in private else [])
    labels = sorted(set(first) | set(record["first_alarm"]))
    day = lambda label: None if label not in first or not np.isfinite(first[label][0]) else float(first[label][0])
    parts["day of the first alarm, each vault"] = compare([record["first_alarm"].get(label) for label in labels],
                                                         [day(label) for label in labels])
    gaps = [p["largest_difference"] for p in parts.values() if p["largest_difference"] is not None]
    return {
        "audit_days": run["audit_days"], "warmup_days": run["warmup_days"], "padding_days": run["padding_days"],
        "constants": run["constants"], "service": run["service"], "seed": run["seed"], "population": run["population"],
        "private_windows_days": sorted(private), "schedule": run["schedule"],
        "packet_sha256": hashlib.sha256((folder / "packet.json").read_bytes()).hexdigest(),
        "parts": parts,
        "numbers_compared": sum(p["numbers"] for p in parts.values()),
        "numbers_differing": sum(p["differ"] for p in parts.values()),
        "largest_difference": max(gaps) if gaps else None,
        "all_equal": all(p["equal"] for p in parts.values()),
    }


def compare_runs(folders: Sequence[str | Path]) -> dict:
    cache = drand.DrandCache.load()
    runs = [compare_run(folder, cache) for folder in folders]
    return {
        "label": LABEL,
        "compared": "the prototype (three programs over HTTP, the nudge formed day by day) against the code of the "
                    "experiments (the nudge and the service in one piece, run_audit), as floating-point numbers",
        "all_equal": all(r["all_equal"] for r in runs),
        "numbers_compared": sum(r["numbers_compared"] for r in runs),
        "numbers_differing": sum(r["numbers_differing"] for r in runs),
        "runs": runs,
    }


def lines(doc: dict) -> list[str]:
    out = []
    for r in doc["runs"]:
        windows = ", ".join(str(k) for k in r["private_windows_days"]) or "none fits"
        result = "all equal" if r["all_equal"] else (
            f"{r['numbers_differing']} DIFFER" + ("" if r["largest_difference"] is None
                                                  else f", largest difference {r['largest_difference']:.3g}"))
        out.append(f"{r['audit_days']} audit days, {r['constants']} constants, private windows {windows}: "
                   f"{r['numbers_compared']} numbers compared, {result}")
    return out
