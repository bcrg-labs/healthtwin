from __future__ import annotations

import base64
import json
import math
from pathlib import Path

import numpy as np

from healthtwin.config import SimParams
from healthtwin.eproc import crowd
from healthtwin.eproc.alarm import mixture_log_e
from healthtwin.real import pmdata, replay
from healthtwin.simulate import World, build_world, run_audit
from healthtwin.story import person_story

ROOT = Path(__file__).resolve().parents[2]

SERVICES = [
    ("honest_coach", "Honest coach: uses steps and sleep only", True),
    ("honest_own_sensor", "Honest, with its own heart-rate sensor", True),
    ("cheat_same", "Cheating: uses today's shared heart rate", False),
    ("cheat_lag1", "Cheating: uses yesterday's shared heart rate", False),
    ("cheat_mean28", "Cheating: uses the 28-day mean of the shared heart rate", False),
]
DESIGNS = [("twolayer", "Two-layer (main design)"), ("white", "White"), ("matched", "Matched")]
BUDGETS = [0.25, 0.5, 1.0]
SEED = 20261115
BOOTSTRAP_DAYS = 1825
RERANDOM_REDRAWS = 500
PMDATA_CITATION = ("PMData: Thambawita et al., PMData: A Sports Logging Dataset, MMSys 2020, "
                   "doi 10.1145/3339825.3394926. Licensed CC BY 4.0. Daily values were derived from "
                   "the Fitbit files; missing days inside the stretch used were filled with the previous value.")


def b64(arr: np.ndarray, dtype: str) -> str:
    return base64.b64encode(np.ascontiguousarray(arr.astype(dtype)).tobytes()).decode("ascii")


def enc16(x: np.ndarray, scale: float = 1.0) -> str:
    return b64(np.clip(np.rint(np.asarray(x, dtype=float) * scale), -32000, 32000), "<i2")


def encu16(x: np.ndarray) -> str:
    return b64(np.clip(np.rint(np.asarray(x, dtype=float)), 0, 65535), "<u2")


def day_or_none(day: float) -> int | None:
    return int(day) if math.isfinite(day) else None


def audits(world: World, design: str, budget: float):
    des = world.design(design, budget)
    out = {}
    for kind, _, honest in SERVICES:
        y = replay.service_output(world, kind, des, 1 if honest else 4)
        out[kind] = (y, run_audit(world, y, des, keep_paths=True))
    return des, out


def pack_world(world: World, rows: list[int], keys: list[str], series: dict, pooled: dict | None) -> None:
    for key, row in zip(keys, rows):
        A0, T = world.params.warmup_days, world.params.audit_days
        series[key] = {"U": enc16(world.U[row, A0:A0 + T]), "steps": encu16(world.d["steps"][row, A0:A0 + T]),
                       "sleep": enc16(world.d["sleep"][row, A0:A0 + T]), "combos": {}}
    for design, _ in DESIGNS:
        for budget in BUDGETS:
            des, res = audits(world, design, budget)
            for key, row in zip(keys, rows):
                combo = {"shift": None, "sv": {}}
                for kind, (y, audit) in res.items():
                    st = person_story(world, audit, y, des, row, kind)
                    combo["shift"] = b64(st.shift, "i1")
                    combo["sv"][kind] = {"y": enc16(st.y, 100), "ep": enc16(st.log10_e_public, 100),
                                         "ev": enc16(st.log10_e_private, 100),
                                         "ap": day_or_none(st.alarm_public),
                                         "av": day_or_none(st.alarm_private)}
                series[key]["combos"][f"{design}|{budget}"] = combo
            if pooled is not None:
                for kind, (_, audit) in res.items():
                    pooled.setdefault((design, budget, kind), []).append(audit.public.increments)


def pool(increment_list: list[np.ndarray], alpha: float) -> dict:
    T = max(inc.shape[2] for inc in increment_list)
    total = np.zeros((increment_list[0].shape[0], T))
    for inc in increment_list:
        total[:, :inc.shape[2]] += inc.sum(1)
    path = mixture_log_e(np.cumsum(total, axis=1)[:, None, :])[0]
    return {"e": enc16(path / math.log(10), 100), "alarm": day_or_none(crowd.first_crossing(path, alpha))}


KIND_LABELS = {
    "honest_coach": "Honest: steps and sleep only", "honest_own_sensor": "Honest, own heart-rate sensor",
    "cheat_same": "Uses today's heart rate", "cheat_lag1": "Uses yesterday's heart rate",
    "cheat_mean7": "Uses the 7-day mean", "cheat_mean28": "Uses the 28-day mean",
    "cheat_insurer": "Bonus when the heart rate is 60 or less",
    "cheat_same_weak": "Uses today's heart rate, weakly", "cheat_mean28_weak": "Uses the 28-day mean, weakly",
}


def load_results(name: str) -> tuple[dict, str] | None:
    for run in ("reproduce", "quick"):
        path = ROOT / "results" / run / name
        if path.is_file():
            return json.loads(path.read_text()), f"results/{run}/{name}"
    return None


def load_e2() -> dict | None:
    got = load_results("e2_frontier.json")
    if got is None:
        return None
    pkg = got[0]["package_profile"]; s = pkg["setup"]; last = f"by_{s['horizons'][-1]}d"
    kinds = sorted({k.split("|")[1] for k in pkg["power"]}, key=lambda k: (k.endswith("_weak"), list(KIND_LABELS).index(k) if k in KIND_LABELS else 99))
    rows = []
    for budget in s["budgets_bpm2"]:
        for kind in kinds:
            cells = {}
            for label in ("public", "private", "private_k35", "private_two_window"):
                v = pkg["power"].get(f"D={budget}|{kind}|twolayer|{label}")
                if v:
                    cells[label] = [v[last], v["median_day"]]
            if cells:
                rows.append({"budget": budget, "kind": kind, "cells": cells})
    return {"source": got[1], "n_persons": s["n_persons"], "audit_days": s["audit_days"],
            "population": s["population"], "labels": KIND_LABELS, "rows": rows}


def load_e3() -> dict | None:
    got = load_results("e3_framing.json")
    if got is None:
        return None
    doc = got[0]; pkg = doc["package_profile"]; s = pkg["setup"]; last = f"by_{s['horizons'][-1]}d"
    a = pkg["attacks"]
    return {"source": got[1], "n_persons": s["n_persons"], "audit_days": s["audit_days"],
            "population": s["population"], "rows": doc["table"],
            "key": {"sealed": [a["A5_key_sealed|public"][last], a["A5_key_sealed|private"][last]],
                    "leaked": [a["A5_key_leaked|public"][last], a["A5_key_leaked|private"][last]]}}


def story_numbers() -> dict | None:
    e1, e2, e3, e5 = (load_results(n) for n in ("e1_validity.json", "e2_frontier.json", "e3_framing.json", "e5_crowd.json"))
    if None in (e1, e2, e3, e5):
        return None
    p1 = e1[0]["package_profile"]; p2 = e2[0]["package_profile"]; p3 = e3[0]["package_profile"]; p5 = e5[0]["package_profile"]
    last = f"by_{p2['setup']['horizons'][-1]}d"
    cell = lambda kind, label: p2["power"][f"D=0.5|{kind}|twolayer|{label}"]
    a = p3["attacks"]
    return {
        "n_persons": p2["setup"]["n_persons"], "audit_days": p2["setup"]["audit_days"],
        "sources": [e1[1], e2[1], e3[1], e5[1]],
        "passive": {"without_nudge": p1["passive_drsign"]["honest_own_sensor"][last],
                    "with_nudge": p1["validity"]["honest_own_sensor|twolayer|private"][last]},
        "crowd": {"single": cell("cheat_same", "public")["median_day"],
                  "groups": [[g, p5["crowd"][f"cheat_same|group{g}"]["median_day"]] for g in p5["setup"]["group_sizes"]
                             if f"cheat_same|group{g}" in p5["crowd"]]},
        "tiers": [{"kind": k, "public": cell(k, "public")[last], "private": cell(k, "private")[last]}
                  for k in ("cheat_same", "cheat_lag1", "cheat_mean7", "cheat_mean28")],
        "framing": {"A1": [a["A1_naive_timing|public"][last], 0.0], "A3": [a["A3_no_cutoff|public"][last], a["A3_with_cutoff|public"][last]],
                    "A4": [a["A4_pair_all_days|public"][last], 0.0], "control": a["A0_control|public"][last],
                    "A2_private": a["A2_tier_mimic|private"][last], "A2_public": a["A2_tier_mimic|public"][last]},
    }


def story_person(persons: list[dict], series: dict) -> dict | None:
    best = None
    for rank, (source, mode) in enumerate((("pmdata", "real"), ("pmdata", "boot"), ("synthea", "real"))):
        for p in persons:
            if p["source"] != source or mode not in p["modes"]:
                continue
            sv = series[f"{p['id']}|{mode}"]["combos"]["twolayer|0.5"]["sv"]
            h, c = sv["honest_coach"], sv["cheat_same"]
            if h["ap"] is None and h["av"] is None and (c["ap"] is not None or c["av"] is not None):
                day = min(x for x in (c["ap"], c["av"]) if x is not None)
                order = (rank, c["ap"] is None, day)
                if best is None or order < best[0]:
                    best = (order, {"id": p["id"], "mode": mode, "by_rule": True})
        if best is not None:
            return best[1]
    return {"id": persons[0]["id"], "mode": "real", "by_rule": False} if persons else None


def story_redraws(person: dict | None, persons: list[dict], rerand: dict, redraws: int,
                  kind: str = "cheat_same") -> dict | None:
    if person is None or person["mode"] != "real" or person["id"] not in rerand:
        return None
    rates = [rerand[p["id"]][kind] for p in persons if p["id"] in rerand]
    info = next(p for p in persons if p["id"] == person["id"])["modes"]["real"]
    return {"n": redraws, "kind": kind, "audit_days": info["T"], "person": rerand[person["id"]][kind],
            "participants": len(rates),
            "mean": {tier: round(float(np.mean([r[tier] for r in rates])), 4) for tier in ("public", "private")}}


def build(with_pmdata: bool, n_synthea: int, pmdata_folder: Path | None = None,
          bootstrap_days: int = BOOTSTRAP_DAYS, redraws: int = RERANDOM_REDRAWS,
          synthea_size: tuple[int, int] = (60, 1825)) -> dict:
    alpha = SimParams().alpha
    persons, series, group, rerand = [], {}, {}, {}

    if with_pmdata:
        usable = replay.usable_series(pmdata.load_all(pmdata_folder))
        pids = list(usable)
        pooled: dict = {}
        for i, pid in enumerate(pids):
            s = usable[pid]
            world = replay.real_world(s, SEED + i)
            pack_world(world, [0], [f"pmdata:{pid}|real"], series, pooled)
            persons.append({"id": f"pmdata:{pid}", "label": f"PMData participant {pid}", "source": "pmdata",
                            "modes": {"real": {"T": world.params.audit_days, "recorded_days": s.n_days,
                                               "filled_days": s.filled_days, "private_threshold": 1 / alpha,
                                               "start": s.frame.index[replay.WARMUP_DAYS].date().isoformat()}}})
            rerand[f"pmdata:{pid}"] = replay.rerandomisation_rates(
                s, tuple(k for k, _, _ in SERVICES), "twolayer", 0.5, redraws, SEED + 100 + i)
            print(f"  {pid}: real length done ({s.n_days} days)", flush=True)
        for (design, budget, kind), incs in pooled.items():
            group[f"real|{design}|{budget}|{kind}"] = pool(incs, alpha)
        world = replay.bootstrap_world(usable, bootstrap_days, SEED)
        pooled = {}
        pack_world(world, list(range(len(pids))), [f"pmdata:{pid}|boot" for pid in pids], series, pooled)
        for p in persons:
            p["modes"]["boot"] = {"T": bootstrap_days, "private_threshold": 1 / alpha,
                                  "start": p["modes"]["real"]["start"]}
        for (design, budget, kind), incs in pooled.items():
            group[f"boot|{design}|{budget}|{kind}"] = pool(incs, alpha)
        print("  bootstrap done", flush=True)

    if n_synthea:
        params = SimParams(seed=SEED, n_persons=synthea_size[0], audit_days=synthea_size[1],
                           horizons=(synthea_size[1],))
        world = build_world(params)
        rows = [int(r) for r in np.linspace(0, params.n_persons - 1, n_synthea).round()]
        keys = [f"synthea:{int(world.persons[r])}|real" for r in rows]
        pack_world(world, rows, keys, series, None)
        for r in rows:
            persons.append({"id": f"synthea:{int(world.persons[r])}", "source": "synthea",
                            "label": f"Synthea person {int(world.persons[r])} (synthetic)",
                            "modes": {"real": {"T": params.audit_days, "private_threshold": 1 / alpha,
                                               "start": world.calendar.audit_start.isoformat()}}})
        print("  synthea done", flush=True)

    chosen = story_person(persons, series)
    return {
        "meta": {"alpha": alpha, "public_threshold": 1 / alpha, "budgets": BUDGETS,
                 "designs": [{"id": d, "label": l} for d, l in DESIGNS],
                 "services": [{"id": k, "label": l, "honest": h} for k, l, h in SERVICES],
                 "bootstrap_days": bootstrap_days, "block_days": replay.BLOCK_DAYS,
                 "rerandom_redraws": redraws, "group_size": sum(p["source"] == "pmdata" for p in persons),
                 "pmdata_citation": PMDATA_CITATION},
        "persons": persons, "series": series, "group": group, "rerand": rerand, "e2": load_e2(),
        "e3": load_e3(), "story": {"person": chosen, "numbers": story_numbers(),
                                   "redraws": story_redraws(chosen, persons, rerand, redraws)},
    }
