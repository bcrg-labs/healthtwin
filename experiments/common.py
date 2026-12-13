from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

from healthtwin.config import SimParams

ROOT = Path(__file__).resolve().parents[1]


def load_reference(ref_dir: Path, setup: dict) -> dict | None:
    for main, sub in (("results_quick.json", "quick"), ("results.json", "full")):
        path = ref_dir / main
        if not path.is_file():
            continue
        ref = json.loads(path.read_text())
        r = ref["setup"]
        if (setup["n_persons"], setup["audit_days"], setup["warmup_days"]) != (
                r["N"], r["audit_days"], r["warmup_days"]):
            continue
        for name in ("frontier_k120", "extra"):
            f = ref_dir / sub / f"results_{name}.json"
            ref[name] = json.loads(f.read_text()) if f.is_file() else {}
        return ref
    return None


def write_json(res: dict, out_dir: Path, name: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / name
    with open(path, "w") as f:
        json.dump(res, f, indent=1)
        f.write("\n")
    return path


def audit_dates(world) -> list[str] | None:
    cal = world.calendar
    return None if cal is None else [cal.audit_start.isoformat(), cal.audit_end.isoformat()]


def package_params(params: SimParams, doc: dict) -> SimParams:
    n = doc.get("package", {}).get("n_persons", params.n_persons)
    return replace(params, n_persons=n)
