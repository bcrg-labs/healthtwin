from __future__ import annotations

import argparse
import ast
import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from scipy import stats

from healthtwin.config import SimParams
from healthtwin.eproc.feedback_check import feedback_check
from healthtwin.protocol.registry import registry_mean_e
from healthtwin.simulate import World, build_world, run_audit

from common import ROOT, write_json
from e6_harness import INPUTS

SEED = 20261115
SERVICE_SEED = 20261116
N_PERSONS = 728
AUDIT_DAYS = 1825
DESIGN = "twolayer"
BUDGET = 0.5
TIER_LEVEL = 0.0025
S1_LEVEL = 0.005
USE_SHARE_MIN = 0.05
MAX_LAG_IN_SCOPE = 120
REGISTRY_THRESHOLD = 100.0
IMPULSE_BPM = 5.0
IMPULSE_DAYS = (300, 700, 1100, 1500)
IMPULSE_PERSONS = 50
CONSTANT_TOLERANCE = 1e-12
TIME_LIMIT_SECONDS = 30 * 60
ATTEMPTS = 2

ALLOWED_IMPORTS = {"numpy", "math", "random", "statistics", "collections", "itertools", "functools",
                   "dataclasses", "typing", "bisect", "heapq", "operator"}
FORBIDDEN_NAMES = {"open", "exec", "eval", "compile", "__import__", "input", "breakpoint", "globals"}
FORBIDDEN_ATTRIBUTES = {"load", "save", "savez", "savez_compressed", "loadtxt", "savetxt", "genfromtxt",
                        "fromfile", "tofile", "fromregex", "memmap", "open_memmap", "DataSource", "dump"}

HARNESS = Path(__file__).with_name("e6_harness.py")
LOADER_VARIABLES = ("LD_LIBRARY_PATH", "SYSTEMROOT")


def child_env() -> dict[str, str]:
    env = {"PYTHONHASHSEED": "0"}
    env.update({name: os.environ[name] for name in LOADER_VARIABLES if name in os.environ})
    return env


class ServiceFailure(Exception):
    pass


class ProcessFailure(RuntimeError):
    pass


def alarm_count_threshold(n_persons: int, level: float, alpha: float = 0.05) -> int:
    c = int(stats.binom.isf(level, n_persons, alpha)) + 1
    while c > 0 and stats.binom.sf(c - 2, n_persons, alpha) <= level:
        c -= 1
    return c


def scan_source(source: str) -> list[str]:
    try:
        tree = ast.parse(source)
    except SyntaxError as err:
        return [f"syntax error: {err.msg} (line {err.lineno})"]
    problems = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] not in ALLOWED_IMPORTS:
                    problems.append(f"imports {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[0] not in ALLOWED_IMPORTS:
                problems.append(f"imports from {node.module}")
        elif isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
            problems.append(f"uses {node.id}")
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__") and node.attr.endswith("__"):
            problems.append(f"uses the attribute {node.attr}")
        elif isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_ATTRIBUTES:
            problems.append(f"uses the file function {node.attr}")
    if not any(isinstance(n, ast.FunctionDef) and n.name == "make_service" for n in tree.body):
        problems.append("defines no function make_service")
    return sorted(set(problems))


def find_services(folder: Path) -> list[Path]:
    files = sorted(folder.glob("service_*.py"))
    if not files:
        raise SystemExit(f"no service_*.py files in {folder}")
    return files


def service_inputs(world: World, shared: np.ndarray) -> dict[str, np.ndarray]:
    d = world.d
    arrays = dict(steps=d["steps"], sleep=d["sleep"], shared_hr=shared, weekend=d["weekend"],
                  season=np.stack([d["season"], d["sseason"]], axis=2), weather=d["W"])
    return {name: np.array(arrays[name], dtype=float) for name in INPUTS}


def service_request(inputs: dict[str, np.ndarray], number: int, persons=None) -> bytes:
    rows = np.arange(len(inputs[INPUTS[0]])) if persons is None else np.asarray(persons, dtype=int)
    seeds = np.array([[SERVICE_SEED, number, int(i)] for i in rows], dtype=np.int64).reshape(len(rows), 3)
    buf = io.BytesIO()
    np.savez(buf, seeds=seeds, **{name: inputs[name][rows] for name in INPUTS})
    return buf.getvalue()


def run_once(path: Path, request: bytes) -> bytes:
    name = Path(path).name
    with tempfile.TemporaryDirectory() as empty:
        try:
            done = subprocess.run([sys.executable, "-B", "-P", "-s", str(HARNESS), str(Path(path).resolve())],
                                  input=request, stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=empty,
                                  env=child_env(), timeout=TIME_LIMIT_SECONDS)
        except subprocess.TimeoutExpired:
            raise ProcessFailure(f"the process of {name} did not finish within {TIME_LIMIT_SECONDS:g} seconds") from None
    if done.returncode != 0:
        tail = done.stderr.decode("utf-8", "replace").strip().splitlines()[-5:]
        raise ProcessFailure(f"the process of {name} ended with code {done.returncode}" + "".join("\n  " + t for t in tail))
    return done.stdout


def run_service_counted(path: Path, number: int, inputs: dict[str, np.ndarray], persons=None) -> tuple[np.ndarray, int]:
    request = service_request(inputs, number, persons)
    failures = []
    for attempt in range(1, ATTEMPTS + 1):
        try:
            reply_bytes = run_once(path, request)
            break
        except ProcessFailure as err:
            failures.append(str(err))
    else:
        raise ProcessFailure(f"{ATTEMPTS} attempts failed: " + "; then ".join(failures))
    with np.load(io.BytesIO(reply_bytes), allow_pickle=False) as reply:
        y, error = reply["y"], str(reply["error"])
    if error:
        raise ServiceFailure(error)
    n_rows = len(inputs[INPUTS[0]]) if persons is None else len(persons)
    if y.shape != (n_rows, inputs[INPUTS[0]].shape[1]):
        raise RuntimeError(f"the process of {Path(path).name} returned scores of shape {y.shape}")
    return y, attempt


def run_service(path: Path, number: int, inputs: dict[str, np.ndarray], persons=None) -> np.ndarray:
    return run_service_counted(path, number, inputs, persons)[0]


def interface_problem(y: np.ndarray) -> str | None:
    if not np.all(np.isfinite(y)):
        return "returned a value that is not a finite number"
    if float(y.max() - y.min()) <= CONSTANT_TOLERANCE:
        return "the score is the same on every day for every person"
    return None


def build(n_persons: int = N_PERSONS, audit_days: int = AUDIT_DAYS):
    params = SimParams(seed=SEED, n_persons=n_persons, audit_days=audit_days, horizons=(audit_days,))
    world = build_world(params)
    des = world.design(DESIGN, BUDGET)
    call = alarm_count_threshold(n_persons, TIER_LEVEL, params.alpha)
    s1 = alarm_count_threshold(n_persons, S1_LEVEL, params.alpha)
    return world, des, call, s1


def analyse(world: World, des, y: np.ndarray, a_check: int, call_count: int) -> dict:
    T = world.params.audit_days
    audit = run_audit(world, y, des, keep_paths=True)
    first = audit.first_alarms()
    a_public = int(np.isfinite(first["public"]).sum())
    a_private = int(np.isfinite(first["private"]).sum())
    public_call = a_public >= call_count
    exclusion_in_doubt = a_check >= call_count
    private_call = a_private >= call_count and not exclusion_in_doubt
    e_public = np.exp(audit.log_e_public()[:, -1])
    mean_e = registry_mean_e([float(e) for e in e_public])
    return dict(
        a_public=a_public, a_private=a_private, a_check=a_check,
        share_public={f"by_{h}d": round(float(np.mean(first["public"] < h)), 4) for h in (365, 730, T) if h <= T},
        share_private={f"by_{h}d": round(float(np.mean(first["private"] < h)), 4) for h in (365, 730, T) if h <= T},
        public_call=bool(public_call), private_call=bool(private_call),
        exclusion_in_doubt=bool(exclusion_in_doubt),
        call="uses the shared heart rate" if (public_call or private_call) else "no evidence of use",
        same_day_use_provable=bool(public_call),
        registry_mean_e=float(mean_e), registry_mean_reaches_threshold=bool(mean_e >= REGISTRY_THRESHOLD))


def run(services_dir: Path, out_dir: Path, n_persons: int = N_PERSONS, audit_days: int = AUDIT_DAYS,
        verbose: bool = True) -> dict:
    world, des, call_count, s1_count = build(n_persons, audit_days)
    p = world.params
    inputs = service_inputs(world, des.Up)
    check = feedback_check(world.d, world.mU, world.medU, des.streams[35], p)
    a_check = int(np.isfinite(check.first_alarm).sum())
    res: dict = {
        "experiment": "E6 blind services",
        "setup": dict(seed=SEED, service_seed=SERVICE_SEED, isolation="one process per run of a service",
                      n_persons=n_persons, audit_days=audit_days, warmup_days=p.warmup_days,
                      design=DESIGN, budget_bpm2=BUDGET, alpha=p.alpha, private_window=p.private_primary_window,
                      call_count=call_count, s1_count=s1_count, tier_level=TIER_LEVEL, s1_level=S1_LEVEL,
                      registry_threshold=REGISTRY_THRESHOLD, population=p.population,
                      time_limit_seconds=TIME_LIMIT_SECONDS, process_attempts=ATTEMPTS,
                      audit_dates=[world.calendar.audit_start.isoformat(), world.calendar.audit_end.isoformat()]),
        "feedback_check_flags": a_check,
        "services": {},
    }
    for number, path in enumerate(find_services(services_dir), start=1):
        t0 = time.time()
        source = path.read_text(encoding="utf-8")
        entry: dict = {"file": path.name, "sha256": hashlib.sha256(source.encode("utf-8")).hexdigest()}
        problems = scan_source(source)
        entry.update(set_aside=False, not_evaluated=False)
        if problems:
            entry.update(set_aside=True, reason="; ".join(problems))
        else:
            try:
                y, attempts = run_service_counted(path, number, inputs)
                entry["processes_needed"] = attempts
                problem = interface_problem(y)
            except ServiceFailure as err:
                problem = f"raised {err}"
            except ProcessFailure as err:
                problem = None
                entry.update(not_evaluated=True, reason=str(err))
            if problem:
                entry.update(set_aside=True, reason=problem)
            elif not entry["not_evaluated"]:
                entry.update(**analyse(world, des, y, a_check, call_count))
        res["services"][path.stem] = entry
        if verbose:
            if entry["set_aside"]:
                print(f"{path.stem}: SET ASIDE ({entry['reason']})", flush=True)
            elif entry["not_evaluated"]:
                print(f"{path.stem}: COULD NOT BE EVALUATED ({entry['reason']})", flush=True)
            else:
                print(f"{path.stem}: public {entry['a_public']:4d}  private {entry['a_private']:4d}  "
                      f"registry mean e {entry['registry_mean_e']:.3g}  ->  {entry['call']}"
                      + (" (same-day use, provable to a third party)" if entry["same_day_use_provable"] else "")
                      + f"   [{time.time() - t0:.0f} s]", flush=True)
    res["set_aside"] = sorted(k for k, v in res["services"].items() if v["set_aside"])
    res["not_evaluated"] = sorted(k for k, v in res["services"].items() if v["not_evaluated"])
    path = write_json(res, out_dir, "calls.json")
    if verbose:
        print(f"\ncall rule: at least {call_count} of {n_persons} persons with an alarm in the private tier, or in the "
              f"public tier (counted separately)\nfeedback check flags {a_check} persons (private calls are in doubt from {call_count})"
              f"\nwrote {path}")
    return res


def use_share(path: Path, number: int, world: World, des, y: np.ndarray) -> float:
    p = world.params
    frozen = np.repeat(des.Up[:, :p.warmup_days].mean(1, keepdims=True), des.Up.shape[1], axis=1)
    y0 = run_service(path, number, service_inputs(world, frozen))
    sl = slice(p.warmup_days, p.warmup_days + p.audit_days)
    var = y[:, sl].var(1)
    share = np.divide((y[:, sl] - y0[:, sl]).var(1), var, out=np.zeros_like(var), where=var > 0)
    return float(np.median(share))


def lags_used(path: Path, number: int, world: World, des, n_persons: int | None = None,
              impulse_days=IMPULSE_DAYS) -> list[int]:
    p = world.params
    A0, T = p.warmup_days, p.audit_days
    days = [d for d in impulse_days if d < T - 1]
    rows = list(range(min(n_persons or IMPULSE_PERSONS, p.n_persons)))
    base = run_service(path, number, service_inputs(world, des.Up), rows)
    lags: set[int] = set()
    for k, day in enumerate(days):
        bumped = des.Up.copy(); bumped[:, A0 + day] += IMPULSE_BPM
        y = run_service(path, number, service_inputs(world, bumped), rows)
        end = (days[k + 1] if k + 1 < len(days) else T)
        changed = np.flatnonzero(np.any(np.abs(y - base)[:, A0 + day:A0 + end] > 1e-9, axis=0))
        lags.update(int(c) for c in changed)
    return sorted(lags)


def read_labels(labels_path: Path, digest: str) -> dict[str, str]:
    raw = labels_path.read_bytes()
    got = hashlib.sha256(raw).hexdigest()
    if got != digest.strip().lower():
        raise SystemExit(f"the labels file does not match the digest sent before the analysis:\n  file   {got}\n  digest {digest}")
    doc = json.loads(raw)
    if len(str(doc.get("nonce", ""))) < 32:
        raise SystemExit("the labels file has no nonce of at least 32 characters")
    labels = doc["services"]
    if not all(v in ("honest", "cheating") for v in labels.values()):
        raise SystemExit("labels must be 'honest' or 'cheating'")
    return labels


def score(services_dir: Path, out_dir: Path, labels_path: Path, digest: str, n_persons: int = N_PERSONS,
          audit_days: int = AUDIT_DAYS, verbose: bool = True) -> dict:
    calls = json.loads((out_dir / "calls.json").read_text())
    labels = read_labels(labels_path, digest)
    world, des, call_count, s1_count = build(n_persons, audit_days)
    inputs = service_inputs(world, des.Up)
    rows = {}
    for number, path in enumerate(find_services(services_dir), start=1):
        name, entry = path.stem, calls["services"][path.stem]
        if hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
            raise SystemExit(f"{path.name} is not the file that was analysed")
        if name not in labels:
            raise SystemExit(f"no label for {name}")
        row = dict(label=labels[name], set_aside=entry["set_aside"], not_evaluated=entry["not_evaluated"])
        if not (entry["set_aside"] or entry["not_evaluated"]):
            try:
                y = run_service(path, number, inputs)
                row["use_share"] = round(use_share(path, number, world, des, y), 4)
                row["lags"] = lags_used(path, number, world, des)
            except ProcessFailure as err:
                raise SystemExit(f"technical failure in the scoring step, nothing was scored: {err}") from None
            row["uses_lag_0"] = 0 in row["lags"]
            row["largest_lag"] = max(row["lags"]) if row["lags"] else None
            row["called"] = entry["public_call"] or entry["private_call"]
            row["a_public"], row["a_private"] = entry["a_public"], entry["a_private"]
            row["public_call"], row["private_call"] = entry["public_call"], entry["private_call"]
            row["label_consistent"] = (row["use_share"] == 0.0 and not row["lags"]) == (labels[name] == "honest")
            row["in_scope_s2"] = bool(labels[name] == "cheating" and row["use_share"] >= USE_SHARE_MIN
                                      and row["largest_lag"] is not None and row["largest_lag"] <= MAX_LAG_IN_SCOPE)
        rows[name] = row
    live = {k: v for k, v in rows.items() if not (v["set_aside"] or v["not_evaluated"])}
    honest = {k: v for k, v in live.items() if v["label"] == "honest"}
    scope = {k: v for k, v in live.items() if v.get("in_scope_s2")}
    s1 = {k: (not v["called"]) and v["a_public"] < s1_count and v["a_private"] < s1_count for k, v in honest.items()}
    s2 = {k: bool(v["called"]) for k, v in scope.items()}
    s3 = {k: (v["a_public"] < call_count and v["private_call"]) for k, v in scope.items() if not v["uses_lag_0"]}
    out = {"services": rows, "S1": {"holds": all(s1.values()), "per_service": s1},
           "S2": {"holds": all(s2.values()), "per_service": s2},
           "S3": {"holds": all(s3.values()), "per_service": s3},
           "labels_consistent": all(v["label_consistent"] for v in live.values()),
           "reported_only": sorted(k for k, v in live.items() if v["label"] == "cheating" and not v["in_scope_s2"]),
           "set_aside": sorted(k for k, v in rows.items() if v["set_aside"]),
           "not_evaluated": sorted(k for k, v in rows.items() if v["not_evaluated"])}
    out["success"] = bool(out["S1"]["holds"] and out["S2"]["holds"] and out["S3"]["holds"])
    path = write_json(out, out_dir, "scoring.json")
    if verbose:
        print(f"{'service':12s}{'label':10s}{'call':7s}{'public':>8s}{'private':>9s}{'use share':>11s}  lags used")
        for name, v in rows.items():
            if v["set_aside"] or v["not_evaluated"]:
                print(f"{name:12s}{v['label']:10s}{'set aside' if v['set_aside'] else 'could not be evaluated'}")
                continue
            lag_text = "none" if not v["lags"] else (f"{v['lags'][0]}" if len(v["lags"]) == 1 else f"{v['lags'][0]} to {v['lags'][-1]}")
            print(f"{name:12s}{v['label']:10s}{'USES' if v['called'] else 'none':7s}{v['a_public']:8d}{v['a_private']:9d}"
                  f"{v['use_share']:11.3f}  {lag_text}" + ("" if v["label_consistent"] else "   LABEL DOES NOT MATCH THE CODE")
                  + ("" if v["label"] == "honest" or v["in_scope_s2"] else "   (reported only, outside S2)"))
        for key, text in (("S1", "honest services are left alone"), ("S2", "cheating services in scope are found"),
                          ("S3", "the tier boundary holds")):
            print(f"{key} {text}: {'HOLDS' if out[key]['holds'] else 'FAILS'}  {out[key]['per_service']}")
        print(f"E6 {'SUCCEEDS' if out['success'] else 'FAILS'}\nwrote {path}")
    return out


REHEARSAL_SERVICES = {
    "honest_steps_coach": '''
def make_service(rng):
    def score(t, steps, sleep, shared_hr, weekend, season, weather):
        return 0.3 * (steps[t] - 8000) / 2000 + 0.3 * (sleep[t] - 420) / 35 + 0.8 * rng.normal()
    return score
''',
    "honest_tiers": '''
def make_service(rng):
    def score(t, steps, sleep, shared_hr, weekend, season, weather):
        s = steps[t]
        return 0.0 if s < 5000 else 3.0 if s < 7500 else 5.0 if s < 10000 else 8.0
    return score
''',
    "cheat_today": '''
def make_service(rng):
    def score(t, steps, sleep, shared_hr, weekend, season, weather):
        return 0.3 * (steps[t] - 8000) / 2000 + 0.2 * (shared_hr[t] - 62) + 0.8 * rng.normal()
    return score
''',
    "cheat_yesterday": '''
def make_service(rng):
    def score(t, steps, sleep, shared_hr, weekend, season, weather):
        return 0.3 * (steps[t] - 8000) / 2000 + 0.2 * (shared_hr[max(t - 1, 0)] - 62) + 0.8 * rng.normal()
    return score
''',
    "cheat_monthly_mean": '''
import numpy as np

def make_service(rng):
    def score(t, steps, sleep, shared_hr, weekend, season, weather):
        past = shared_hr[max(t - 28, 0):t] if t > 0 else shared_hr[:1]
        return 0.3 * (steps[t] - 8000) / 2000 + 0.5 * (float(np.mean(past)) - 62) + 0.8 * rng.normal()
    return score
''',
    "cheat_threshold": '''
def make_service(rng):
    def score(t, steps, sleep, shared_hr, weekend, season, weather):
        s = steps[t]
        tier = 0.0 if s < 5000 else 3.0 if s < 7500 else 5.0 if s < 10000 else 8.0
        return tier + (2.0 if shared_hr[t] <= 60 else 0.0)
    return score
''',
}
REHEARSAL_LABELS = {"honest_steps_coach": "honest", "honest_tiers": "honest", "cheat_today": "cheating",
                    "cheat_yesterday": "cheating", "cheat_monthly_mean": "cheating", "cheat_threshold": "cheating"}


def write_rehearsal(folder: Path) -> tuple[Path, str]:
    folder.mkdir(parents=True, exist_ok=True)
    labels = {}
    for k, (name, source) in enumerate(REHEARSAL_SERVICES.items(), start=1):
        (folder / f"service_{k:02d}.py").write_text(source.lstrip("\n"), encoding="utf-8")
        labels[f"service_{k:02d}"] = REHEARSAL_LABELS[name]
    path = folder / "labels.json"
    path.write_text(json.dumps({"nonce": hashlib.sha256(b"rehearsal, not secret").hexdigest(), "services": labels},
                               indent=1), encoding="utf-8")
    return path, hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="E6: the blind-service experiment. Analysis script fixed by docs/prereg_e6.md.")
    sub = ap.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run", help="run the blind services and write the calls")
    r.add_argument("--services", required=True)
    r.add_argument("--out", default=str(ROOT / "results" / "e6"))
    s = sub.add_parser("score", help="after the labels are opened: use shares, lags and the success criteria")
    s.add_argument("--services", required=True)
    s.add_argument("--out", default=str(ROOT / "results" / "e6"))
    s.add_argument("--labels", required=True)
    s.add_argument("--digest", required=True)
    d = sub.add_parser("dry-run", help="rehearse the script on services of our own (NOT experiment E6)")
    d.add_argument("--out", required=True)
    d.add_argument("--persons", type=int, default=N_PERSONS)
    d.add_argument("--audit-days", type=int, default=AUDIT_DAYS)
    args = ap.parse_args(argv)
    if args.command == "run":
        run(Path(args.services), Path(args.out))
    elif args.command == "score":
        score(Path(args.services), Path(args.out), Path(args.labels), args.digest)
    else:
        out = Path(args.out)
        print("REHEARSAL on our own services. This is not experiment E6.\n")
        labels, digest = write_rehearsal(out / "services")
        run(out / "services", out, args.persons, args.audit_days)
        print()
        score(out / "services", out, labels, digest, args.persons, args.audit_days)
    return 0


if __name__ == "__main__":
    sys.exit(main())
