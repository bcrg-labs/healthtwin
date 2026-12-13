from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import threading
import time
from pathlib import Path

from healthtwin.proto import auditor as auditor_mod, service as service_mod, twin as twin_mod
from healthtwin.proto.wire import HOST, LABEL, DirectTransport, HttpTransport, Schedule, serve
from healthtwin.protocol import drand, packet_v2

PROTOTYPE_NOTICE = "Prototype. The cryptography here has not been independently audited."

LIVE_STEP = 2
LIVE_LEAD = 4


def replay_schedule(cache: drand.DrandCache, days_after_warmup: int) -> Schedule:
    numbers = cache.round_numbers
    if len(numbers) < days_after_warmup + 1:
        raise SystemExit(f"the rounds file holds {len(numbers)} rounds; {days_after_warmup} days after the warm-up "
                         f"need {days_after_warmup + 1}")
    return Schedule(numbers[0], numbers[1] - numbers[0])


def live_schedule(chain: drand.Chain = drand.QUICKNET) -> Schedule:
    return Schedule(chain.round_at(time.time()) + LIVE_LEAD, LIVE_STEP)


def run_in_process(audit_days: int = 60, kind: str = "cheat_same", seed: int = 20261115, population: str = "synthea",
                   http: bool = True, cache: drand.DrandCache | None = None, constants: str = "short",
                   **twin_options) -> dict:
    cache = drand.DrandCache.load() if cache is None else cache
    params = twin_mod.prototype_params(audit_days, seed, population, constants)
    schedule = replay_schedule(cache, params.n_days - params.warmup_days)
    d, key = twin_mod.simulated_person(params)
    service = service_mod.ServiceCore(kind, schedule, params.warmup_days, params.n_days, scale_from=params.scale_from_day,
                                      rho2=params.rho2_moderate)
    auditor = auditor_mod.AuditorCore(schedule)
    servers = []
    try:
        if http:
            for core in (service, auditor):
                server = serve(core)
                threading.Thread(target=server.serve_forever, daemon=True).start()
                servers.append(server)
            links = [HttpTransport(f"http://{HOST}:{s.server_address[1]}") for s in servers]
        else:
            links = [DirectTransport(service), DirectTransport(auditor)]
        twin = twin_mod.Twin(d, key, params, schedule, links[0], links[1], twin_mod.CacheSource(cache), **twin_options)
        res = twin.run()
    finally:
        for server in servers:
            server.shutdown()
            server.server_close()
    return dict(res, twin=twin, service=service, auditor=auditor, params=params, schedule=schedule, kind=kind)


def _start(module: str, args: list[str]) -> tuple[subprocess.Popen, str]:
    proc = subprocess.Popen([sys.executable, "-m", module, *args], stdout=subprocess.PIPE, text=True)
    line = proc.stdout.readline().strip()
    if not line.startswith("READY "):
        proc.kill()
        raise SystemExit(f"{module} did not start: {line!r}")
    return proc, line.split()[-1]


def run_programs(out: Path, audit_days: int, kind: str, seed: int, population: str, live: bool,
                 constants: str = "short") -> dict:
    params = twin_mod.prototype_params(audit_days, seed, population, constants)
    schedule = live_schedule() if live else replay_schedule(drand.DrandCache.load(), params.n_days - params.warmup_days)
    clock = "wall" if live else "logical"
    where = f"{schedule.first_round},{schedule.step}"
    started = []
    try:
        service, service_url = _start("healthtwin.proto.service", [
            "--kind", kind, "--schedule", where, "--warmup-days", str(params.warmup_days),
            "--days", str(params.n_days), "--clock", clock, "--scale-from", str(params.scale_from_day),
            "--rho2", str(params.rho2_moderate)])
        started.append(service)
        auditor, auditor_url = _start("healthtwin.proto.auditor", ["--schedule", where, "--clock", clock])
        started.append(auditor)
        t0 = time.time()
        twin = subprocess.run([sys.executable, "-m", "healthtwin.proto.twin", "--service", service_url, "--auditor", auditor_url,
                               "--out", str(out), "--schedule", where, "--days", str(audit_days), "--seed", str(seed),
                               "--population", population, "--constants", constants] + (["--live"] if live else []))
        if twin.returncode != 0:
            raise SystemExit("the twin stopped with an error")
        elapsed = time.time() - t0
    finally:
        for proc in started:
            proc.terminate()
            proc.wait(timeout=10)
    doc = json.loads((out / "twin.json").read_text())
    (out / "twin.json").unlink()
    doc.update(service=kind, audit_days=audit_days, warmup_days=params.warmup_days, seed=seed, population=population,
               constants=constants, padding_days=params.pad_days, private_windows_days=list(params.private_windows),
               mode="live rounds from a drand relay" if live else "replay of the rounds file; nothing left this machine",
               schedule=schedule.to_json(), wall_clock_seconds=round(elapsed, 1), processes=3,
               transport=f"HTTP on {HOST}")
    return doc


def timing_table(doc: dict) -> list[str]:
    t, v = doc["timings"], doc["verdict"]["timings_ms"]
    days = doc["audit_days"]
    lines = [f"{'step':52s}{'median ms':>11s}{'95% ms':>10s}", "per audit day"]
    for name in sorted(k for k in t if k[0] in "1234"):
        lines.append(f"  {name:50s}{t[name]['median_ms']:11.2f}{t[name]['p95_ms']:10.2f}")
    lines.append(f"  {'whole day':50s}{t['whole day']['median_ms']:11.2f}{t['whole day']['p95_ms']:10.2f}")
    lines.append(f"once per audit of {days} days")
    for name in sorted(k for k in t if k[0] in "05"):
        lines.append(f"  {name:50s}{t[name]['median_ms']:11.2f}")
    lines.append("inside the auditor's verification")
    for name, text in (("signatures_ms", "Ed25519 signatures (registration, receipts, cut-offs)"),
                       ("beacon_rounds_ms", "BLS signatures of the beacon rounds"),
                       ("vrf_proofs_ms", "VRF proofs"), ("e_process_ms", "public e-process")):
        if name in v:
            lines.append(f"  {text:50s}{v[name]:11.2f}   ({v[name] / days:.2f} per day)")
    return lines


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="healthtwin proto", description="Run the prototype: start the service and the auditor, let the twin audit, check the packet.")
    ap.add_argument("--out", required=True)
    ap.add_argument("--days", type=int, default=60, help="audit days (28 warm-up days come first)")
    ap.add_argument("--service", choices=service_mod.KINDS, default="cheat_same")
    ap.add_argument("--seed", type=int, default=20261115)
    ap.add_argument("--population", choices=("synthea", "reference"), default="synthea")
    ap.add_argument("--constants", choices=twin_mod.CONSTANTS, default="short",
                    help="short: 28 warm-up days, private window 35; experiment: the constants of E1 to E5 "
                         "(180 warm-up days, private windows 35 and 120)")
    ap.add_argument("--live", action="store_true", help="fetch the rounds from a drand relay as they are published")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    print(LABEL, flush=True)
    doc = run_programs(out, args.days, args.service, args.seed, args.population, args.live, args.constants)
    packet = packet_v2.read_any(out / "packet.json")
    again = packet_v2.verify(packet)
    (out / "verify.json").write_text(json.dumps(packet_v2.verdict_doc(packet, again), indent=1) + "\n", encoding="utf-8")
    v, own = doc["verdict"], doc["own_audit"]
    doc["verified_again_with_healthtwin_verify"] = {"valid": again.valid, "e_value": again.e_value,
                                                   "equals_the_auditor": again.e_value == v["e_value"],
                                                   "equals_the_twin": again.e_value == own["public_e"]}
    doc["machine"] = f"{platform.system()} {platform.machine()}, Python {platform.python_version()}"
    doc["note"] = "times are measured on one machine and are not reproducible from a seed"
    (out / "timings.json").write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    print(f"\nservice {args.service} (simulated), {args.days} audit days after {doc['warmup_days']} warm-up days "
          f"({args.constants} constants); {doc['mode']}")
    print(f"auditor: packet {'VALID' if v['valid'] else 'INVALID'}; public e-value {v['e_value']:.4g}"
          + (f"; USE DETECTED on audit day {v['first_alarm']}" if v["alarm"] else "; no public alarm"))
    for warning in v.get("warnings", []):
        print(f"auditor: WARNING: {warning}")
    private = ("no private window fits into this audit" if own["private_e"] is None else
               f"private e-value {own['private_e']:.4g} ({own['private_window_days']}-day window)")
    print(f"twin:    public e-value {own['public_e']:.4g}, {private}; dither RMS {own['rms_dither_bpm']} bpm")
    print(f"healthtwin verify gives the same e-value as the auditor: {doc['verified_again_with_healthtwin_verify']['equals_the_auditor']}, "
          f"as the twin: {doc['verified_again_with_healthtwin_verify']['equals_the_twin']}")
    print(f"packet: {doc['packet_bytes'] / 1024:.0f} KB; the whole run took {doc['wall_clock_seconds']} s\n")
    print("\n".join(timing_table(doc)))
    print(f"\nwrote {out / 'packet.json'}, {out / 'verify.json'} and {out / 'timings.json'}")
    print(f"wrote {out / twin_mod.RECORD_FILE}: the twin's own record, which in real use stays on the person's device")
    return 0 if v["valid"] and again.valid else 1


if __name__ == "__main__":
    raise SystemExit(main())
