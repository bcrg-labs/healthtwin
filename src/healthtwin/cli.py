from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Sequence

import numpy as np

from healthtwin.config import SimParams, load_params
from healthtwin.eproc.feedback_check import feedback_check
from healthtwin.eproc.form import form_scores, likely_form
from healthtwin.gen import services
from healthtwin.protocol import packet as pk, receipts as rc
from healthtwin.simulate import World, build_world, run_audit

_REPO = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = _REPO / "configs" / "quick.toml"
DISPLAY = "honest_display_feedback"
SERVICE_KINDS = services.HONEST_KINDS + (DISPLAY,) + services.CHEAT_KINDS

def fmt_e(log_e: float) -> str:
    e = math.exp(log_e)
    return f"{e:.1f}" if e < 1000 else f"{e:.2e}"


def service_output(world: World, kind: str, des, seed: int | None = None):
    p = world.params
    if kind == DISPLAY:
        return services.tips_feedback(world.d, des.Up, np.random.default_rng(2 if seed is None else seed), p.warmup_days)
    default = 1 if kind.startswith("honest") else 4
    y = services.service(kind, world.d, des.Up, np.random.default_rng(default if seed is None else seed),
                         world.mU, p.warmup_days, rho2=p.rho2_moderate, scale_from=p.scale_from_day)
    return y, None


def person_report(world: World, kind: str, design: str, budget: float, row: int, day: int | None = None) -> str:
    p = world.params
    A0, T = p.warmup_days, p.audit_days
    day = T - 1 if day is None else day
    if not 0 <= day < T:
        raise ValueError(f"day must be between 0 and {T - 1}")
    des = world.design(design, budget)
    y, d2 = service_output(world, kind, des)
    audit = run_audit(world, y, des, d=d2, keep_paths=True)
    first = audit.first_alarms()
    K = audit.primary_window
    shift = (des.Up - world.U)[row, A0:A0 + day + 1]
    declared = world.d if d2 is None else d2
    check = feedback_check(declared, world.mU, world.medU, des.streams[35], p)

    threshold = 1 / p.alpha

    def verdict(label: str, log_e: float) -> str:
        alarm = first[label][row]
        if alarm <= day:
            return f"USE DETECTED on day {int(alarm)} (e reached {threshold:.0f}; today e = {fmt_e(log_e)})"
        return f"e = {fmt_e(log_e)}  consistent with no use"

    pub = audit.log_e_public()[row, day]
    priv = audit.log_e_private()[K][row, day]
    chk = check.log_e_path[row, day - check.K] if day >= check.K else 0.0
    flagged = check.first_alarm[row] <= day
    lines = [
        f"Service: {kind} (simulated)  Field: resting HR  Declared: steps, sleep  Audit day {day}",
        f"Distortion spent: RMS {math.sqrt(float((shift ** 2).mean())):.2f} bpm; "
        f"{100 * float((shift != 0).mean()):.0f}% of days changed; largest change so far {int(np.abs(shift).max())} bpm "
        f"(never more than {p.clip_bpm})",
        f"Public evidence (verifiable by anyone; same-day use only): {verdict('public', pub)}",
        f"Private evidence (this device; uses up to {K} days):      {verdict('private', priv)}",
    ]
    if first["private"][row] <= day:
        zeta = des.zeta[row:row + 1, A0:A0 + T]
        scores = form_scores(audit.private[K].residuals[row:row + 1, :max(day - K + 1, 2)], zeta)[0]
        lines.append(f"  Most likely form (from the dither; an indication, not a test): {likely_form(scores)}.")
    lines += [
        f"  Guarantee: false alarm at most {100 * p.alpha:.0f}% for each kind of evidence, at any day (alarm at e = {threshold:.0f}).",
        f"  Feedback check (does the dither move your own data?): e = {fmt_e(chk)}  "
        + ("FLAGGED: the private evidence may reflect your own reaction" if flagged else "passed"),
        "Not covered: copies of your heart rate the service obtains elsewhere.",
        "Lagged use cannot be proven to a third party; join a registered group for public evidence.",
    ]
    return "\n".join(lines)


def _world(args) -> World:
    params, doc = load_params(args.config)
    return build_world(params)


def cmd_verify(args) -> int:
    from healthtwin.protocol import packet_v2
    packet = packet_v2.read_any(args.packet)
    p = packet.params
    version2 = isinstance(packet, packet_v2.EvidencePacketV2)
    if version2:
        print(packet_v2.LABEL)
        print(f"packet (version 2: drand rounds, VRF proofs): {packet.design} dither, D = {packet.budget} bpm^2, "
              f"{p['audit_days']} audit days")
        print(f"  registry key {packet.registration.get('registry_public_key', '?')[:16]}..., service key "
              f"{packet.service_public_key[:16]}...: whether these are the right keys is not something a packet can say")
        res = packet_v2.verify(packet)
    else:
        res = pk.verify(packet)
        print(f"packet: {packet.design} dither, D = {packet.budget} bpm^2, {p['audit_days']} audit days")
    if args.json:
        if not version2:
            raise SystemExit("--json is written for version 2 packets (drand rounds, VRF proofs) only")
        Path(args.json).write_text(json.dumps(packet_v2.verdict_doc(packet, res), indent=1) + "\n", encoding="utf-8")
    if not res.valid:
        print(f"INVALID: {len(res.violations)} rule violation(s); the packet is no evidence (e = 0)")
        for v in res.violations[:10]:
            print("  " + v)
        if len(res.violations) > 10:
            print(f"  ... and {len(res.violations) - 10} more")
        return 1
    print("rules of validity (R1 to R8, R10, R11): all hold" if version2 else "rules R1 to R8: all hold")
    if version2:
        from healthtwin.protocol.rules import rule_table
        for row in rule_table(res.report):
            status = row["status"] if row["kind"] == "validity" else f"duty: {row['status']}"
            print(f"  {row['rule']:4s}{status:26s}{row['name']}")
        parts = (("beacon_rounds", "beacon rounds"), ("vrf_proofs", "VRF proofs"), ("signatures", "signatures"))
        print("verified: " + ", ".join(f"{res.report.checked[k][0]} of {res.report.checked[k][1]} {text}"
                                       for k, text in parts if k in res.report.checked))
    for warning in res.warnings:
        print(f"WARNING: {warning}")
    print(f"public e-value on the last audit day: {res.e_value:.4g} (alarm at {1 / p['alpha']:.0f})")
    print(f"verdict: USE DETECTED on audit day {int(res.first_alarm)}" if res.alarm else
          "verdict: no public evidence of same-day use")
    return 0


def cmd_packet(args) -> int:
    world = _world(args)
    des = world.design(args.design, args.budget)
    y, d2 = service_output(world, args.service, des)
    if d2 is not None:
        world = World(params=world.params, d=d2, mU=world.mU, medU=world.medU, dz=world.dz)
    packet = pk.packet_for_person(world, args.person, des, y, rc.ServiceKey.from_seed(args.service.encode()),
                                  np.random.default_rng([world.params.seed, args.person, 99]).bytes(32))
    packet.write(args.out)
    print(f"wrote {args.out}: person {args.person}, service {args.service}, {world.params.audit_days} audit days")
    return 0


def cmd_report(args) -> int:
    print(person_report(_world(args), args.service, args.design, args.budget, args.person, args.day))
    return 0


def cmd_frontier(args) -> int:
    doc = json.loads(Path(args.results).read_text())
    pkg = doc["package_profile"]; s = pkg["setup"]; last = f"by_{s['horizons'][-1]}d"
    labels = [l for l in ("public", "private", "private_k35", "private_two_window")
              if any(k.endswith("|" + l) for k in pkg["power"])]
    print(f"Detection frontier: {s['n_persons']} {s.get('population', '')} persons, {s['audit_days']} audit days, "
          f"{args.design} dither")
    print(f"each cell: share of persons detected by day {s['horizons'][-1]} / median alarm day")
    print(f"{'budget':8s}{'service':20s}" + "".join(f"{l:>20s}" for l in labels))
    for key in sorted({k.rsplit("|", 1)[0] for k in pkg["power"] if f"|{args.design}" in k}):
        budget, kind, _ = key.split("|")
        cells = []
        for l in labels:
            v = pkg["power"][f"{key}|{l}"]
            cells.append(f"{v[last]:.2f}/{'-' if v['median_day'] is None else v['median_day']}")
        print(f"{budget:8s}{kind:20s}" + "".join(f"{c:>20s}" for c in cells))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="healthtwin", description="Audit whether a service uses a shared health field.")
    sub = ap.add_subparsers(dest="command", required=True)

    v = sub.add_parser("verify", help="check an evidence packet and recompute its public e-value")
    v.add_argument("packet")
    v.add_argument("--json", metavar="FILE", help="also write the verdict, rule by rule, to this file (version 2 packets)")
    v.set_defaults(func=cmd_verify)

    def simulated(parser):
        parser.add_argument("--config", default=str(DEFAULT_CONFIG))
        parser.add_argument("--person", type=int, default=0, help="row of the person in the simulated population")
        parser.add_argument("--service", choices=SERVICE_KINDS, default="cheat_same")
        parser.add_argument("--design", default="twolayer")
        parser.add_argument("--budget", type=float, default=0.5)

    k = sub.add_parser("packet", help="write the evidence packet of one simulated person")
    simulated(k)
    k.add_argument("--out", required=True)
    k.set_defaults(func=cmd_packet)

    r = sub.add_parser("report", help="the report a person would see for one service")
    simulated(r)
    r.add_argument("--day", type=int, default=None, help="audit day of the report (default: the last day)")
    r.set_defaults(func=cmd_report)

    sub.add_parser("proto", help="run the end-to-end prototype (real beacon rounds, VRF proofs)", add_help=False)

    f = sub.add_parser("frontier", help="print the detection frontier from a results file")
    f.add_argument("--results", default=str(_REPO / "results" / "reproduce" / "e2_frontier.json"))
    f.add_argument("--design", default="twolayer")
    f.set_defaults(func=cmd_frontier)

    argv = sys.argv[1:] if argv is None else list(argv)
    if argv[:1] == ["proto"]:
        from healthtwin.proto import run
        return run.main(argv[1:])
    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
