from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from healthtwin.dither.laws import WHITE_SHARE
from healthtwin.protocol import receipts as rc
from healthtwin.protocol.commit import commitment_to_public_key, opens

PROTOTYPE_NOTICE = "Prototype. The cryptography here has not been independently audited."


@dataclass
class RuleReport:
    violations: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    checked: dict[str, list[int]] = field(default_factory=dict)
    complete: bool = False

    @property
    def valid(self) -> bool:
        return not self.violations

    def count(self, part: str, verified: bool) -> bool:
        c = self.checked.setdefault(part, [0, 0])
        c[0] += bool(verified)
        c[1] += 1
        return bool(verified)

    def broken(self, rule: str) -> bool:
        return any(v.startswith(rule + " ") for v in self.violations)

    def add(self, rule: str, message: str) -> None:
        self.violations.append(f"{rule} {message}")

    def warn(self, rule: str, message: str) -> None:
        self.warnings.append(f"{rule} {message}")


def check_packet(packet) -> RuleReport:
    rep = RuleReport()
    p = packet.params
    A0, T = p["warmup_days"], p["audit_days"]
    n = len(packet.outputs)
    if packet.design not in WHITE_SHARE:
        rep.add("R8", f"unknown design {packet.design!r}")
        return rep
    lengths = {len(packet.declared["steps"]), len(packet.declared["sleep"]), *(len(v) for v in packet.public.values())}
    if lengths != {n} or n < A0 + T or len(packet.beacons) != T or len(packet.days) != T:
        rep.add("R7", "the packet's series do not cover every day")
        return rep

    days = packet.days
    if [r["day"] for r in days] != list(range(A0, A0 + T)):
        rep.add("R5", "the day records are not the audit days in order")
        return rep
    first = min(min(r["declared_seq"], r["beacon_seq"]) for r in days)
    if not packet.commitment_seq < first:
        rep.add("R1", "the commitment does not precede the audit")

    pub = bytes.fromhex(packet.service_public_key)
    last_seq = packet.commitment_seq
    for r in days:
        t = r["day"]
        if not (r["declared_seq"] < r["receipt_seq"] < r["beacon_seq"]):
            rep.add("R2", f"day {t}: declared data or receipt do not precede the beacon round")
        if not r["shared_received"] or r["shared_seq"] is None:
            rep.add("R5", f"day {t}: the shared field was not sent")
        elif not r["beacon_seq"] < r["shared_seq"] < r["output_seq"]:
            rep.add("R3", f"day {t}: the shared field does not follow the beacon round")
        digest = rc.declared_digest(t, packet.declared["steps"][t], packet.declared["sleep"][t])
        if not rc.verify_signature(pub, rc.receipt_message(t, digest), bytes.fromhex(r["receipt_sig"] or "")):
            rep.add("R7", f"day {t}: the receipt does not verify")
        if r["cutoff_sig"] is None:
            rep.add("R4", f"day {t}: no input cut-off statement")
        elif not rc.verify_signature(pub, rc.cutoff_message(t, t, packet.outputs[t], bool(r["shared_received"])),
                                     bytes.fromhex(r["cutoff_sig"])):
            rep.add("R7", f"day {t}: the cut-off statement does not verify")
        if min(r["declared_seq"], r["beacon_seq"]) <= last_seq:
            rep.add("R2", f"day {t}: messages are out of order")
        last_seq = r["output_seq"]

    if packet.key is None or packet.key_open_seq is None or packet.close_seq is None:
        rep.add("R6", "the audit was not closed or the key was not opened")
    else:
        if not (last_seq < packet.close_seq < packet.key_open_seq):
            rep.add("R6", "the key was opened before the audit was closed")
        if packet.next_commitment is None or packet.next_commitment_seq is None \
                or not packet.key_open_seq < packet.next_commitment_seq:
            rep.add("R6", "no new commitment follows the opening of the key")
        if not opens(bytes.fromhex(packet.commitment), bytes.fromhex(packet.key), packet.design,
                     packet.budget, packet.matched_unit_var):
            rep.add("R8", "the opened values do not match the commitment")
    return rep


def examine_packet_v2(packet, timings: dict[str, float] | None = None):
    from healthtwin.dither import vrf, vrf_stream
    from healthtwin.protocol import drand

    rep = RuleReport()
    clock = {"signatures_ms": 0.0, "beacon_rounds_ms": 0.0, "vrf_proofs_ms": 0.0}

    def timed(part: str, fn, *args):
        t0 = time.perf_counter()
        out = fn(*args)
        clock[part] += 1000 * (time.perf_counter() - t0)
        rep.count({"signatures_ms": "signatures", "beacon_rounds_ms": "beacon_rounds", "vrf_proofs_ms": "vrf_proofs"}[part],
                  out is not None and out is not False)
        return out

    def done(innovations=None):
        if timings is not None:
            timings.update(clock)
        return rep, innovations

    p = packet.params
    A0, T = p["warmup_days"], p["audit_days"]
    n = len(packet.outputs)
    if packet.design not in WHITE_SHARE:
        rep.add("R8", f"unknown design {packet.design!r}")
        return done()
    lengths = {len(packet.declared["steps"]), len(packet.declared["sleep"]), *(len(v) for v in packet.public.values())}
    if lengths != {n} or n < A0 + T or len(packet.days) != T:
        rep.add("R7", "the packet's series do not cover every day")
        return done()
    days = packet.days
    if [r["day"] for r in days] != list(range(A0, A0 + T)):
        rep.add("R5", "the day records are not the audit days in order")
        return done()
    try:
        pub = bytes.fromhex(packet.service_public_key)
        vrf_key = bytes.fromhex(packet.vrf_public_key)
        commitment = bytes.fromhex(packet.commitment)
        reg = packet.registration
        registry_key, registry_sig = bytes.fromhex(reg["registry_public_key"]), bytes.fromhex(reg["signature"])
        before_round, reg_seq = int(reg["before_round"]), int(reg["seq"])
        rounds = [int(r["round"]) for r in days]
        round_sigs = [bytes.fromhex(r["round_signature"]) for r in days]
        proofs = [bytes.fromhex(r["proof"] or "") for r in days]
    except (KeyError, TypeError, ValueError):
        rep.add("R7", "the packet is malformed")
        return done()

    chain = drand.QUICKNET
    if packet.chain_hash != chain.chain_hash:
        rep.add("R10", "the packet names another beacon chain than the pinned one")
        return done()
    if not vrf.validate_key(vrf_key):
        rep.add("R8", "the VRF public key is not valid (not a point, or of small order)")
        return done()
    unit = None if WHITE_SHARE[packet.design] == 1.0 else packet.matched_unit_var
    if unit is None and WHITE_SHARE[packet.design] != 1.0:
        rep.add("R8", "the committed filter value is missing")
        return done()
    if commitment_to_public_key(vrf_key, packet.design, packet.budget, unit) != commitment:
        rep.add("R8", "the public key and design do not match the commitment")
    if not timed("signatures_ms", rc.verify_signature, registry_key, rc.registration_message(commitment, before_round), registry_sig):
        rep.add("R1", "the registration of the commitment does not verify")
    if not before_round <= rounds[0]:
        rep.add("R1", "the commitment was registered after the first audit round")
    first = min(min(r["declared_seq"], r["beacon_seq"]) for r in days)
    if not reg_seq < first:
        rep.add("R1", "the commitment does not precede the audit")

    last_seq, last_round = reg_seq, 0
    eta = np.zeros((T, 2))
    for k, r in enumerate(days):
        t = r["day"]
        if not rounds[k] > last_round:
            rep.add("R2", f"day {t}: the beacon round does not follow the round of the day before")
        last_round = max(last_round, rounds[k])
        if not (r["declared_seq"] < r["receipt_seq"] < r["beacon_seq"]):
            rep.add("R2", f"day {t}: declared data or receipt do not precede the beacon round")
        if not r["shared_received"] or r["shared_seq"] is None:
            rep.add("R5", f"day {t}: the shared field was not sent")
        elif not r["beacon_seq"] < r["shared_seq"] < r["output_seq"]:
            rep.add("R3", f"day {t}: the shared field does not follow the beacon round")
        digest = rc.declared_digest(t, packet.declared["steps"][t], packet.declared["sleep"][t])
        if not timed("signatures_ms", rc.verify_signature, pub, rc.receipt_message_v2(t, rounds[k], digest),
                     bytes.fromhex(r["receipt_sig"] or "")):
            rep.add("R7", f"day {t}: the receipt does not verify for this round and these declared data")
        if r["cutoff_sig"] is None:
            rep.add("R4", f"day {t}: no input cut-off statement")
        elif not timed("signatures_ms", rc.verify_signature, pub,
                       rc.cutoff_message_v2(t, rounds[k], packet.outputs[t], bool(r["shared_received"])),
                       bytes.fromhex(r["cutoff_sig"])):
            rep.add("R7", f"day {t}: the cut-off statement does not verify")
        if min(r["declared_seq"], r["beacon_seq"]) <= last_seq:
            rep.add("R2", f"day {t}: messages are out of order")
        last_seq = r["output_seq"]
        if not timed("beacon_rounds_ms", drand.verify_round, rounds[k], round_sigs[k], chain):
            rep.add("R10", f"day {t}: round {rounds[k]} does not carry the signature of the beacon chain")
            continue
        alpha = vrf_stream.day_alpha(drand.randomness(round_sigs[k]), vrf_stream.drand_context(chain.chain_hash, rounds[k]))
        beta = timed("vrf_proofs_ms", vrf.verify, vrf_key, alpha, proofs[k])
        if beta is None:
            rep.add("R11", f"day {t}: the proof does not verify for this round and the committed key")
            continue
        eta[k] = vrf_stream.uniforms_from_output(beta, p["prf_mapping"])

    if packet.close_seq is None or not last_seq < packet.close_seq:
        rep.add("R6", "the audit was not closed after its last day")
    released = packet.proofs_released_on_day
    if released is not None:
        if isinstance(released, bool) or not isinstance(released, int) or not A0 <= released < A0 + T:
            rep.add("R7", "the day on which the proofs were released is not an audit day")
        else:
            s = released - A0
            rep.warn("R9", f"the proofs were released on audit day {s}, before the audit was closed. An alarm is "
                           f"valid. The absence of an alarm does not show that the values of audit day {s} and "
                           f"earlier were not used after day {s}.")
    rep.complete = True
    if not rep.valid:
        return done()
    from scipy.special import ndtri
    eta = ndtri(eta)
    return done((eta[:, 0], eta[:, 1]))


RULES_V2 = (
    ("R1", "validity", "Commitment first", "choosing the key after seeing outputs"),
    ("R2", "validity", "Declared data first, with a receipt", "A1: declared data shaped after the day's randomness is known"),
    ("R3", "validity", "Shared value after the round", "randomness that is no longer fresh on the day it is used"),
    ("R4", "validity", "Cut-off statement every day", "A3: an input sent after the round, outside the receipted data"),
    ("R5", "validity", "No missing day", "A4: withholding the shared value on chosen days"),
    ("R6", "validity", "Audit closed, no secret key opened", "A5: a service that learns the key and uses the true value unseen"),
    ("R7", "validity", "Signatures hold", "declared data or outputs edited afterwards"),
    ("R8", "validity", "Commitment opens to a valid key", "a swapped key, design, budget or filter value; a key of small order"),
    ("R9", "duty", "Proofs stay with the verifier until the close",
     "A5b: a service that learns the randomness of past days and hides delayed use"),
    ("R10", "validity", "Real beacon rounds", "a made-up random number"),
    ("R11", "validity", "Proofs verify", "randomness that does not come from the committed key"),
)


def rule_table(report: RuleReport) -> list[dict]:
    rows = []
    for rule, kind, name, closes in RULES_V2:
        broken = [v for v in report.violations if v.startswith(rule + " ")]
        if kind == "duty":
            warned = [w for w in report.warnings if w.startswith(rule + " ")]
            status = "breach recorded" if warned else "no breach recorded" if report.complete else "not examined"
        else:
            status = "broken" if broken else "holds" if report.complete else "not examined"
        rows.append({"rule": rule, "kind": kind, "name": name, "closes": closes, "status": status,
                     "violations": len(broken)})
    return rows


def check_packet_v2(packet) -> RuleReport:
    return examine_packet_v2(packet)[0]
