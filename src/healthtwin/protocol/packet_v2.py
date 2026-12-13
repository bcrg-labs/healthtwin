from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from healthtwin.config import SimParams
from healthtwin.dither.laws import fresh_innovation
from healthtwin.eproc.public import PublicCache, public_test
from healthtwin.protocol.packet import PARAM_FIELDS, VerifyResult

PACKET_VERSION = 2
LABEL = "Prototype. The cryptography here has not been independently audited."

PACKET_FIELDS = ("version", "label", "params", "design", "budget", "commitment", "registration",
                 "vrf_public_key", "service_public_key", "chain_hash", "declared", "public", "outputs",
                 "days", "close_seq", "proofs_released_on_day", "matched_unit_var")
REGISTRATION_FIELDS = ("registry_public_key", "before_round", "signature", "seq")
DAY_FIELDS = ("day", "round", "round_signature", "proof", "declared_seq", "receipt_seq", "receipt_sig",
              "beacon_seq", "shared_seq", "output_seq", "shared_received", "cutoff_sig")
FIELDS_DERIVED_FROM_U = ("matched_unit_var",)


@dataclass
class EvidencePacketV2:
    params: dict[str, Any]
    design: str
    budget: float
    commitment: str
    registration: dict[str, Any]
    vrf_public_key: str
    service_public_key: str
    chain_hash: str
    declared: dict[str, list[float]]
    public: dict[str, list[float]]
    outputs: list[float]
    days: list[dict[str, Any]]
    close_seq: int | None
    proofs_released_on_day: int | None
    matched_unit_var: float | None
    label: str = LABEL
    version: int = PACKET_VERSION

    def to_json(self) -> str:
        return json.dumps(asdict(self), allow_nan=False, sort_keys=True, indent=1)

    @classmethod
    def from_json(cls, text: str) -> "EvidencePacketV2":
        doc = json.loads(text)
        unknown = sorted(set(doc) - set(PACKET_FIELDS))
        missing = sorted(set(PACKET_FIELDS) - set(doc))
        if unknown or missing:
            raise ValueError(f"not a version 2 evidence packet: unknown fields {unknown}, missing fields {missing}")
        if doc["version"] != PACKET_VERSION:
            raise ValueError(f"not a version 2 evidence packet: version {doc['version']!r}")
        return cls(**doc)

    def write(self, path: str | Path) -> None:
        Path(path).write_text(self.to_json() + "\n", encoding="utf-8")

    @classmethod
    def read(cls, path: str | Path) -> "EvidencePacketV2":
        return cls.from_json(Path(path).read_text(encoding="utf-8"))

    def sim_params(self) -> SimParams:
        p = self.params
        return SimParams(seed=0, n_persons=1, warmup_days=p["warmup_days"], audit_days=p["audit_days"],
                         pad_days=p["pad_days"], horizons=(p["audit_days"],), alpha=p["alpha"],
                         fit_start=p["fit_start"], ridge=p["ridge"], public_refit_days=p["public_refit_days"],
                         public_lambdas=tuple(p["public_lambdas"]), public_clip=p["public_clip"],
                         sd_window_days=p["sd_window_days"], prf_mapping=p["prf_mapping"], population="real")


def packet_params(params: SimParams) -> dict[str, Any]:
    return {k: (list(getattr(params, k)) if isinstance(getattr(params, k), tuple) else getattr(params, k))
            for k in PARAM_FIELDS}


def read_any(path: str | Path):
    text = Path(path).read_text(encoding="utf-8")
    version = json.loads(text).get("version")
    if version == PACKET_VERSION:
        return EvidencePacketV2.from_json(text)
    from healthtwin.protocol.packet import EvidencePacket
    return EvidencePacket.from_json(text)


def public_e_from_innovations(packet: EvidencePacketV2, eta_w: np.ndarray, eta_m: np.ndarray):
    p = packet.sim_params()
    A0, T, n = p.warmup_days, p.audit_days, len(packet.outputs)
    full_w = np.zeros((1, n)); full_m = np.zeros((1, n))
    full_w[0, A0:A0 + T] = eta_w
    full_m[0, A0:A0 + T] = eta_m
    unit = np.array([1.0 if packet.matched_unit_var is None else packet.matched_unit_var])
    zeta = fresh_innovation(full_w, full_m, packet.design, packet.budget, unit)
    row = lambda xs: np.asarray(xs, dtype=float)[None, :]
    d = dict(steps=row(packet.declared["steps"]), sleep=row(packet.declared["sleep"]),
             weekend=row(packet.public["weekend"]), season=row(packet.public["season"]),
             sseason=row(packet.public["sseason"]), W=row(packet.public["weather"]))
    return public_test(row(packet.outputs), PublicCache(d, p), zeta, keep_paths=True)


def verify(packet: EvidencePacketV2, timings: dict[str, float] | None = None) -> VerifyResult:
    from healthtwin.protocol.rules import examine_packet_v2
    timings = {} if timings is None else timings
    report, innovations = examine_packet_v2(packet, timings)
    if not report.valid or innovations is None:
        return VerifyResult(False, report.violations, 0.0, None, float("inf"), report=report)
    t0 = time.perf_counter()
    res = public_e_from_innovations(packet, *innovations)
    timings["e_process_ms"] = 1000 * (time.perf_counter() - t0)
    path = res.log_e_path[0]
    return VerifyResult(True, [], math.exp(float(path[-1])), path, float(res.first_alarm[0]),
                        warnings=list(report.warnings), report=report)


def verdict_doc(packet: EvidencePacketV2, res: VerifyResult) -> dict[str, Any]:
    from healthtwin.protocol.rules import rule_table
    rows = rule_table(res.report)
    validity = [r for r in rows if r["kind"] == "validity"]
    return {
        "label": LABEL,
        "packet": {"version": packet.version, "design": packet.design, "budget": packet.budget,
                   "audit_days": packet.params["audit_days"], "warmup_days": packet.params["warmup_days"]},
        "valid": res.valid, "e_value": res.e_value, "alarm": res.alarm,
        "first_alarm": int(res.first_alarm) if res.alarm else None, "alarm_at": 1 / packet.params["alpha"],
        "violations": list(res.violations), "warnings": list(res.warnings),
        "examined_to_the_end": bool(res.report.complete),
        "log_e_public": None if res.log_e_path is None else [float(v) for v in res.log_e_path],
        "rules": rows,
        "rules_of_validity": {"hold": sum(r["status"] == "holds" for r in validity), "of": len(validity)},
        "checked": {part: {"verified": ok, "of": n} for part, (ok, n) in sorted(res.report.checked.items())},
    }
