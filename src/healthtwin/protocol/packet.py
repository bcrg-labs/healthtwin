from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from healthtwin.config import SimParams
from healthtwin.dither.laws import WHITE_SHARE, fresh_innovation
from healthtwin.dither.prf import LABEL_MATCHED, LABEL_WHITE, prf_normals
from healthtwin.eproc.public import PublicCache, public_test
from healthtwin.protocol import receipts as rc
from healthtwin.protocol.commit import commitment

PACKET_VERSION = 1

PARAM_FIELDS = ("warmup_days", "audit_days", "pad_days", "fit_start", "ridge", "public_refit_days",
                "public_lambdas", "public_clip", "sd_window_days", "alpha", "prf_mapping")

PACKET_FIELDS = ("version", "params", "design", "budget", "commitment", "commitment_seq",
                 "service_public_key", "declared", "public", "outputs", "beacons", "days",
                 "close_seq", "key", "key_open_seq", "matched_unit_var", "next_commitment",
                 "next_commitment_seq")
DAY_FIELDS = ("day", "declared_seq", "receipt_seq", "receipt_sig", "beacon_seq", "shared_seq",
              "output_seq", "shared_received", "cutoff_sig")
FIELDS_DERIVED_FROM_U = ("matched_unit_var",)


@dataclass
class EvidencePacket:
    params: dict[str, Any]
    design: str
    budget: float
    commitment: str
    commitment_seq: int
    service_public_key: str
    declared: dict[str, list[float]]
    public: dict[str, list[float]]
    outputs: list[float]
    beacons: list[str]
    days: list[dict[str, Any]]
    close_seq: int | None
    key: str | None
    key_open_seq: int | None
    matched_unit_var: float | None
    next_commitment: str | None
    next_commitment_seq: int | None
    version: int = PACKET_VERSION

    def to_json(self) -> str:
        return json.dumps(asdict(self), allow_nan=False, sort_keys=True, indent=1)

    @classmethod
    def from_json(cls, text: str) -> "EvidencePacket":
        doc = json.loads(text)
        unknown = sorted(set(doc) - set(PACKET_FIELDS))
        missing = sorted(set(PACKET_FIELDS) - set(doc))
        if unknown or missing:
            raise ValueError(f"not an evidence packet: unknown fields {unknown}, missing fields {missing}")
        return cls(**doc)

    def write(self, path: str | Path) -> None:
        Path(path).write_text(self.to_json() + "\n", encoding="utf-8")

    @classmethod
    def read(cls, path: str | Path) -> "EvidencePacket":
        return cls.from_json(Path(path).read_text(encoding="utf-8"))

    def sim_params(self) -> SimParams:
        p = self.params
        return SimParams(seed=0, n_persons=1, warmup_days=p["warmup_days"], audit_days=p["audit_days"],
                         pad_days=p["pad_days"], horizons=(p["audit_days"],), alpha=p["alpha"],
                         fit_start=p["fit_start"], ridge=p["ridge"], public_refit_days=p["public_refit_days"],
                         public_lambdas=tuple(p["public_lambdas"]), public_clip=p["public_clip"],
                         sd_window_days=p["sd_window_days"], prf_mapping=p["prf_mapping"], population="real")


@dataclass
class Tamper:
    declare_after_beacon: frozenset[int] = frozenset()
    withheld: frozenset[int] = frozenset()
    no_cutoff: frozenset[int] = frozenset()
    open_key_on_day: int | None = None
    no_next_commitment: bool = False


def build_packet(params: SimParams, declared: dict[str, np.ndarray], public: dict[str, np.ndarray],
                 y: np.ndarray, key: bytes, beacons: Sequence[bytes], design: str, budget: float,
                 matched_unit_var: float | None, service_key: rc.ServiceKey, next_key: bytes,
                 tamper: Tamper | None = None) -> EvidencePacket:
    tamper = tamper or Tamper()
    A0, T = params.warmup_days, params.audit_days
    if WHITE_SHARE[design] == 1.0:
        matched_unit_var = None
    seq = 0
    commit_seq = seq; seq += 1
    days = []
    key_open_seq = None
    for t in range(A0, A0 + T):
        rec: dict[str, Any] = {"day": t}
        digest = rc.declared_digest(t, declared["steps"][t], declared["sleep"][t])
        late = t in tamper.declare_after_beacon
        if late:
            rec["beacon_seq"] = seq; seq += 1
        rec["declared_seq"] = seq; seq += 1
        rec["receipt_seq"] = seq; seq += 1
        rec["receipt_sig"] = service_key.sign(rc.receipt_message(t, digest)).hex()
        if not late:
            rec["beacon_seq"] = seq; seq += 1
        sent = t not in tamper.withheld
        rec["shared_seq"] = seq if sent else None
        seq += 1 if sent else 0
        rec["shared_received"] = sent
        rec["output_seq"] = seq; seq += 1
        rec["cutoff_sig"] = (None if t in tamper.no_cutoff else
                             service_key.sign(rc.cutoff_message(t, t, y[t], sent)).hex())
        days.append(rec)
        if tamper.open_key_on_day == t:
            key_open_seq = seq; seq += 1
    close_seq = seq; seq += 1
    if key_open_seq is None:
        key_open_seq = seq; seq += 1
    next_commitment = None if tamper.no_next_commitment else commitment(next_key, design, budget, matched_unit_var).hex()
    return EvidencePacket(
        params={k: (list(getattr(params, k)) if isinstance(getattr(params, k), tuple) else getattr(params, k))
                for k in PARAM_FIELDS},
        design=design, budget=float(budget),
        commitment=commitment(key, design, budget, matched_unit_var).hex(), commitment_seq=commit_seq,
        service_public_key=service_key.public_bytes.hex(),
        declared={k: [float(v) for v in declared[k]] for k in ("steps", "sleep")},
        public={"weekend": [float(v) for v in public["weekend"]], "season": [float(v) for v in public["season"]],
                "sseason": [float(v) for v in public["sseason"]], "weather": [float(v) for v in public["W"]]},
        outputs=[float(v) for v in y], beacons=[beacons[t].hex() for t in range(A0, A0 + T)], days=days,
        close_seq=close_seq, key=key.hex(), key_open_seq=key_open_seq,
        matched_unit_var=None if matched_unit_var is None else float(matched_unit_var),
        next_commitment=next_commitment, next_commitment_seq=None if next_commitment is None else seq)


def packet_for_person(world, row: int, des, y: np.ndarray, service_key: rc.ServiceKey, next_key: bytes,
                      tamper: Tamper | None = None) -> EvidencePacket:
    d, dz = world.d, world.dz
    return build_packet(world.params, {"steps": d["steps"][row], "sleep": d["sleep"][row]},
                        {k: d[k][row] for k in ("weekend", "season", "sseason", "W")},
                        y[row], dz.keys[row], dz.beacons, des.name, des.budget, float(dz.unit_var[row]),
                        service_key, next_key, tamper)


@dataclass
class VerifyResult:
    valid: bool
    violations: list[str]
    e_value: float
    log_e_path: np.ndarray | None
    first_alarm: float
    alarm: bool = field(init=False)
    warnings: list[str] = field(default_factory=list)
    report: Any = None

    def __post_init__(self) -> None:
        self.alarm = bool(self.valid and np.isfinite(self.first_alarm))


def fresh_from_packet(packet: EvidencePacket) -> np.ndarray:
    p = packet.sim_params()
    A0, T, n = p.warmup_days, p.audit_days, len(packet.outputs)
    key = bytes.fromhex(packet.key)
    rounds = [bytes.fromhex(b) for b in packet.beacons]
    eta_w = np.zeros((1, n)); eta_m = np.zeros((1, n))
    eta_w[:, A0:A0 + T] = prf_normals([key], rounds, LABEL_WHITE, p.prf_mapping)
    eta_m[:, A0:A0 + T] = prf_normals([key], rounds, LABEL_MATCHED, p.prf_mapping)
    unit = np.array([1.0 if packet.matched_unit_var is None else packet.matched_unit_var])
    return fresh_innovation(eta_w, eta_m, packet.design, packet.budget, unit)


def public_e_from_packet(packet: EvidencePacket):
    p = packet.sim_params()
    row = lambda xs: np.asarray(xs, dtype=float)[None, :]
    d = dict(steps=row(packet.declared["steps"]), sleep=row(packet.declared["sleep"]),
             weekend=row(packet.public["weekend"]), season=row(packet.public["season"]),
             sseason=row(packet.public["sseason"]), W=row(packet.public["weather"]))
    return public_test(row(packet.outputs), PublicCache(d, p), fresh_from_packet(packet), keep_paths=True)


def verify(packet: EvidencePacket) -> VerifyResult:
    from healthtwin.protocol.rules import check_packet
    report = check_packet(packet)
    if not report.valid:
        return VerifyResult(False, report.violations, 0.0, None, float("inf"))
    res = public_e_from_packet(packet)
    path = res.log_e_path[0]
    return VerifyResult(True, [], math.exp(float(path[-1])), path, float(res.first_alarm[0]))
