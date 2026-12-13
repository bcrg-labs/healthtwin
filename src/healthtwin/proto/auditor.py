from __future__ import annotations

import argparse
import time

from healthtwin.proto.wire import Clock, ProtocolError, Schedule, serve_forever
from healthtwin.protocol import packet_v2, receipts as rc

PROTOTYPE_NOTICE = "Prototype. The cryptography here has not been independently audited."


class AuditorCore:
    def __init__(self, schedule: Schedule, clock: str = "logical", key_seed: bytes = b"prototype registry"):
        self.schedule = schedule
        self.clock = Clock(clock)
        self.key = rc.ServiceKey.from_seed(key_seed)
        self.registered: dict[str, int] = {}

    def handle(self, name: str, payload: dict) -> dict:
        if name == "key":
            return {"public_key": self.key.public_bytes.hex()}
        if name == "register":
            return self.register(payload)
        if name == "packet":
            return self.packet(payload)
        raise ProtocolError(f"unknown request {name!r}")

    def register(self, payload: dict) -> dict:
        commitment = bytes.fromhex(payload["commitment"])
        if len(commitment) != 32:
            raise ProtocolError("a commitment has 32 bytes")
        before = self.clock.next_unpublished() if self.clock.mode == "wall" else self.schedule.round_of(0)
        if not self.clock.is_future(before):
            raise ProtocolError("the audit rounds of this schedule were already published")
        self.registered[commitment.hex()] = before
        return {"registry_public_key": self.key.public_bytes.hex(), "before_round": before,
                "signature": self.key.sign(rc.registration_message(commitment, before)).hex()}

    def packet(self, payload: dict) -> dict:
        packet = packet_v2.EvidencePacketV2.from_json(payload["packet"])
        for day in packet.days:
            self.clock.saw(day["round"])
        known = self.registered.get(packet.commitment)
        if known is None or known != packet.registration.get("before_round") \
                or packet.registration.get("registry_public_key") != self.key.public_bytes.hex():
            return {"valid": False, "violations": ["R1 the commitment was not registered with this registry"],
                    "warnings": [], "e_value": 0.0, "alarm": False, "first_alarm": None, "timings_ms": {}}
        timings: dict[str, float] = {}
        t0 = time.perf_counter()
        res = packet_v2.verify(packet, timings)
        timings["total_ms"] = 1000 * (time.perf_counter() - t0)
        return {"valid": res.valid, "violations": res.violations, "warnings": res.warnings,
                "e_value": res.e_value, "alarm": res.alarm,
                "first_alarm": int(res.first_alarm) if res.alarm else None,
                "timings_ms": {k: round(v, 2) for k, v in timings.items()}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="The auditor of the prototype: the registry of commitments and the verifier of packets.")
    ap.add_argument("--schedule", required=True, help="FIRST_ROUND,STEP")
    ap.add_argument("--clock", default="logical")
    ap.add_argument("--port", type=int, default=0)
    args = ap.parse_args(argv)
    first, step = (int(v) for v in args.schedule.split(","))
    serve_forever(AuditorCore(Schedule(first, step), args.clock), args.port, "auditor")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
