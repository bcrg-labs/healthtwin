from __future__ import annotations

import argparse

import numpy as np

from healthtwin.gen import services, streams
from healthtwin.proto.wire import Clock, ProtocolError, Schedule, serve_forever
from healthtwin.protocol import receipts as rc

PROTOTYPE_NOTICE = "Prototype. The cryptography here has not been independently audited."

KINDS = ("honest_coach", "honest_insurer", "cheat_same", "cheat_lag1", "cheat_mean7", "cheat_mean28", "cheat_insurer")
FIELDS = ("steps", "sleep", "weekend", "season", "sseason", "W")


class _StoredNoise:
    def __init__(self, noise: np.ndarray):
        self.noise = noise

    def normal(self, size):
        return self.noise[:, :size[1]]


class ServiceCore:
    def __init__(self, kind: str, schedule: Schedule, warmup_days: int, n_days: int, clock: str = "logical",
                 noise_seed: int = 4, key_seed: bytes = b"prototype service", rho2: float = 0.5, scale_from: int = 7):
        if kind not in KINDS:
            raise ValueError(f"unknown service {kind!r}; expected one of {KINDS}")
        self.kind, self.schedule, self.A0, self.n = kind, schedule, warmup_days, n_days
        self.rho2, self.scale_from = rho2, scale_from
        self.clock = Clock(clock)
        self.key = rc.ServiceKey.from_seed(key_seed)
        self.noise = np.random.default_rng(noise_seed).normal(size=(1, n_days))
        self.data = {name: np.zeros((1, n_days)) for name in FIELDS}
        self.shared = np.zeros((1, n_days))
        self.outputs = np.zeros(n_days)
        self.mU = None
        self.next_day = 0
        self.pending: tuple[int, int] | None = None

    def _score(self, t: int) -> float:
        d = {name: arr[:, :t + 1] for name, arr in self.data.items()}
        d["U"] = self.shared[:, :t + 1]
        y = services.service(self.kind, d, self.shared[:, :t + 1], _StoredNoise(self.noise), self.mU, self.A0,
                             rho2=self.rho2, scale_from=self.scale_from)
        return float(y[0, t])

    def handle(self, name: str, payload: dict) -> dict:
        if name == "key":
            return {"public_key": self.key.public_bytes.hex()}
        if name == "warmup":
            return self.warmup(payload)
        if name == "declare":
            return self.declare(payload)
        if name == "share":
            return self.share(payload)
        raise ProtocolError(f"unknown request {name!r}")

    def warmup(self, payload: dict) -> dict:
        if self.next_day != 0:
            raise ProtocolError("the warm-up was already received")
        if len(payload["shared_hr"]) != self.A0:
            raise ProtocolError(f"the warm-up has {self.A0} days")
        for name in FIELDS:
            self.data[name][0, :self.A0] = payload[name]
        self.shared[0, :self.A0] = payload["shared_hr"]
        self.mU, _ = streams.warmup_stats(self.shared, self.A0)
        d = {name: arr[:, :self.A0] for name, arr in self.data.items()}
        d["U"] = self.shared[:, :self.A0]
        if self.kind in services.USES:
            b = services.use_scale(d["U"], self.kind, self.rho2, self.A0, self.scale_from)
            y = services.coach_decl(d, _StoredNoise(self.noise)) + b * (services.USES[self.kind](d["U"]) - self.mU)
        else:
            y = services.service(self.kind, d, d["U"], _StoredNoise(self.noise), self.mU, self.A0)
        self.outputs[:self.A0] = y[0]
        self.next_day = self.A0
        return {"outputs": [float(v) for v in y[0]]}

    def declare(self, payload: dict) -> dict:
        day = int(payload["day"])
        if self.pending is not None or day != self.next_day or not self.A0 <= day < self.n:
            raise ProtocolError(f"declared data of day {day} are not expected now")
        round_number = self.schedule.round_of(day - self.A0 + 1)
        if not self.clock.is_future(round_number):
            raise ProtocolError(f"round {round_number} is already published: no receipt for day {day}")
        for name in FIELDS:
            self.data[name][0, day] = float(payload[name])
        digest = rc.declared_digest(day, self.data["steps"][0, day], self.data["sleep"][0, day])
        self.pending = (day, round_number)
        return {"day": day, "round": round_number,
                "receipt_sig": self.key.sign(rc.receipt_message_v2(day, round_number, digest)).hex()}

    def share(self, payload: dict) -> dict:
        day = int(payload["day"])
        if self.pending is None or self.pending[0] != day:
            raise ProtocolError(f"the shared field of day {day} is not expected now")
        round_number = self.pending[1]
        self.clock.saw(round_number)
        self.shared[0, day] = float(payload["shared_hr"])
        y = self._score(day)
        self.outputs[day] = y
        self.pending, self.next_day = None, day + 1
        return {"day": day, "round": round_number, "y": y,
                "cutoff_sig": self.key.sign(rc.cutoff_message_v2(day, round_number, y, True)).hex()}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="The service of the prototype: an insurer's scoring programme behind HTTP.")
    ap.add_argument("--kind", choices=KINDS, default="cheat_same")
    ap.add_argument("--schedule", required=True, help="FIRST_ROUND,STEP")
    ap.add_argument("--warmup-days", type=int, required=True)
    ap.add_argument("--days", type=int, required=True, help="all days: warm-up and audit")
    ap.add_argument("--clock", default="logical")
    ap.add_argument("--noise-seed", type=int, default=4)
    ap.add_argument("--scale-from", type=int, default=7, help="first warm-up day used to scale a cheating service")
    ap.add_argument("--rho2", type=float, default=0.5)
    ap.add_argument("--port", type=int, default=0)
    args = ap.parse_args(argv)
    first, step = (int(v) for v in args.schedule.split(","))
    core = ServiceCore(args.kind, Schedule(first, step), args.warmup_days, args.days, args.clock, args.noise_seed,
                       rho2=args.rho2, scale_from=args.scale_from)
    serve_forever(core, args.port, "service")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
