from __future__ import annotations

import argparse
import json
import math
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
from scipy.signal import lfilter
from scipy.special import ndtri

from healthtwin.config import SimParams
from healthtwin.dither import laws, vrf, vrf_stream
from healthtwin.dither.spectrum import ar_irf, fit_ar
from healthtwin.gen import streams, synthea_link
from healthtwin.proto.wire import LABEL, HttpTransport, ProtocolError, Schedule, Stopwatch
from healthtwin.protocol import drand, packet_v2, receipts as rc
from healthtwin.protocol.commit import commitment_to_public_key
from healthtwin.real.replay import REAL_OVERRIDES
from healthtwin.simulate import World, run_audit

PROTOTYPE_NOTICE = "Prototype. The cryptography here has not been independently audited."

RELAY = "https://api.drand.sh"
USER_AGENT = "python-urllib drand-rounds"
DECLARED = ("steps", "sleep")
PUBLIC = ("weekend", "season", "sseason", "W")


CONSTANTS = ("short", "experiment")

RECORD_FILE = "on_device_record.json"
RECORD_NOTE = ("The twin's own record of the audit: the true heart rate, the heart rate that was sent and the nudge. "
               "In real use this record stays on the person's device and is shown to nobody. It is written to a "
               "file here only because this person is synthetic.")


def prototype_params(audit_days: int, seed: int, population: str = "synthea", constants: str = "short") -> SimParams:
    if constants == "short":
        kw = dict(REAL_OVERRIDES)
    elif constants == "experiment":
        kw = {}
    else:
        raise ValueError(f"unknown constants {constants!r}; expected one of {CONSTANTS}")
    kw.update(horizons=(audit_days,), population=population, innovation_source="vrf")
    return SimParams(seed=seed, n_persons=1, audit_days=audit_days, **kw)


def simulated_person(params: SimParams) -> tuple[dict[str, np.ndarray], bytes]:
    rng = np.random.default_rng(params.seed)
    if params.population == "synthea":
        d, _, _ = synthea_link.synthea_population(rng, params, None, None)
    else:
        d = streams.generate(rng, 1, params.n_days, params.warmup_days)
    return d, rng.bytes(vrf.SECRET_KEY_BYTES)


class CacheSource:
    name = "rounds file (replay of old rounds)"

    def __init__(self, cache: drand.DrandCache | None = None):
        self.cache = drand.DrandCache.load() if cache is None else cache

    def get(self, round_number: int) -> bytes:
        return self.cache.signature(round_number)


class LiveSource:
    name = "drand relay (live)"

    def __init__(self, relay: str = RELAY, chain: drand.Chain = drand.QUICKNET):
        self.relay, self.chain = relay.rstrip("/"), chain
        self.waited_ms: list[float] = []
        self.arrived_after_ms: list[float] = []

    def get(self, round_number: int) -> bytes:
        wait = self.chain.time_of(round_number) - time.time()
        self.waited_ms.append(1000 * max(wait, 0.0))
        if wait > 0:
            time.sleep(wait)
        for attempt in range(40):
            try:
                request = urllib.request.Request(f"{self.relay}/{self.chain.chain_hash}/public/{round_number}",
                                                 headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
                with urllib.request.urlopen(request, timeout=10) as reply:
                    doc = json.loads(reply.read().decode("utf-8"))
                if doc.get("round") == round_number:
                    self.arrived_after_ms.append(1000 * (time.time() - self.chain.time_of(round_number)))
                    return bytes.fromhex(doc["signature"])
            except (urllib.error.URLError, TimeoutError, ValueError, KeyError):
                pass
            time.sleep(0.25)
        raise ProtocolError(f"round {round_number} could not be fetched")


class Twin:
    def __init__(self, d: dict[str, np.ndarray], secret_key: bytes, params: SimParams, schedule: Schedule,
                 service, auditor, source, design: str = "twolayer", budget: float = 0.5,
                 release_proofs_on_day: int | None = None):
        self.d, self.sk, self.p, self.schedule = d, bytes(secret_key), params, schedule
        self.service, self.auditor, self.source = service, auditor, source
        self.design, self.budget = design, budget
        self.release_proofs_on_day = release_proofs_on_day
        self.proofs_released_on_day: int | None = None
        self.chain = drand.QUICKNET
        self.clock = Stopwatch()
        self.A0, self.T, self.n = params.warmup_days, params.audit_days, params.n_days
        self.U = d["U"]
        self.Up = self.U.copy()
        self.y = np.zeros(self.n)
        self.days: list[dict] = []
        self.rounds: dict[int, bytes] = {}
        self.seq = 0

    def _next_seq(self) -> int:
        self.seq += 1
        return self.seq - 1

    def _round(self, index: int) -> tuple[int, bytes, bytes]:
        number = self.schedule.round_of(index)
        with self.clock.step("2 beacon: get the round"):
            signature = self.source.get(number)
        with self.clock.step("2 beacon: verify the BLS signature"):
            if not drand.verify_round(number, signature, self.chain):
                raise ProtocolError(f"round {number} does not carry the signature of the chain")
        self.rounds[number] = signature
        return number, signature, vrf_stream.drand_context(self.chain.chain_hash, number)

    def prepare(self) -> None:
        p, A0 = self.p, self.A0
        w = laws.WHITE_SHARE[self.design]
        self.public_key = vrf.public_key(self.sk)
        self.phi = fit_ar(self.U, 0, A0, p=p.matched_ar_order)
        self.unit_var = float((ar_irf(self.phi, p.irf_len) ** 2).sum(1)[0])
        self.s_white = math.sqrt(w * self.budget) if w > 0 else 0.0
        self.s_matched = math.sqrt((1 - w) * self.budget / self.unit_var) if w < 1 else 0.0
        unit = None if w == 1.0 else self.unit_var
        self.commitment = commitment_to_public_key(self.public_key, self.design, self.budget, unit)
        with self.clock.step("0 register the commitment"):
            self.registration = dict(self.auditor.call("register", {"commitment": self.commitment.hex()}),
                                     seq=self._next_seq())
        self.service_key = bytes.fromhex(self.service.call("key")["public_key"])
        with self.clock.step("0 send the warm-up"):
            payload = {name: [float(v) for v in self.d[name][0, :A0]] for name in DECLARED + PUBLIC}
            payload["shared_hr"] = [float(v) for v in self.U[0, :A0]]
            self.y[:A0] = self.service.call("warmup", payload)["outputs"]
        self.filter_a = np.r_[1.0, -self.phi[0]]
        self.filter_state = np.zeros(len(self.filter_a) - 1)
        if p.matched_init == "stationary":
            _, signature, context = self._round(0)
            beta, self.init_proof = vrf.evaluate(self.sk, vrf_stream.init_alpha(drand.randomness(signature), context))
            burn = vrf_stream.burn_in_from_output(beta, p.irf_len, p.prf_mapping)
            _, self.filter_state = lfilter([1.0], self.filter_a, burn, zi=self.filter_state)

    def day(self, t: int) -> None:
        index, rec = t - self.A0 + 1, {"day": t}
        steps, sleep = float(self.d["steps"][0, t]), float(self.d["sleep"][0, t])
        with self.clock.step("1 declared data and signed receipt"):
            payload = {"day": t, **{name: float(self.d[name][0, t]) for name in DECLARED + PUBLIC}}
            rec["declared_seq"] = self._next_seq()
            receipt = self.service.call("declare", payload)
            rec["receipt_seq"] = self._next_seq()
            number = self.schedule.round_of(index)
            sig = bytes.fromhex(receipt["receipt_sig"])
            if receipt["round"] != number or not rc.verify_signature(
                    self.service_key, rc.receipt_message_v2(t, number, rc.declared_digest(t, steps, sleep)), sig):
                raise ProtocolError(f"day {t}: the receipt is not for round {number} and these data")
        number, signature, context = self._round(index)
        rec.update(round=number, round_signature=signature.hex(), receipt_sig=receipt["receipt_sig"],
                   beacon_seq=self._next_seq())
        with self.clock.step("3 trace: VRF proof"):
            beta, proof = vrf.evaluate(self.sk, vrf_stream.day_alpha(drand.randomness(signature), context))
        with self.clock.step("3 trace: dither"):
            eta_w, eta_m = (float(v) for v in ndtri(np.array(vrf_stream.uniforms_from_output(beta, self.p.prf_mapping))))
            xm, self.filter_state = lfilter([1.0], self.filter_a, [eta_m], zi=self.filter_state)
            xi = np.zeros((1, 1))
            if self.s_white:
                xi += self.s_white * eta_w
            if self.s_matched:
                xi += self.s_matched * xm[0]
            self.Up[0, t] = laws.transmit(self.U[:, t:t + 1], xi, self.p.clip_bpm)[0, 0]
        rec["proof"] = proof.hex()
        with self.clock.step("4 shared field, score and cut-off statement"):
            rec["shared_seq"] = self._next_seq()
            out = self.service.call("share", {"day": t, "shared_hr": float(self.Up[0, t])})
            rec["output_seq"] = self._next_seq()
            y = float(out["y"])
            if not rc.verify_signature(self.service_key, rc.cutoff_message_v2(t, number, y, True),
                                       bytes.fromhex(out["cutoff_sig"])):
                raise ProtocolError(f"day {t}: the cut-off statement does not verify")
        rec.update(shared_received=True, cutoff_sig=out["cutoff_sig"])
        self.y[t] = y
        self.days.append(rec)
        if self.release_proofs_on_day == t and t < self.A0 + self.T:
            self.proofs_released_on_day = t

    def packet(self) -> packet_v2.EvidencePacketV2:
        close_seq = self._next_seq()
        row = lambda name: [float(v) for v in self.d[name][0]]
        return packet_v2.EvidencePacketV2(
            params=packet_v2.packet_params(self.p), design=self.design, budget=float(self.budget),
            commitment=self.commitment.hex(), registration=self.registration,
            vrf_public_key=self.public_key.hex(), service_public_key=self.service_key.hex(),
            chain_hash=self.chain.chain_hash, declared={k: row(k) for k in DECLARED},
            public={"weekend": row("weekend"), "season": row("season"), "sseason": row("sseason"), "weather": row("W")},
            outputs=[float(v) for v in self.y], days=self.days[:self.T], close_seq=close_seq,
            proofs_released_on_day=self.proofs_released_on_day,
            matched_unit_var=None if laws.WHITE_SHARE[self.design] == 1.0 else self.unit_var)

    def own_audit(self) -> dict:
        p, A0 = self.p, self.A0
        index = lambda t: t - A0 + 1
        numbers = {t: self.schedule.round_of(index(t)) for t in range(A0 - 1, self.n)}
        beacons = [bytes(32)] * (A0 - 1) + [drand.randomness(self.rounds[numbers[t]]) for t in range(A0 - 1, self.n)]
        contexts = [b""] * (A0 - 1) + [vrf_stream.drand_context(self.chain.chain_hash, numbers[t]) for t in range(A0 - 1, self.n)]
        dz = laws.Dither([self.sk], beacons, self.U, A0, p.private_window, p.irf_len, p.prf_mapping, p.matched_init,
                         p.matched_ar_order, source="vrf", contexts=contexts, workers=1)
        mU, medU = streams.warmup_stats(self.U, A0)
        world = World(params=p, d=self.d, mU=mU, medU=medU, dz=dz)
        des = world.design(self.design, self.budget)
        if not np.array_equal(des.Up, self.Up):
            raise RuntimeError("the dither sent day by day differs from the dither computed in one piece")
        audit = run_audit(world, self.y[None, :], des, keep_paths=True)
        self.audit = audit
        first = audit.first_alarms()
        shift = (self.Up - self.U)[0, A0:A0 + self.T]
        K = audit.primary_window
        day = lambda label: None if label not in first or not np.isfinite(first[label][0]) else int(first[label][0])
        private = audit.log_e_private()
        marks = sorted(set(range(29, self.T, 30)) | {self.T - 1})
        path = {"audit_day": [m + 1 for m in marks],
                "public_e": [float(np.exp(audit.log_e_public()[0, m])) for m in marks],
                **{f"private_e_k{w}": [float(np.exp(private[w][0, m])) for m in marks] for w in private}}
        return {"public_e": math.exp(float(audit.log_e_public()[0, -1])),
                "private_e": None if K is None else math.exp(float(private[K][0, -1])),
                "private_e_by_window": {str(w): math.exp(float(private[w][0, -1])) for w in private},
                "private_alarm_day_by_window": {str(w): day(f"private_k{w}") for w in private},
                "e_values_along_the_audit": path,
                "private_window_days": K, "public_alarm_day": day("public"), "private_alarm_day": day("private"),
                "rms_dither_bpm": round(float(np.sqrt((shift ** 2).mean())), 3),
                "share_of_days_changed": round(float((shift != 0).mean()), 3),
                "largest_change_bpm": int(np.abs(shift).max())}

    def record(self) -> dict:
        private = self.audit.log_e_private()
        first = self.audit.first_alarms()
        row = lambda values: [float(v) for v in values]
        return {"label": LABEL, "note": RECORD_NOTE, "person": "synthetic",
                "warmup_days": self.A0, "audit_days": self.T, "days": self.n,
                "true_heart_rate": row(self.U[0]), "sent_heart_rate": row(self.Up[0]),
                "nudge": row((self.Up - self.U)[0]), "score": row(self.y),
                "log_e_public": row(self.audit.log_e_public()[0]),
                "log_e_private": {str(K): row(private[K][0]) for K in sorted(private)},
                "first_alarm": {label: (int(days[0]) if np.isfinite(days[0]) else None) for label, days in sorted(first.items())}}

    def run(self) -> dict:
        self.prepare()
        for t in range(self.A0, self.n):
            with self.clock.step("whole day"):
                self.day(t)
        with self.clock.step("5 build the packet"):
            packet = self.packet()
            text = packet.to_json()
        with self.clock.step("5 auditor verifies the packet"):
            verdict = self.auditor.call("packet", {"packet": text})
        own = self.own_audit()
        for name, values in (("2 beacon (live): wait for the round", getattr(self.source, "waited_ms", [])),
                             ("2 beacon (live): relay delay after the round", getattr(self.source, "arrived_after_ms", []))):
            for ms in values[1:]:
                self.clock.add(name, ms)
        return {"packet": packet, "verdict": verdict, "own_audit": own, "record": self.record(),
                "timings": self.clock.summary(), "packet_bytes": len(text.encode("utf-8"))}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="The twin of the prototype: the person's side, as a phone would run it.")
    ap.add_argument("--service", required=True, help="address of the service")
    ap.add_argument("--auditor", required=True, help="address of the auditor")
    ap.add_argument("--out", required=True)
    ap.add_argument("--schedule", required=True, help="FIRST_ROUND,STEP")
    ap.add_argument("--days", type=int, default=60, help="audit days")
    ap.add_argument("--seed", type=int, default=20261115)
    ap.add_argument("--population", default="synthea")
    ap.add_argument("--constants", choices=CONSTANTS, default="short")
    ap.add_argument("--live", action="store_true", help="fetch the rounds from a drand relay as they are published")
    args = ap.parse_args(argv)
    first, step = (int(v) for v in args.schedule.split(","))
    params = prototype_params(args.days, args.seed, args.population, args.constants)
    d, key = simulated_person(params)
    twin = Twin(d, key, params, Schedule(first, step), HttpTransport(args.service), HttpTransport(args.auditor),
                LiveSource() if args.live else CacheSource())
    res = twin.run()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    res["packet"].write(out / "packet.json")
    (out / RECORD_FILE).write_text(json.dumps(res["record"], allow_nan=False, indent=1) + "\n", encoding="utf-8")
    (out / "twin.json").write_text(json.dumps(
        {"label": LABEL, "verdict": res["verdict"], "own_audit": res["own_audit"], "timings": res["timings"],
         "packet_bytes": res["packet_bytes"], "rounds_from": twin.source.name}, indent=1) + "\n", encoding="utf-8")
    print(f"twin: {args.days} audit days done; packet written to {out / 'packet.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
