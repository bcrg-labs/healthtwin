from __future__ import annotations

import json
import statistics
import threading
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from healthtwin.protocol import drand

HOST = "127.0.0.1"
LABEL = "Prototype. The cryptography here has not been independently audited."
CLOCKS = ("logical", "wall")


class ProtocolError(Exception):
    pass


@dataclass(frozen=True)
class Schedule:
    first_round: int
    step: int

    def round_of(self, index: int) -> int:
        if index < 0:
            raise ValueError("no round before the last warm-up day")
        return self.first_round + index * self.step

    def to_json(self) -> dict:
        return {"first_round": self.first_round, "step": self.step}

    @classmethod
    def from_json(cls, doc: dict) -> "Schedule":
        return cls(int(doc["first_round"]), int(doc["step"]))


class Clock:
    def __init__(self, mode: str, chain: drand.Chain = drand.QUICKNET, margin_seconds: float = 0.5):
        if mode not in CLOCKS:
            raise ValueError(f"unknown clock {mode!r}; expected one of {CLOCKS}")
        self.mode, self.chain, self.margin = mode, chain, margin_seconds
        self.latest_seen = 0

    def saw(self, round_number: int) -> None:
        self.latest_seen = max(self.latest_seen, int(round_number))

    def is_future(self, round_number: int) -> bool:
        if self.mode == "wall":
            return time.time() + self.margin < self.chain.time_of(round_number)
        return round_number > self.latest_seen

    def next_unpublished(self) -> int:
        if self.mode == "wall":
            return self.chain.round_at(time.time() + self.margin) + 1
        return self.latest_seen + 1


def _dumps(obj) -> bytes:
    return json.dumps(obj, allow_nan=False).encode("utf-8")


class DirectTransport:
    def __init__(self, core):
        self.core = core

    def call(self, name: str, payload: dict | None = None) -> dict:
        return json.loads(_dumps(self.core.handle(name, json.loads(_dumps(payload or {})))))


class HttpTransport:
    def __init__(self, base_url: str, timeout: float = 600.0):
        self.base_url, self.timeout = base_url.rstrip("/"), timeout

    def call(self, name: str, payload: dict | None = None) -> dict:
        request = urllib.request.Request(f"{self.base_url}/{name}", data=_dumps(payload or {}),
                                         headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as reply:
                return json.loads(reply.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            detail = err.read().decode("utf-8", "replace")
            try:
                detail = json.loads(detail).get("error", detail)
            except ValueError:
                pass
            raise ProtocolError(detail) from None


def serve(core, port: int = 0) -> ThreadingHTTPServer:
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            try:
                payload = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))) or b"{}")
                with lock:
                    body, status = core.handle(self.path.strip("/"), payload), 200
            except ProtocolError as err:
                body, status = {"error": str(err)}, 409
            except (KeyError, TypeError, ValueError) as err:
                body, status = {"error": f"bad request: {type(err).__name__}: {err}"}, 400
            raw = _dumps(body)
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, *args):
            pass

    return ThreadingHTTPServer((HOST, port), Handler)


def serve_forever(core, port: int, name: str) -> None:
    server = serve(core, port)
    print(f"READY {name} http://{HOST}:{server.server_address[1]}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


class Stopwatch:
    def __init__(self):
        self.samples: dict[str, list[float]] = {}

    @contextmanager
    def step(self, name: str):
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self.samples.setdefault(name, []).append(1000 * (time.perf_counter() - t0))

    def add(self, name: str, milliseconds: float) -> None:
        self.samples.setdefault(name, []).append(float(milliseconds))

    def summary(self) -> dict[str, dict[str, float]]:
        out = {}
        for name, values in self.samples.items():
            ordered = sorted(values)
            out[name] = {"n": len(values), "median_ms": round(statistics.median(ordered), 3),
                         "p95_ms": round(ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))], 3),
                         "total_ms": round(sum(ordered), 1)}
        return out
