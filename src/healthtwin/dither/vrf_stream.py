from __future__ import annotations

import hashlib
import os
import struct
from concurrent.futures import ProcessPoolExecutor
from typing import Sequence

import numpy as np
from scipy.special import ndtri

from healthtwin.dither import vrf
from healthtwin.dither.prf import DEFAULT_MAPPING, uniform_from_digest

PROTOTYPE_NOTICE = "Prototype. The cryptography here has not been independently audited."

DAY_DOMAIN = b"healthtwin/vrf/v1/day"
INIT_DOMAIN = b"healthtwin/vrf/v1/matched-init"
EXPAND_DOMAIN = b"healthtwin/vrf/v1/matched-init/expand"
WHITE_BYTES = slice(0, 7)
MATCHED_BYTES = slice(7, 14)
PARALLEL_FROM = 4000


def _field(data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + data


def day_alpha(beacon: bytes, context: bytes = b"") -> bytes:
    return _field(DAY_DOMAIN) + _field(context) + _field(beacon)


def init_alpha(beacon: bytes, context: bytes = b"") -> bytes:
    return _field(INIT_DOMAIN) + _field(context) + _field(beacon)


def drand_context(chain_hash: str, round_number: int) -> bytes:
    return bytes.fromhex(chain_hash) + int(round_number).to_bytes(8, "big")


def uniforms_from_output(beta: bytes, mapping: str = DEFAULT_MAPPING) -> tuple[float, float]:
    if len(beta) != vrf.OUTPUT_BYTES:
        raise ValueError(f"a VRF output has {vrf.OUTPUT_BYTES} bytes")
    return uniform_from_digest(beta[WHITE_BYTES], mapping), uniform_from_digest(beta[MATCHED_BYTES], mapping)


def burn_in_from_output(beta: bytes, count: int, mapping: str = DEFAULT_MAPPING) -> np.ndarray:
    if len(beta) != vrf.OUTPUT_BYTES:
        raise ValueError(f"a VRF output has {vrf.OUTPUT_BYTES} bytes")
    stream = hashlib.shake_256(EXPAND_DOMAIN + beta).digest(7 * count)
    return ndtri(np.array([uniform_from_digest(stream[7 * j:7 * j + 7], mapping) for j in range(count)]))


def _evaluate_row(job: tuple[bytes, list[bytes]]) -> tuple[list[bytes], list[bytes]]:
    key, alphas = job
    out = [vrf.evaluate(key, alpha) for alpha in alphas]
    return [beta for beta, _ in out], [pi for _, pi in out]


def evaluate_many(keys: Sequence[bytes], alphas: Sequence[bytes],
                  workers: int | None = None) -> tuple[list[list[bytes]], list[list[bytes]]]:
    jobs = [(bytes(k), list(alphas)) for k in keys]
    if workers is None:
        workers = min(len(jobs), os.cpu_count() or 1) if len(jobs) * len(alphas) >= PARALLEL_FROM else 1
    if workers <= 1:
        rows = [_evaluate_row(job) for job in jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(_evaluate_row, jobs, chunksize=max(1, len(jobs) // (4 * workers))))
    return [r[0] for r in rows], [r[1] for r in rows]


def innovations(keys: Sequence[bytes], beacons: Sequence[bytes], contexts: Sequence[bytes] | None = None,
                mapping: str = DEFAULT_MAPPING, workers: int | None = None
                ) -> tuple[np.ndarray, np.ndarray, list[list[bytes]]]:
    contexts = [b""] * len(beacons) if contexts is None else list(contexts)
    if len(contexts) != len(beacons):
        raise ValueError("one context per beacon round is needed")
    betas, proofs = evaluate_many(keys, [day_alpha(b, c) for b, c in zip(beacons, contexts)], workers)
    u = np.array([[uniforms_from_output(beta, mapping) for beta in row] for row in betas]).reshape(len(keys), len(beacons), 2)
    eta = ndtri(u)
    return eta[:, :, 0], eta[:, :, 1], proofs


def burn_in(keys: Sequence[bytes], beacon: bytes, count: int, context: bytes = b"",
            mapping: str = DEFAULT_MAPPING) -> tuple[np.ndarray, list[bytes]]:
    out = [vrf.evaluate(bytes(k), init_alpha(beacon, context)) for k in keys]
    return np.stack([burn_in_from_output(beta, count, mapping) for beta, _ in out]), [pi for _, pi in out]


def innovations_from_proofs(public_key: bytes, beacons: Sequence[bytes], proofs: Sequence[bytes],
                            contexts: Sequence[bytes] | None = None,
                            mapping: str = DEFAULT_MAPPING) -> tuple[np.ndarray, np.ndarray] | None:
    contexts = [b""] * len(beacons) if contexts is None else list(contexts)
    if not (len(proofs) == len(beacons) == len(contexts)) or not vrf.validate_key(public_key):
        return None
    u = np.empty((len(beacons), 2))
    for t, (beacon, context, pi) in enumerate(zip(beacons, contexts, proofs)):
        beta = vrf.verify(public_key, day_alpha(beacon, context), pi)
        if beta is None:
            return None
        u[t] = uniforms_from_output(beta, mapping)
    eta = ndtri(u)
    return eta[:, 0], eta[:, 1]


def burn_in_from_proof(public_key: bytes, beacon: bytes, proof: bytes, count: int, context: bytes = b"",
                       mapping: str = DEFAULT_MAPPING) -> np.ndarray | None:
    beta = vrf.verify(public_key, init_alpha(beacon, context), proof)
    return None if beta is None else burn_in_from_output(beta, count, mapping)
