from __future__ import annotations

import hmac
from typing import Sequence

import numpy as np
from scipy.special import ndtri

LABEL_WHITE = b"white"
LABEL_MATCHED = b"matched"

MAPPINGS = ("u52", "ref56")
DEFAULT_MAPPING = "u52"


def uniform_from_digest(dg: bytes, mapping: str = DEFAULT_MAPPING) -> float:
    k = int.from_bytes(dg[:7], "big")
    if mapping == "u52":
        return ((k >> 4) + 0.5) / 2.0 ** 52
    if mapping == "ref56":
        return (k + 0.5) / 2.0 ** 56
    raise ValueError(f"unknown mapping {mapping!r}; expected one of {MAPPINGS}")


def prf_uniforms(keys: Sequence[bytes], beacons: Sequence[bytes], label: bytes,
                 mapping: str = DEFAULT_MAPPING) -> np.ndarray:
    if mapping not in MAPPINGS:
        raise ValueError(f"unknown mapping {mapping!r}; expected one of {MAPPINGS}")
    u = np.empty((len(keys), len(beacons)))
    if mapping == "u52":
        for i, k in enumerate(keys):
            row = u[i]
            for t, b in enumerate(beacons):
                dg = hmac.digest(k, b + label, "sha256")
                row[t] = ((int.from_bytes(dg[:7], "big") >> 4) + 0.5) / 2.0 ** 52
    else:
        for i, k in enumerate(keys):
            row = u[i]
            for t, b in enumerate(beacons):
                dg = hmac.digest(k, b + label, "sha256")
                row[t] = (int.from_bytes(dg[:7], "big") + 0.5) / 2.0 ** 56
    return u


def prf_normals(keys: Sequence[bytes], beacons: Sequence[bytes], label: bytes,
                mapping: str = DEFAULT_MAPPING) -> np.ndarray:
    return ndtri(prf_uniforms(keys, beacons, label, mapping))


def prf_normals_for_labels(keys: Sequence[bytes], beacon: bytes, labels: Sequence[bytes],
                           mapping: str = DEFAULT_MAPPING) -> np.ndarray:
    if mapping not in MAPPINGS:
        raise ValueError(f"unknown mapping {mapping!r}; expected one of {MAPPINGS}")
    u = np.empty((len(keys), len(labels)))
    for i, k in enumerate(keys):
        row = u[i]
        for j, lab in enumerate(labels):
            row[j] = uniform_from_digest(hmac.digest(k, beacon + lab, "sha256"), mapping)
    return ndtri(u)
