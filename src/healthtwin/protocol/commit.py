from __future__ import annotations

import hashlib
import struct

DOMAIN = b"healthtwin/commit/v1"
DOMAIN_VRF = b"healthtwin/commit-vrf/v1"


def _field(data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + data


def _digest(domain: bytes, key: bytes, design: str, budget: float, matched_unit_var: float | None) -> bytes:
    if len(key) != 32:
        raise ValueError("the key must be 32 bytes")
    unit = b"" if matched_unit_var is None else struct.pack(">d", float(matched_unit_var))
    body = (_field(domain) + _field(key) + _field(design.encode("utf-8"))
            + _field(struct.pack(">d", float(budget))) + _field(unit))
    return hashlib.sha256(body).digest()


def commitment(key: bytes, design: str, budget: float, matched_unit_var: float | None) -> bytes:
    return _digest(DOMAIN, key, design, budget, matched_unit_var)


def commitment_to_public_key(public_key: bytes, design: str, budget: float, matched_unit_var: float | None) -> bytes:
    return _digest(DOMAIN_VRF, public_key, design, budget, matched_unit_var)


def opens(digest: bytes, key: bytes, design: str, budget: float, matched_unit_var: float | None) -> bool:
    try:
        return commitment(key, design, budget, matched_unit_var) == digest
    except ValueError:
        return False
