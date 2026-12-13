from __future__ import annotations

import hashlib
import struct
from dataclasses import dataclass

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

RECEIPT_DOMAIN = b"healthtwin/receipt/v1"
CUTOFF_DOMAIN = b"healthtwin/cutoff/v1"
RECEIPT_DOMAIN_V2 = b"healthtwin/receipt/v2"
CUTOFF_DOMAIN_V2 = b"healthtwin/cutoff/v2"
REGISTRATION_DOMAIN = b"healthtwin/registration/v1"


def declared_digest(day: int, steps: float, sleep: float) -> bytes:
    return hashlib.sha256(b"healthtwin/declared/v1" + struct.pack(">Idd", day, float(steps), float(sleep))).digest()


def receipt_message(day: int, digest: bytes) -> bytes:
    return RECEIPT_DOMAIN + struct.pack(">I", day) + digest


def cutoff_message(day: int, beacon_round: int, y: float, shared_received: bool) -> bytes:
    return CUTOFF_DOMAIN + struct.pack(">IId?", day, beacon_round, float(y), bool(shared_received))


def receipt_message_v2(day: int, round_number: int, digest: bytes) -> bytes:
    return RECEIPT_DOMAIN_V2 + struct.pack(">IQ", day, round_number) + digest


def cutoff_message_v2(day: int, round_number: int, y: float, shared_received: bool) -> bytes:
    return CUTOFF_DOMAIN_V2 + struct.pack(">IQd?", day, round_number, float(y), bool(shared_received))


def registration_message(commitment: bytes, before_round: int) -> bytes:
    return REGISTRATION_DOMAIN + struct.pack(">Q", before_round) + commitment


@dataclass(frozen=True)
class ServiceKey:
    private: Ed25519PrivateKey

    @classmethod
    def from_seed(cls, seed: bytes) -> "ServiceKey":
        return cls(Ed25519PrivateKey.from_private_bytes(hashlib.sha256(b"healthtwin/service-key/" + seed).digest()))

    @property
    def public_bytes(self) -> bytes:
        return self.private.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)

    def sign(self, message: bytes) -> bytes:
        return self.private.sign(message)


def verify_signature(public_bytes: bytes, message: bytes, signature: bytes) -> bool:
    try:
        Ed25519PublicKey.from_public_bytes(public_bytes).verify(signature, message)
        return True
    except (InvalidSignature, ValueError):
        return False
