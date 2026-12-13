from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Sequence

PROTOTYPE_NOTICE = "Prototype. The cryptography here has not been independently audited."

SIGNATURE_BYTES = 48
PUBLIC_KEY_BYTES = 96
RANDOMNESS_BYTES = 32
G1_DOMAIN = b"BLS_SIG_BLS12381G1_XMD:SHA-256_SSWU_RO_NUL_"

DEFAULT_CACHE = Path(__file__).resolve().parents[3] / "data" / "drand" / "quicknet.json"


@dataclass(frozen=True)
class Chain:
    name: str
    chain_hash: str
    public_key: str
    genesis_time: int
    period: int
    scheme: str

    def time_of(self, round_number: int) -> int:
        if round_number < 1:
            raise ValueError("rounds are numbered from 1")
        return self.genesis_time + (round_number - 1) * self.period

    def round_at(self, unix_time: float) -> int:
        return max(0, math.floor((unix_time - self.genesis_time) / self.period) + 1)

    def first_round_from(self, unix_time: float) -> int:
        return max(1, math.ceil((unix_time - self.genesis_time) / self.period) + 1)


QUICKNET = Chain(
    name="quicknet",
    chain_hash="52db9ba70e0cc0f6eaf7803dd07447a1f5477735fd3f661792ba94600c84e971",
    public_key=("83cf0f2896adee7eb8b5f01fcad3912212c437e0073e911fb90022d3e760183c"
                "8c4b450b6a0a6c3ac6a5776a2d1064510d1fec758c921cc22b0e17e63aaf4bcb"
                "5ed66304de9cf809bd274ca73bab4af5a6e9c76a4bc09e76eae8991ef5ece45a"),
    genesis_time=1692803367,
    period=3,
    scheme="bls-unchained-g1-rfc9380",
)


def round_message(round_number: int) -> bytes:
    return hashlib.sha256(int(round_number).to_bytes(8, "big")).digest()


def randomness(signature: bytes) -> bytes:
    return hashlib.sha256(signature).digest()


def _pairing_library():
    try:
        from py_ecc.bls.g2_primitives import pubkey_to_G1, signature_to_G2, subgroup_check
        from py_ecc.bls.hash_to_curve import hash_to_G1
        from py_ecc.optimized_bls12_381 import FQ12, G2, final_exponentiate, is_inf, neg, pairing
    except ImportError as err:
        raise ImportError("verifying drand rounds needs py_ecc; install the 'proto' extra "
                          "(pip install -e '.[proto]')") from err
    return dict(decode_g1=pubkey_to_G1, decode_g2=signature_to_G2, in_subgroup=subgroup_check,
                hash_to_g1=hash_to_G1, one=FQ12.one(), g2=G2, final_exponentiate=final_exponentiate,
                is_inf=is_inf, neg=neg, pairing=pairing)


@lru_cache(maxsize=8)
def _public_key_point(public_key_hex: str):
    lib = _pairing_library()
    raw = bytes.fromhex(public_key_hex)
    if len(raw) != PUBLIC_KEY_BYTES:
        raise ValueError(f"a quicknet public key has {PUBLIC_KEY_BYTES} bytes")
    point = lib["decode_g2"](raw)
    if lib["is_inf"](point) or not lib["in_subgroup"](point):
        raise ValueError("the public key is not a valid point of G2")
    return point


def verify_round(round_number: int, signature: bytes, chain: Chain = QUICKNET) -> bool:
    if chain.scheme != "bls-unchained-g1-rfc9380":
        raise ValueError(f"unsupported scheme {chain.scheme!r}")
    if not isinstance(round_number, int) or isinstance(round_number, bool) or not 1 <= round_number < 2 ** 64:
        return False
    if len(signature) != SIGNATURE_BYTES:
        return False
    return _verify(round_number, bytes(signature), chain.public_key)


@lru_cache(maxsize=8192)
def _verify(round_number: int, signature: bytes, public_key_hex: str) -> bool:
    lib = _pairing_library()
    public_key = _public_key_point(public_key_hex)
    try:
        sig = lib["decode_g1"](signature)
    except ValueError:
        return False
    if lib["is_inf"](sig) or not lib["in_subgroup"](sig):
        return False
    h = lib["hash_to_g1"](round_message(round_number), G1_DOMAIN, hashlib.sha256)
    product = (lib["pairing"](lib["neg"](lib["g2"]), sig, final_exponentiate=False)
               * lib["pairing"](public_key, h, final_exponentiate=False))
    return lib["final_exponentiate"](product) == lib["one"]


@dataclass(frozen=True)
class DrandCache:
    chain: Chain
    signatures: dict[int, bytes]
    selection: dict

    @classmethod
    def load(cls, path: str | Path = DEFAULT_CACHE, chain: Chain = QUICKNET) -> "DrandCache":
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
        c = doc["chain"]
        named = Chain(name=c["name"], chain_hash=c["chain_hash"], public_key=c["public_key"],
                      genesis_time=c["genesis_time"], period=c["period"], scheme=c["scheme"])
        if named != chain:
            raise ValueError("the rounds file names another chain than the pinned one")
        signatures = {}
        for number, sig_hex in doc["rounds"]:
            sig = bytes.fromhex(sig_hex)
            if len(sig) != SIGNATURE_BYTES or not isinstance(number, int) or number in signatures:
                raise ValueError(f"bad entry for round {number} in the rounds file")
            signatures[number] = sig
        return cls(chain=chain, signatures=signatures, selection=dict(doc.get("selection", {})))

    @property
    def round_numbers(self) -> list[int]:
        return sorted(self.signatures)

    def signature(self, round_number: int) -> bytes:
        try:
            return self.signatures[round_number]
        except KeyError:
            raise KeyError(f"round {round_number} is not in the rounds file") from None

    def beacon(self, round_numbers: Sequence[int] | None = None) -> "DrandBeacon":
        numbers = self.round_numbers if round_numbers is None else [int(r) for r in round_numbers]
        return DrandBeacon(chain=self.chain, round_numbers=tuple(numbers),
                           signatures=tuple(self.signature(r) for r in numbers))


@dataclass(frozen=True)
class DrandBeacon:
    chain: Chain
    round_numbers: tuple[int, ...]
    signatures: tuple[bytes, ...]

    def value(self, day: int) -> bytes:
        return randomness(self.signatures[day])

    def values(self) -> list[bytes]:
        return [randomness(s) for s in self.signatures]

    def round_number(self, day: int) -> int:
        return self.round_numbers[day]

    def signature(self, day: int) -> bytes:
        return self.signatures[day]

    def __len__(self) -> int:
        return len(self.round_numbers)
