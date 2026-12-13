from __future__ import annotations

import hashlib
from functools import lru_cache

PROTOTYPE_NOTICE = "Prototype. The cryptography here has not been independently audited."

SUITE = b"\x03"
SECRET_KEY_BYTES = 32
PUBLIC_KEY_BYTES = 32
PROOF_BYTES = 80
OUTPUT_BYTES = 64
CHALLENGE_BYTES = 16
COFACTOR = 8

P = 2 ** 255 - 19
Q = 2 ** 252 + 27742317777372353535851937790883648493
D = -121665 * pow(121666, -1, P) % P
SQRT_M1 = pow(2, (P - 1) // 4, P)

Point = tuple[int, int, int, int]
IDENTITY: Point = (0, 1, 1, 0)


def _sha512(*parts: bytes) -> bytes:
    return hashlib.sha512(b"".join(parts)).digest()


def _add(a: Point, b: Point) -> Point:
    A = (a[1] - a[0]) * (b[1] - b[0]) % P
    B = (a[1] + a[0]) * (b[1] + b[0]) % P
    C = 2 * a[3] * b[3] * D % P
    DD = 2 * a[2] * b[2] % P
    E, F, G, H = B - A, DD - C, DD + C, B + A
    return (E * F % P, G * H % P, F * G % P, E * H % P)


def _double(a: Point) -> Point:
    A = a[0] * a[0] % P
    B = a[1] * a[1] % P
    C = 2 * a[2] * a[2] % P
    H = A + B
    E = H - (a[0] + a[1]) ** 2 % P
    G = A - B
    F = C + G
    return (E * F % P, G * H % P, F * G % P, E * H % P)


def _neg(a: Point) -> Point:
    return (-a[0] % P, a[1], a[2], -a[3] % P)


def _window(a: Point) -> list[Point]:
    table = [IDENTITY, a]
    for _ in range(14):
        table.append(_add(table[-1], a))
    return table


def _mul(k: int, a: Point | list[Point]) -> Point:
    table = a if isinstance(a, list) else _window(a)
    out = IDENTITY
    for shift in range(((max(k.bit_length(), 1) + 3) // 4 - 1) * 4, -1, -4):
        out = _double(_double(_double(_double(out))))
        nibble = (k >> shift) & 15
        if nibble:
            out = _add(out, table[nibble])
    return out


def _is_identity(a: Point) -> bool:
    return a[0] % P == 0 and (a[1] - a[2]) % P == 0


def _encode(a: Point) -> bytes:
    zinv = pow(a[2], -1, P)
    x, y = a[0] * zinv % P, a[1] * zinv % P
    return (y | ((x & 1) << 255)).to_bytes(32, "little")


def _decode(s: bytes) -> Point | None:
    if len(s) != 32:
        return None
    y = int.from_bytes(s, "little")
    sign = y >> 255
    y &= (1 << 255) - 1
    if y >= P:
        return None
    y2 = y * y % P
    x2 = (y2 - 1) * pow(D * y2 + 1, -1, P) % P
    if x2 == 0:
        return None if sign else (0, y, 1, 0)
    x = pow(x2, (P + 3) // 8, P)
    if (x * x - x2) % P != 0:
        x = x * SQRT_M1 % P
    if (x * x - x2) % P != 0:
        return None
    if (x & 1) != sign:
        x = P - x
    return (x, y, 1, x * y % P)


BASE: Point = _decode((4 * pow(5, -1, P) % P).to_bytes(32, "little"))


@lru_cache(maxsize=1)
def _base_table() -> list[list[Point]]:
    table, power = [], BASE
    for _ in range(64):
        row = [IDENTITY, power]
        for _ in range(14):
            row.append(_add(row[-1], power))
        table.append(row)
        power = _add(row[-1], power)
    return table


def _mul_base(k: int) -> Point:
    table, out = _base_table(), IDENTITY
    k %= Q
    for i in range(64):
        nibble = (k >> (4 * i)) & 15
        if nibble:
            out = _add(out, table[i][nibble])
    return out


@lru_cache(maxsize=4096)
def _expand(secret_key: bytes) -> tuple[int, bytes, bytes]:
    if len(secret_key) != SECRET_KEY_BYTES:
        raise ValueError(f"a VRF secret key has {SECRET_KEY_BYTES} bytes")
    h = _sha512(secret_key)
    a = bytearray(h[:32])
    a[0] &= 248
    a[31] &= 127
    a[31] |= 64
    x = int.from_bytes(a, "little")
    return x, _encode(_mul_base(x)), h[32:]


def public_key(secret_key: bytes) -> bytes:
    return _expand(bytes(secret_key))[1]


def validate_key(public_key_string: bytes) -> bool:
    Y = _decode(bytes(public_key_string))
    return Y is not None and not _is_identity(_mul(COFACTOR, Y))


def _encode_to_curve(salt: bytes, alpha: bytes) -> Point:
    for ctr in range(256):
        candidate = _decode(_sha512(SUITE, b"\x01", salt, alpha, bytes([ctr]), b"\x00")[:32])
        if candidate is not None:
            H = _mul(COFACTOR, candidate)
            if not _is_identity(H):
                return H
    raise RuntimeError("no point found in 256 attempts")


def _challenge(*point_strings: bytes) -> int:
    return int.from_bytes(_sha512(SUITE, b"\x02", *point_strings, b"\x00")[:CHALLENGE_BYTES], "little")


def _output(gamma_times_cofactor: bytes) -> bytes:
    return _sha512(SUITE, b"\x03", gamma_times_cofactor, b"\x00")


def evaluate(secret_key: bytes, alpha: bytes) -> tuple[bytes, bytes]:
    x, pk, prefix = _expand(bytes(secret_key))
    H = _encode_to_curve(pk, bytes(alpha))
    h_string, h_window = _encode(H), _window(H)
    gamma = _mul(x, h_window)
    gamma_string = _encode(gamma)
    k = int.from_bytes(_sha512(prefix, h_string), "little") % Q
    c = _challenge(pk, h_string, gamma_string, _encode(_mul_base(k)), _encode(_mul(k, h_window)))
    s = (k + c * x) % Q
    pi = gamma_string + c.to_bytes(CHALLENGE_BYTES, "little") + s.to_bytes(32, "little")
    return _output(_encode(_mul(COFACTOR, gamma))), pi


def prove(secret_key: bytes, alpha: bytes) -> bytes:
    return evaluate(secret_key, alpha)[1]


def _decode_proof(pi: bytes) -> tuple[Point, int, int] | None:
    if len(pi) != PROOF_BYTES:
        return None
    gamma = _decode(pi[:32])
    s = int.from_bytes(pi[48:], "little")
    if gamma is None or s >= Q:
        return None
    return gamma, int.from_bytes(pi[32:48], "little"), s


def proof_to_hash(pi: bytes) -> bytes:
    decoded = _decode_proof(bytes(pi))
    if decoded is None:
        raise ValueError("not a well-formed proof")
    return _output(_encode(_mul(COFACTOR, decoded[0])))


def _verify(public_key_string: bytes, alpha: bytes, pi: bytes, validate_key: bool) -> bytes | None:
    pk, pi = bytes(public_key_string), bytes(pi)
    Y = _decode(pk)
    if Y is None or (validate_key and _is_identity(_mul(COFACTOR, Y))):
        return None
    decoded = _decode_proof(pi)
    if decoded is None:
        return None
    gamma, c, s = decoded
    H = _encode_to_curve(pk, bytes(alpha))
    U = _add(_mul_base(s), _neg(_mul(c, Y)))
    V = _add(_mul(s, H), _neg(_mul(c, gamma)))
    if _challenge(pk, _encode(H), pi[:32], _encode(U), _encode(V)) != c:
        return None
    return _output(_encode(_mul(COFACTOR, gamma)))


def verify(public_key_string: bytes, alpha: bytes, pi: bytes) -> bytes | None:
    return _verify(public_key_string, alpha, pi, validate_key=True)
