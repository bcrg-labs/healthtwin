import datetime as dt
import hashlib
import json
import socket
import subprocess
import sys

import pytest

from healthtwin.protocol import drand
from healthtwin.protocol.beacon import ROUND_BYTES

PROTOTYPE_NOTICE = "Prototype. The cryptography here has not been independently audited."

ROUND = 1000
SIGNATURE = bytes.fromhex("b44679b9a59af2ec876b1a6b1ad52ea9b1615fc3982b19576350f93447cb1125"
                          "e342b73a8dd2bacbe47e4b6b63ed5e39")
RANDOMNESS = "fe290beca10872ef2fb164d2aa4442de4566183ec51c56ff3cd603d930e54fdd"


@pytest.fixture(scope="module")
def cache():
    return drand.DrandCache.load()


def test_the_pinned_chain_is_quicknet():
    c = drand.QUICKNET
    assert c.chain_hash == "52db9ba70e0cc0f6eaf7803dd07447a1f5477735fd3f661792ba94600c84e971"
    assert c.public_key.startswith("83cf0f2896adee7e") and c.public_key.endswith("eae8991ef5ece45a")
    assert len(bytes.fromhex(c.public_key)) == drand.PUBLIC_KEY_BYTES == 96
    assert (c.genesis_time, c.period, c.scheme) == (1692803367, 3, "bls-unchained-g1-rfc9380")
    assert dt.datetime.fromtimestamp(c.genesis_time, dt.timezone.utc).date() == dt.date(2023, 8, 23)


def test_a_known_round_verifies_and_gives_its_randomness():
    assert drand.verify_round(ROUND, SIGNATURE) is True
    assert drand.randomness(SIGNATURE).hex() == RANDOMNESS
    assert drand.round_message(ROUND) == hashlib.sha256((1000).to_bytes(8, "big")).digest()


@pytest.mark.parametrize("byte,bit", [(0, 0), (0, 5), (1, 0), (17, 3), (31, 7), (47, 0)])
def test_a_signature_with_one_changed_bit_is_rejected(byte, bit):
    damaged = bytearray(SIGNATURE)
    damaged[byte] ^= 1 << bit
    assert drand.verify_round(ROUND, bytes(damaged)) is False


def test_a_signature_is_rejected_for_any_other_round(cache):
    assert drand.verify_round(ROUND + 1, SIGNATURE) is False
    assert drand.verify_round(ROUND - 1, SIGNATURE) is False
    first, second = cache.round_numbers[:2]
    assert drand.verify_round(first, cache.signature(second)) is False
    assert drand.verify_round(first, cache.signature(first)) is True


def test_malformed_signatures_and_round_numbers_are_rejected_not_raised():
    for bad in (b"", SIGNATURE[:-1], SIGNATURE + b"\x00", bytes(48), b"\xff" * 48,
                b"\xc0" + bytes(47)):
        assert drand.verify_round(ROUND, bad) is False
    for bad_round in (0, -1, 2 ** 64, True, 1000.0, "1000"):
        assert drand.verify_round(bad_round, SIGNATURE) is False
    other = drand.Chain("x", "00", drand.QUICKNET.public_key, 0, 3, "pedersen-bls-chained")
    with pytest.raises(ValueError, match="unsupported scheme"):
        drand.verify_round(ROUND, SIGNATURE, other)


def test_a_wrong_public_key_rejects_a_true_round():
    from py_ecc.bls.g2_primitives import G2_to_signature
    from py_ecc.optimized_bls12_381 import G2
    other = drand.Chain("other", "00", bytes(G2_to_signature(G2)).hex(), 0, 3, drand.QUICKNET.scheme)
    assert drand.verify_round(ROUND, SIGNATURE, other) is False
    broken = drand.Chain("broken", "00", "ff" * 96, 0, 3, drand.QUICKNET.scheme)
    with pytest.raises(ValueError):
        drand.verify_round(ROUND, SIGNATURE, broken)


def test_round_numbers_and_times():
    c = drand.QUICKNET
    g = c.genesis_time
    assert c.time_of(1) == g and c.time_of(2) == g + 3
    assert (c.round_at(g - 1), c.round_at(g), c.round_at(g + 2.9), c.round_at(g + 3)) == (0, 1, 1, 2)
    for r in (1, 2, 1000, 34_000_000):
        t = c.time_of(r)
        assert c.round_at(t) == r and c.first_round_from(t) == r and c.first_round_from(t + 0.1) == r + 1
    with pytest.raises(ValueError):
        c.time_of(0)


def test_the_rounds_file_names_the_pinned_chain_and_follows_its_selection_rule(cache):
    assert cache.chain == drand.QUICKNET
    numbers, sel = cache.round_numbers, cache.selection
    assert len(numbers) == sel["days"] >= 739
    first_day = dt.date.fromisoformat(sel["first_day"])
    assert dt.date.fromisoformat(sel["last_day"]) == first_day + dt.timedelta(days=len(numbers) - 1)
    for k in (0, 1, len(numbers) // 2, len(numbers) - 1):
        day = first_day + dt.timedelta(days=k)
        midnight = dt.datetime(day.year, day.month, day.day, tzinfo=dt.timezone.utc).timestamp()
        assert numbers[k] == cache.chain.first_round_from(midnight)
        assert midnight <= cache.chain.time_of(numbers[k]) < midnight + cache.chain.period
    assert {b - a for a, b in zip(numbers, numbers[1:])} == {86400 // cache.chain.period}
    assert cache.chain.time_of(numbers[0]) > dt.datetime(2025, 12, 31, tzinfo=dt.timezone.utc).timestamp() - 2 * 366 * 86400


def test_rounds_of_the_file_verify(cache):
    numbers = cache.round_numbers
    for number in (numbers[0], numbers[len(numbers) // 2], numbers[-1]):
        assert drand.verify_round(number, cache.signature(number)) is True
    with pytest.raises(KeyError, match="not in the rounds file"):
        cache.signature(numbers[-1] + 1)


@pytest.mark.slow
def test_every_round_of_the_file_verifies(cache):
    bad = [n for n in cache.round_numbers if not drand.verify_round(n, cache.signature(n))]
    assert bad == []


def test_a_file_that_names_another_chain_or_holds_a_bad_entry_is_refused(tmp_path):
    doc = json.loads(drand.DEFAULT_CACHE.read_text())
    doc["rounds"] = doc["rounds"][:3]
    changed = json.loads(json.dumps(doc)); changed["chain"]["public_key"] = "00" + changed["chain"]["public_key"][2:]
    (tmp_path / "other.json").write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="another chain"):
        drand.DrandCache.load(tmp_path / "other.json")
    short = json.loads(json.dumps(doc)); short["rounds"][1][1] = short["rounds"][1][1][:-2]
    (tmp_path / "short.json").write_text(json.dumps(short))
    with pytest.raises(ValueError, match="bad entry"):
        drand.DrandCache.load(tmp_path / "short.json")
    twice = json.loads(json.dumps(doc)); twice["rounds"][2][0] = twice["rounds"][1][0]
    (tmp_path / "twice.json").write_text(json.dumps(twice))
    with pytest.raises(ValueError, match="bad entry"):
        drand.DrandCache.load(tmp_path / "twice.json")
    (tmp_path / "ok.json").write_text(json.dumps(doc))
    assert len(drand.DrandCache.load(tmp_path / "ok.json").round_numbers) == 3


def test_the_beacon_gives_one_round_of_32_bytes_per_day(cache):
    numbers = cache.round_numbers[:5]
    beacon = cache.beacon(numbers)
    assert len(beacon) == 5 and beacon.round_number(3) == numbers[3]
    assert all(len(beacon.value(day)) == ROUND_BYTES == drand.RANDOMNESS_BYTES for day in range(5))
    assert beacon.value(2) == hashlib.sha256(cache.signature(numbers[2])).digest()
    assert beacon.values() == [beacon.value(day) for day in range(5)]
    assert len(set(beacon.values())) == 5
    assert len(cache.beacon()) == len(cache.round_numbers)


def test_no_test_can_reach_another_machine():
    with pytest.raises(AssertionError, match="tried to open a connection to 192.0.2.1"):
        socket.create_connection(("192.0.2.1", 443), timeout=1)
    with pytest.raises(AssertionError, match="tried to open a connection"):
        socket.socket(socket.AF_INET, socket.SOCK_STREAM).connect_ex(("192.0.2.1", 443))
    server = socket.create_server(("127.0.0.1", 0))
    try:
        socket.create_connection(server.getsockname(), timeout=2).close()
    finally:
        server.close()


def test_the_package_does_not_load_the_pairing_library_until_a_round_is_verified():
    code = ("import sys; import healthtwin.cli, healthtwin.protocol.drand as d; d.DrandCache.load(); "
            "print(any(m == 'py_ecc' or m.startswith('py_ecc.') for m in sys.modules))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert out.strip() == "False"
