import random
import statistics
from fractions import Fraction

import numpy as np
import pytest
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives import hmac as crypto_hmac
from scipy import stats
from scipy.special import ndtri

from healthtwin.dither.prf import (LABEL_MATCHED, LABEL_WHITE, prf_normals, prf_uniforms,
                                   uniform_from_digest)

KEY = bytes(range(32))
BEACON = bytes(range(32, 64))


def independent_innovation(key: bytes, beacon: bytes, label: bytes) -> float:
    h = crypto_hmac.HMAC(key, hashes.SHA256())
    h.update(beacon + label)
    k = int.from_bytes(h.finalize()[:7], "big") >> 4
    return statistics.NormalDist().inv_cdf(Fraction(2 * k + 1, 2 ** 53))


@pytest.fixture(scope="module")
def sample():
    rng = np.random.default_rng(2026)
    keys = [rng.bytes(32) for _ in range(40)]
    beacons = [rng.bytes(32) for _ in range(500)]
    return keys, beacons


def test_same_key_and_beacon_give_the_same_innovation(sample):
    keys, beacons = sample
    a = prf_normals(keys, beacons, LABEL_WHITE)
    b = prf_normals(list(keys), list(beacons), LABEL_WHITE)
    assert np.array_equal(a, b)
    assert prf_normals([keys[7]], [beacons[123]], LABEL_WHITE)[0, 0] == a[7, 123]


def test_pinned_vector():
    assert prf_uniforms([KEY], [BEACON], LABEL_WHITE)[0, 0] == 0.25035299322552873
    assert prf_normals([KEY], [BEACON], LABEL_WHITE)[0, 0] == pytest.approx(-0.6733793438402028, abs=1e-14)
    assert prf_normals([KEY], [BEACON], LABEL_MATCHED)[0, 0] == pytest.approx(-0.8029490720551405, abs=1e-14)
    assert prf_uniforms([KEY], [BEACON], LABEL_WHITE, "ref56")[0, 0] == 0.2503529932255288


def test_matches_an_independent_hmac_and_inverse_normal(sample):
    keys, beacons = sample
    for label in (LABEL_WHITE, LABEL_MATCHED):
        got = prf_normals(keys[:3], beacons[:20], label)
        want = np.array([[independent_innovation(k, b, label) for b in beacons[:20]] for k in keys[:3]])
        assert np.allclose(got, want, rtol=0, atol=1e-12)


def test_changing_key_beacon_or_label_changes_the_innovation():
    base = prf_normals([KEY], [BEACON], LABEL_WHITE)[0, 0]
    other_key = bytes([KEY[0] ^ 1]) + KEY[1:]
    other_beacon = BEACON[:-1] + bytes([BEACON[-1] ^ 1])
    assert prf_normals([other_key], [BEACON], LABEL_WHITE)[0, 0] != base
    assert prf_normals([KEY], [other_beacon], LABEL_WHITE)[0, 0] != base
    assert prf_normals([KEY], [BEACON], LABEL_MATCHED)[0, 0] != base


def test_uniforms_are_inside_the_unit_interval(sample):
    keys, beacons = sample
    u = prf_uniforms(keys, beacons, LABEL_WHITE)
    assert u.shape == (40, 500)
    assert u.min() > 0.0 and u.max() < 1.0
    assert np.all(np.isfinite(prf_normals(keys, beacons, LABEL_WHITE)))


def test_u52_map_is_exact_open_and_symmetric():
    rnd = random.Random(7)
    ks = [0, 1, 2 ** 51, 2 ** 52 - 2, 2 ** 52 - 1] + [rnd.getrandbits(52) for _ in range(20000)]
    for k in ks:
        dg = (k << 4 | rnd.getrandbits(4)).to_bytes(7, "big")
        u = uniform_from_digest(dg)
        assert Fraction(u) == Fraction(2 * k + 1, 2 ** 53)
        assert 0.0 < u < 1.0
        assert Fraction(1.0 - u) == Fraction(2 * (2 ** 52 - 1 - k) + 1, 2 ** 53)
    lo, hi = uniform_from_digest(bytes(7)), uniform_from_digest(b"\xff" * 7)
    assert lo == 2.0 ** -53 and hi == 1.0 - 2.0 ** -53
    assert ndtri(lo) == -ndtri(hi) and np.isfinite(ndtri(hi)) and 8.2 < ndtri(hi) < 8.3


def test_reference_and_53_bit_maps_are_not_safe():
    assert uniform_from_digest(b"\xff" * 7, "ref56") == 1.0
    assert [uniform_from_digest((2 ** 56 - j).to_bytes(7, "big"), "ref56") == 1.0
            for j in (1, 2, 3, 4, 5)] == [True, True, True, True, False]
    assert uniform_from_digest(bytes(7), "ref56") == 2.0 ** -57
    assert ((2 ** 53 - 1) + 0.5) / 2.0 ** 53 == 1.0
    assert Fraction((2 ** 52 + 1 + 0.5) / 2.0 ** 53) != Fraction(2 * (2 ** 52 + 1) + 1, 2 ** 54)


def test_unknown_mapping_is_rejected():
    with pytest.raises(ValueError):
        prf_uniforms([KEY], [BEACON], LABEL_WHITE, "u53")
    with pytest.raises(ValueError):
        uniform_from_digest(bytes(7), "u53")


def test_mappings_agree_to_double_precision_away_from_the_edge(sample):
    keys, beacons = sample
    a = prf_normals(keys[:5], beacons[:100], LABEL_WHITE, "u52")
    b = prf_normals(keys[:5], beacons[:100], LABEL_WHITE, "ref56")
    assert not np.array_equal(a, b) and np.allclose(a, b, rtol=0, atol=1e-12)


@pytest.mark.parametrize("label", [LABEL_WHITE, LABEL_MATCHED])
def test_innovations_are_standard_normal(sample, label):
    keys, beacons = sample
    eta = prf_normals(keys, beacons, label).ravel()
    assert stats.kstest(eta, "norm").pvalue > 0.01
    se = 1 / np.sqrt(eta.size)
    assert abs(eta.mean()) < 4 * se
    assert abs(eta.var() - 1.0) < 4 * np.sqrt(2) * se
    u = prf_uniforms(keys, beacons, label).ravel()
    assert stats.kstest(u, "uniform").pvalue > 0.01


def test_streams_are_uncorrelated(sample):
    keys, beacons = sample
    w = prf_normals(keys, beacons, LABEL_WHITE)
    m = prf_normals(keys, beacons, LABEL_MATCHED)
    bound = 4 / np.sqrt(w.size)
    assert abs(np.corrcoef(w.ravel(), m.ravel())[0, 1]) < bound
    assert abs(np.corrcoef(w[:, :-1].ravel(), w[:, 1:].ravel())[0, 1]) < bound
    assert abs(np.corrcoef(w[:-1].ravel(), w[1:].ravel())[0, 1]) < bound
