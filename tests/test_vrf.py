import hashlib

import numpy as np
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from scipy import stats

from healthtwin.config import SimParams
from healthtwin.dither import laws, vrf, vrf_stream
from healthtwin.dither.prf import LABEL_WHITE, prf_normals, uniform_from_digest

PROTOTYPE_NOTICE = "Prototype. The cryptography here has not been independently audited."

RFC_9381_B3 = [
    dict(example=16, ctr=0,
         SK="9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60",
         PK="d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a",
         alpha="",
         x="307c83864f2833cb427a2ef1c00a013cfdff2768d980c0a3a520f006904de94f",
         H="91bbed02a99461df1ad4c6564a5f5d829d0b90cfc7903e7a5797bd658abf3318",
         k="8a49edbd1492a8ee09766befe50a7d563051bf3406cbffc20a88def030730f0f",
         U="aef27c725be964c6a9bf4c45ca8e35df258c1878b838f37d9975523f09034071",
         V="5016572f71466c646c119443455d6cb9b952f07d060ec8286d678615d55f954f",
         pi="8657106690b5526245a92b003bb079ccd1a92130477671f6fc01ad16f26f723f26f8a57ccaed74ee1b190bed1f479d9727d2"
            "d0f9b005a6e456a35d4fb0daab1268a1b0db10836d9826a528ca76567805",
         beta="90cf1df3b703cce59e2a35b925d411164068269d7b2d29f3301c03dd757876ff66b71dda49d2de59d03450451af026798e8"
              "f81cd2e333de5cdf4f3e140fdd8ae"),
    dict(example=17, ctr=1,
         SK="4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb",
         PK="3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c",
         alpha="72",
         x="68bd9ed75882d52815a97585caf4790a7f6c6b3b7f821c5e259a24b02e502e51",
         H="5b659fc3d4e9263fd9a4ed1d022d75eaacc20df5e09f9ea937502396598dc551",
         k="d8c3a66921444cb3427d5d989f9b315aa8ca3375e9ec4d52207711a1fdb44107",
         U="1dcb0a4821a2c48bf53548228b7f170962988f6d12f5439f31987ef41f034ab3",
         V="fd03c0bf498c752161bae4719105a074630a2aa5f200ff7b3995f7bfb1513423",
         pi="f3141cd382dc42909d19ec5110469e4feae18300e94f304590abdced48aed5933bf0864a62558b3ed7f2fea45c92a465301b3"
            "bbf5e3e54ddf2d935be3b67926da3ef39226bbc355bdc9850112c8f4b02",
         beta="eb4440665d3891d668e7e0fcaf587f1b4bd7fbfe99d0eb2211ccec90496310eb5e33821bc613efb94db5e5b54c70a848a0b"
              "ef4553a41befc57663b56373a5031"),
    dict(example=18, ctr=0,
         SK="c5aa8df43f9f837bedb7442f31dcb7b166d38535076f094b85ce3a2e0b4458f7",
         PK="fc51cd8e6218a1a38da47ed00230f0580816ed13ba3303ac5deb911548908025",
         alpha="af82",
         x="909a8b755ed902849023a55b15c23d11ba4d7f4ec5c2f51b1325a181991ea95c",
         H="bf4339376f5542811de615e3313d2b36f6f53c0acfebb482159711201192576a",
         k="5ffdbc72135d936014e8ab708585fda379405542b07e3bd2c0bd48437fbac60a",
         U="2bae73e15a64042fcebf062abe7e432b2eca6744f3e8265bc38e009cd577ecd5",
         V="88cba1cb0d4f9b649d9a86026b69de076724a93a65c349c988954f0961c5d506",
         pi="9bc0f79119cc5604bf02d23b4caede71393cedfbb191434dd016d30177ccbf8096bb474e53895c362d8628ee9f9ea3c0e52c7"
            "a5c691b6c18c9979866568add7a2d41b00b05081ed0f58ee5e31b3a970e",
         beta="645427e5d00c62a23fb703732fa5d892940935942101e456ecca7bb217c61c452118fec1219202a0edcf038bb6373241578"
              "be7217ba85a2687f7a0310b2df19f"),
]
VECTORS = pytest.mark.parametrize("v", RFC_9381_B3, ids=lambda v: f"example {v['example']}")
h = bytes.fromhex


@VECTORS
def test_rfc_9381_vector_proof_and_output(v):
    beta, pi = vrf.evaluate(h(v["SK"]), h(v["alpha"]))
    assert vrf.public_key(h(v["SK"])).hex() == v["PK"]
    assert pi.hex() == v["pi"] and len(pi) == vrf.PROOF_BYTES == 80
    assert beta.hex() == v["beta"] and len(beta) == vrf.OUTPUT_BYTES == 64
    assert vrf.prove(h(v["SK"]), h(v["alpha"])).hex() == v["pi"]
    assert vrf.proof_to_hash(h(v["pi"])).hex() == v["beta"]
    assert vrf.verify(h(v["PK"]), h(v["alpha"]), h(v["pi"])).hex() == v["beta"]


@VECTORS
def test_rfc_9381_vector_intermediate_values(v):
    x, pk, prefix = vrf._expand(h(v["SK"]))
    assert x.to_bytes(32, "little").hex() == v["x"]
    attempts = [vrf._decode(hashlib.sha512(vrf.SUITE + b"\x01" + pk + h(v["alpha"]) + bytes([c]) + b"\x00").digest()[:32])
                for c in range(v["ctr"] + 1)]
    assert [a is not None for a in attempts] == [False] * v["ctr"] + [True]
    H = vrf._encode_to_curve(pk, h(v["alpha"]))
    assert vrf._encode(H).hex() == v["H"]
    k = int.from_bytes(hashlib.sha512(prefix + h(v["H"])).digest(), "little") % vrf.Q
    assert k.to_bytes(32, "little").hex() == v["k"]
    assert vrf._encode(vrf._mul_base(k)).hex() == v["U"] and vrf._encode(vrf._mul(k, H)).hex() == v["V"]


def test_the_key_pair_is_an_ed25519_key_pair():
    for seed in (b"\x00" * 32, b"\xff" * 32, bytes.fromhex("5e496e9eb74c3d53561c6218913c1b8f489a45462ec41cb40420626e6a1c26db")):
        ours = vrf.public_key(seed)
        theirs = Ed25519PrivateKey.from_private_bytes(seed).public_key().public_bytes(
            serialization.Encoding.Raw, serialization.PublicFormat.Raw)
        assert ours == theirs and vrf.validate_key(ours)
    with pytest.raises(ValueError):
        vrf.public_key(b"short")


def test_curve_arithmetic_agrees_with_itself():
    B = vrf.BASE
    assert vrf._encode(B).hex() == "5866666666666666666666666666666666666666666666666666666666666666"
    assert vrf._is_identity(vrf._mul(vrf.Q, B)) and not vrf._is_identity(vrf._mul(vrf.Q - 1, B))
    for k in (0, 1, 2, 15, 16, 17, 2 ** 200 + 12345, vrf.Q - 1, vrf.Q + 5):
        slow = vrf.IDENTITY
        for bit in bin(k)[2:]:
            slow = vrf._double(slow)
            if bit == "1":
                slow = vrf._add(slow, B)
        assert vrf._encode(vrf._mul(k, B)) == vrf._encode(slow) == vrf._encode(vrf._mul_base(k))
    P = vrf._mul(987654321, B)
    assert vrf._encode(vrf._add(P, vrf._neg(P))) == vrf._encode(vrf.IDENTITY)
    assert vrf._encode(vrf._decode(vrf._encode(P))) == vrf._encode(P)
    assert vrf._encode(vrf._mul(5, vrf._window(P))) == vrf._encode(vrf._mul(5, P))


def test_a_wrong_proof_input_or_key_does_not_verify():
    v = RFC_9381_B3[1]
    pk, alpha, pi = h(v["PK"]), h(v["alpha"]), h(v["pi"])
    for position in (0, 5, 31, 32, 40, 47, 48, 60, 79):
        damaged = bytearray(pi); damaged[position] ^= 0x04
        assert vrf.verify(pk, alpha, bytes(damaged)) is None, position
    assert vrf.verify(pk, alpha + b"\x00", pi) is None and vrf.verify(pk, b"", pi) is None
    assert vrf.verify(h(RFC_9381_B3[0]["PK"]), alpha, pi) is None
    assert vrf.verify(pk, alpha, pi[:-1]) is None and vrf.verify(pk, alpha, pi + b"\x00") is None
    assert vrf.verify(pk[:-1], alpha, pi) is None
    too_large = pi[:48] + (int.from_bytes(pi[48:], "little") + vrf.Q).to_bytes(32, "little")
    assert vrf.verify(pk, alpha, too_large) is None
    with pytest.raises(ValueError):
        vrf.proof_to_hash(pi[:-1])


def low_order_encodings() -> list[bytes]:
    bad_y2 = 2707385501144840649318225287225658788936804267575313519463743609750303402022
    out = []
    for y, signs in ((0, (0, 1)), (1, (0,)), (bad_y2, (0, 1)), (vrf.P - bad_y2, (0, 1)), (vrf.P - 1, (0,))):
        out += [(y | (sign << 255)).to_bytes(32, "little") for sign in signs]
    return out


def test_keys_of_small_order_and_strings_that_are_no_points_are_refused():
    low = low_order_encodings()
    assert len(set(low)) == 8
    for encoding in low:
        point = vrf._decode(encoding)
        assert point is not None and vrf._is_identity(vrf._mul(8, point))
        assert vrf.validate_key(encoding) is False
    not_points = [(vrf.P).to_bytes(32, "little"), (vrf.P + 1).to_bytes(32, "little"),
                  (1 | (1 << 255)).to_bytes(32, "little"),
                  (2).to_bytes(32, "little"), b"\x01" * 31]
    for encoding in not_points:
        assert vrf._decode(encoding) is None and vrf.validate_key(encoding) is False
    assert vrf.validate_key(h(RFC_9381_B3[0]["PK"])) is True


def test_why_the_key_is_validated():
    identity_key = vrf._encode(vrf.IDENTITY)

    def forged(alpha: bytes) -> bytes:
        H = vrf._encode_to_curve(identity_key, alpha)
        k = 12345
        c = vrf._challenge(identity_key, vrf._encode(H), identity_key, vrf._encode(vrf._mul_base(k)), vrf._encode(vrf._mul(k, H)))
        return identity_key + c.to_bytes(16, "little") + k.to_bytes(32, "little")

    outputs = set()
    for alpha in (b"round 1", b"round 2", b"another day"):
        pi = forged(alpha)
        beta = vrf._verify(identity_key, alpha, pi, validate_key=False)
        assert beta is not None
        outputs.add(beta)
        assert vrf.verify(identity_key, alpha, pi) is None
    assert len(outputs) == 1


@pytest.fixture(scope="module")
def sample():
    rng = np.random.default_rng(2026)
    keys = [rng.bytes(32) for _ in range(16)]
    beacons = [rng.bytes(32) for _ in range(125)]
    eta_w, eta_m, proofs = vrf_stream.innovations(keys, beacons, workers=1)
    return keys, beacons, eta_w, eta_m, proofs


def test_both_layers_come_from_one_output_and_from_different_bytes(sample):
    keys, beacons, eta_w, eta_m, proofs = sample
    assert eta_w.shape == eta_m.shape == (16, 125) and len(proofs) == 16 and len(proofs[0]) == 125
    from scipy.special import ndtri
    beta, pi = vrf.evaluate(keys[3], vrf_stream.day_alpha(beacons[7]))
    assert pi == proofs[3][7]
    assert eta_w[3, 7] == ndtri(uniform_from_digest(beta[0:7])) and eta_m[3, 7] == ndtri(uniform_from_digest(beta[7:14]))
    assert (vrf_stream.WHITE_BYTES, vrf_stream.MATCHED_BYTES) == (slice(0, 7), slice(7, 14))
    assert eta_w[3, 7] != eta_m[3, 7]
    again = vrf_stream.innovations(keys[3:4], beacons[7:8], workers=1)
    assert again[0][0, 0] == eta_w[3, 7] and again[1][0, 0] == eta_m[3, 7]
    assert eta_w[3, 7] != eta_w[4, 7] and eta_w[3, 7] != eta_w[3, 8]
    assert vrf_stream.innovations(keys[3:4], beacons[7:8], [b"other context"], workers=1)[0][0, 0] != eta_w[3, 7]
    assert eta_w[3, 7] != prf_normals(keys[3:4], beacons[7:8], LABEL_WHITE)[0, 0]


def test_inputs_are_length_prefixed_and_domain_separated():
    assert vrf_stream.day_alpha(b"ab", b"c") != vrf_stream.day_alpha(b"a", b"bc")
    assert vrf_stream.day_alpha(b"x") != vrf_stream.init_alpha(b"x")
    assert vrf_stream.drand_context("00ff", 258) == bytes([0, 255]) + (258).to_bytes(8, "big")


@pytest.mark.parametrize("layer", ["white", "matched"])
def test_vrf_innovations_are_standard_normal(sample, layer):
    eta = (sample[2] if layer == "white" else sample[3]).ravel()
    assert np.all(np.isfinite(eta)) and len(eta) == 2000
    assert stats.kstest(eta, "norm").pvalue > 0.01
    assert abs(eta.mean()) < 3 / np.sqrt(len(eta)) and abs(eta.var() - 1) < 3 * np.sqrt(2 / len(eta))
    lag1 = np.corrcoef(eta.reshape(16, 125)[:, 1:].ravel(), eta.reshape(16, 125)[:, :-1].ravel())[0, 1]
    assert abs(lag1) < 3 / np.sqrt(len(eta))


def test_the_two_layers_are_uncorrelated(sample):
    w, m = sample[2].ravel(), sample[3].ravel()
    assert abs(np.corrcoef(w, m)[0, 1]) < 3 / np.sqrt(len(w))
    assert abs(np.corrcoef(w ** 2, m ** 2)[0, 1]) < 3 / np.sqrt(len(w))


def test_a_verifier_rebuilds_the_innovations_from_the_proofs_alone(sample):
    keys, beacons, eta_w, eta_m, proofs = sample
    pk = vrf.public_key(keys[5])
    rebuilt = vrf_stream.innovations_from_proofs(pk, beacons[:30], proofs[5][:30])
    assert np.array_equal(rebuilt[0], eta_w[5, :30]) and np.array_equal(rebuilt[1], eta_m[5, :30])
    swapped = list(proofs[5][:30]); swapped[3], swapped[4] = swapped[4], swapped[3]
    assert vrf_stream.innovations_from_proofs(pk, beacons[:30], swapped) is None
    assert vrf_stream.innovations_from_proofs(vrf.public_key(keys[6]), beacons[:30], proofs[5][:30]) is None
    assert vrf_stream.innovations_from_proofs(pk, beacons[:30], proofs[5][:29]) is None
    assert vrf_stream.innovations_from_proofs(pk, beacons[:3], proofs[5][:3], [b"x"] * 3) is None
    assert vrf_stream.innovations_from_proofs(vrf._encode(vrf.IDENTITY), beacons[:3], proofs[5][:3]) is None


def test_the_burn_in_is_stretched_from_one_output_and_can_be_rebuilt(sample):
    keys, beacons = sample[0], sample[1]
    burn, init_proofs = vrf_stream.burn_in(keys[:3], beacons[0], 1500)
    assert burn.shape == (3, 1500) and np.all(np.isfinite(burn)) and stats.kstest(burn.ravel(), "norm").pvalue > 0.01
    assert np.array_equal(vrf_stream.burn_in(keys[:3], beacons[0], 100)[0], burn[:, :100])
    rebuilt = vrf_stream.burn_in_from_proof(vrf.public_key(keys[1]), beacons[0], init_proofs[1], 1500)
    assert np.array_equal(rebuilt, burn[1])
    assert vrf_stream.burn_in_from_proof(vrf.public_key(keys[1]), beacons[1], init_proofs[1], 1500) is None
    assert vrf_stream.innovations_from_proofs(vrf.public_key(keys[1]), beacons[:1], init_proofs[1:2]) is None


def test_the_result_does_not_depend_on_the_number_of_processes(sample):
    keys, beacons, eta_w, eta_m, proofs = sample
    w2, m2, p2 = vrf_stream.innovations(keys[:4], beacons[:20], workers=2)
    assert np.array_equal(w2, eta_w[:4, :20]) and np.array_equal(m2, eta_m[:4, :20])
    assert p2 == [row[:20] for row in proofs[:4]]


def test_the_dither_takes_its_innovations_from_the_vrf_and_nothing_else_changes():
    rng = np.random.default_rng(5)
    N, A0, T = 3, 60, 40
    U = np.rint(62 + rng.normal(0, 2.5, (N, A0 + T)))
    keys, beacons = laws.draw_keys_and_beacons(rng, N, A0 + T)
    kw = dict(warmup_days=A0, window=35, irf_len=300, matched_init="stationary")
    dz = laws.Dither(keys, beacons, U, source="vrf", workers=1, **kw)
    assert dz.source == "vrf" and len(dz.proofs) == N and len(dz.proofs[0]) == T and len(dz.init_proofs) == N
    assert not dz.eta_w[:, :A0].any() and not dz.eta_m[:, :A0].any()
    eta_w, eta_m, proofs = vrf_stream.innovations(keys, beacons[A0:], workers=1)
    assert np.array_equal(dz.eta_w[:, A0:], eta_w) and np.array_equal(dz.eta_m[:, A0:], eta_m) and dz.proofs == proofs
    hm = laws.Dither(keys, beacons, U, **kw)
    assert hm.source == "hmac" and hm.proofs is None
    assert np.array_equal(hm.phi, dz.phi) and np.array_equal(hm.unit_var, dz.unit_var)
    assert not np.array_equal(hm.eta_w, dz.eta_w)
    from scipy.signal import lfilter
    burn = vrf_stream.burn_in(keys, beacons[A0 - 1], 300)[0]
    for i in range(N):
        path = lfilter([1.0], np.r_[1.0, -dz.phi[i]], np.r_[burn[i], dz.eta_m[i, A0:]])
        assert np.array_equal(dz.xm_unit[i, A0:], path[300:])
    des = dz.design("twolayer", 0.5)
    assert np.array_equal(des.zeta, laws.fresh_innovation(dz.eta_w, dz.eta_m, "twolayer", 0.5, dz.unit_var))
    with pytest.raises(ValueError, match="unknown source"):
        laws.Dither(keys, beacons, U, source="rsa", **kw)
    with pytest.raises(ValueError, match="contexts"):
        laws.Dither(keys, beacons, U, contexts=[b""] * (A0 + T), **kw)


def test_the_keyed_hash_stays_the_default_everywhere():
    p = SimParams()
    assert p.innovation_source == "hmac" and p.as_reference().innovation_source == "hmac"
    assert SimParams(innovation_source="vrf").as_reference().innovation_source == "hmac"
    with pytest.raises(Exception, match="innovation_source"):
        SimParams(innovation_source="other")
