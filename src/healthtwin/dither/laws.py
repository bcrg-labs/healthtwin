from __future__ import annotations

import math
from typing import NamedTuple, Sequence

import numpy as np
from scipy.signal import lfilter

from healthtwin.config import SimParams
from healthtwin.dither.prf import (DEFAULT_MAPPING, LABEL_MATCHED, LABEL_WHITE, prf_normals,
                                   prf_normals_for_labels)
from healthtwin.dither.spectrum import ar_irf, fit_ar
from healthtwin.rolling import past_mean

WHITE_SHARE = {"white": 1.0, "matched": 0.0, "twolayer": 0.5}
DESIGNS = tuple(WHITE_SHARE)

DEFAULT_CLIP = 3

KEY_BYTES = 32
BEACON_BYTES = 32

LABEL_MATCHED_INIT = b"matched-init"
MATCHED_INITS = ("stationary", "zero")

SOURCES = ("hmac", "vrf")


class DitherDesign(NamedTuple):
    xi: np.ndarray
    streams: list[tuple[np.ndarray, np.ndarray]]
    zeta: np.ndarray


def fresh_innovation(eta_w: np.ndarray, eta_m: np.ndarray, name: str, Dbud: float,
                     unit_var: np.ndarray) -> np.ndarray:
    if name not in WHITE_SHARE:
        raise ValueError(f"unknown design {name!r}; expected one of {DESIGNS}")
    N, n = eta_w.shape
    wD = WHITE_SHARE[name]
    a0sq = np.zeros((N, 1)); fresh = np.zeros((N, n))
    if wD > 0:
        s = math.sqrt(wD * Dbud)
        a0sq += s ** 2; fresh += s * eta_w
    if wD < 1:
        sc = np.sqrt((1 - wD) * Dbud / unit_var)[:, None]
        a0sq += sc ** 2; fresh += sc * eta_m
    return fresh / np.sqrt(a0sq)


def draw_keys_and_beacons(rng: np.random.Generator, n_persons: int,
                          n_days: int) -> tuple[list[bytes], list[bytes]]:
    keys = [rng.bytes(KEY_BYTES) for _ in range(n_persons)]
    beacons = [rng.bytes(BEACON_BYTES) for _ in range(n_days)]
    return keys, beacons


class Dither:
    def __init__(self, keys: Sequence[bytes], beacons: Sequence[bytes], U: np.ndarray,
                 warmup_days: int, window: int = 35, irf_len: int = 1500,
                 mapping: str = DEFAULT_MAPPING, matched_init: str = "zero", ar_order: int = 3,
                 source: str = "hmac", contexts: Sequence[bytes] | None = None, workers: int | None = None):
        N, n, A0 = len(keys), len(beacons), warmup_days
        if U.shape != (N, n):
            raise ValueError(f"U has shape {U.shape}, expected {(N, n)}")
        self.keys = list(keys)
        self.beacons = list(beacons)
        self.warmup_days = A0
        self.window = window
        self.mapping = mapping
        if matched_init not in MATCHED_INITS:
            raise ValueError(f"unknown matched_init {matched_init!r}; expected one of {MATCHED_INITS}")
        self.matched_init = matched_init
        if source not in SOURCES:
            raise ValueError(f"unknown source {source!r}; expected one of {SOURCES}")
        if contexts is not None and (source != "vrf" or len(contexts) != n):
            raise ValueError("contexts belong to the VRF source and need one entry per beacon round")
        self.source = source
        self.contexts = None if contexts is None else list(contexts)
        self.proofs: list[list[bytes]] | None = None
        self.init_proofs: list[bytes] | None = None
        self.eta_w = np.zeros((N, n)); self.eta_m = np.zeros((N, n))
        if source == "hmac":
            self.eta_w[:, A0:] = prf_normals(keys, beacons[A0:], LABEL_WHITE, mapping)
            self.eta_m[:, A0:] = prf_normals(keys, beacons[A0:], LABEL_MATCHED, mapping)
        else:
            from healthtwin.dither import vrf_stream
            self.eta_w[:, A0:], self.eta_m[:, A0:], self.proofs = vrf_stream.innovations(
                keys, beacons[A0:], None if contexts is None else contexts[A0:], mapping, workers)
        self.phi = fit_ar(U, 0, A0, p=ar_order)
        irf_long = ar_irf(self.phi, irf_len)
        self.irf_long = irf_long
        self.unit_var = (irf_long ** 2).sum(1)
        self.irf = irf_long[:, :window + 1]
        self.xm_unit = np.zeros((N, n))
        if matched_init == "zero":
            for i in range(N):
                self.xm_unit[i] = lfilter([1.0], np.r_[1.0, -self.phi[i]], self.eta_m[i])
        else:
            if source == "hmac":
                labels = [LABEL_MATCHED_INIT + j.to_bytes(2, "big") for j in range(irf_len)]
                burn = prf_normals_for_labels(keys, beacons[A0 - 1], labels, mapping)
            else:
                burn, self.init_proofs = vrf_stream.burn_in(
                    keys, beacons[A0 - 1], irf_len, b"" if contexts is None else contexts[A0 - 1], mapping)
            for i in range(N):
                path = lfilter([1.0], np.r_[1.0, -self.phi[i]], np.r_[burn[i], self.eta_m[i, A0:]])
                self.xm_unit[i, A0:] = path[irf_len:]
        self.fresh_frac = 1.0 / self.unit_var

    @classmethod
    def from_rng(cls, rng: np.random.Generator, U: np.ndarray, params: SimParams) -> "Dither":
        keys, beacons = draw_keys_and_beacons(rng, U.shape[0], U.shape[1])
        return cls(keys, beacons, U, params.warmup_days, params.private_window, params.irf_len,
                   params.prf_mapping, params.matched_init, params.matched_ar_order,
                   source=params.innovation_source)

    def design(self, name: str, Dbud: float, window: int | None = None) -> DitherDesign:
        if name not in WHITE_SHARE:
            raise ValueError(f"unknown design {name!r}; expected one of {DESIGNS}")
        N, n = self.eta_w.shape; K = self.window if window is None else window
        irf = self.irf_long[:, :K + 1]
        wD = WHITE_SHARE[name]
        xi = np.zeros((N, n)); streams = []
        a0sq = np.zeros((N, 1)); fresh = np.zeros((N, n))
        if wD > 0:
            s = math.sqrt(wD * Dbud)
            xi += s * self.eta_w
            a = np.zeros((N, K + 1)); a[:, 0] = s
            streams.append((self.eta_w, a))
            a0sq += s ** 2; fresh += s * self.eta_w
        if wD < 1:
            sc = np.sqrt((1 - wD) * Dbud / self.unit_var)[:, None]
            xi += sc * self.xm_unit
            streams.append((self.eta_m, sc * irf))
            a0sq += sc ** 2; fresh += sc * self.eta_m
        zeta = fresh / np.sqrt(a0sq)
        return DitherDesign(xi, streams, zeta)


def rounded_shift(xi: np.ndarray, clip: int | None = DEFAULT_CLIP) -> np.ndarray:
    q = np.rint(xi)
    if clip is not None:
        q = np.clip(q, -clip, clip)
    return q


def transmit(U: np.ndarray, xi: np.ndarray, clip: int | None = DEFAULT_CLIP) -> np.ndarray:
    return U + rounded_shift(xi, clip)


def distortion_stats(xi: np.ndarray, warmup_days: int,
                     clip: int | None = DEFAULT_CLIP) -> dict[str, float | int]:
    A0 = warmup_days
    shift = rounded_shift(xi, clip)
    q = shift[:, A0:]
    m28 = past_mean(shift, 28)[:, A0 + 28:]
    return dict(realised_mse=round(float((q ** 2).mean()), 3),
                max_abs=int(np.abs(q).max()),
                frac_days_changed=round(float((q != 0).mean()), 3),
                sd_28day_mean_shift=round(float(m28.std()), 3),
                days_clipped=int((np.rint(xi)[:, A0:] != q).sum()))
