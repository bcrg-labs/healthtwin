from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import fftconvolve

from healthtwin.config import SimParams
from healthtwin.eproc.alarm import first_alarm, mixture_log_e
from healthtwin.rolling import lag, lag_group_mean, past_mean

IU0, IUB = 9, 32
N_U_BINS = 13

PRIVATE_FEATURE_KEYS = ("steps", "sleep", "weekend", "season", "sseason", "W", "U")
FEATURE_BLOCK = 64


def feats_private(d: dict[str, np.ndarray], mU: np.ndarray, medU: np.ndarray,
                  groups: Sequence[tuple[int, int]]) -> tuple[np.ndarray, np.ndarray]:
    N = d["steps"].shape[0]
    if N <= FEATURE_BLOCK:
        return _feats_private(d, mU, medU, groups)
    parts = [_feats_private({k: d[k][i:i + FEATURE_BLOCK] for k in PRIVATE_FEATURE_KEYS},
                            mU[i:i + FEATURE_BLOCK], medU[i:i + FEATURE_BLOCK], groups)
             for i in range(0, N, FEATURE_BLOCK)]
    return np.concatenate([x for x, _ in parts], axis=0), np.concatenate([u for _, u in parts], axis=0)


def _feats_private(d: dict[str, np.ndarray], mU: np.ndarray, medU: np.ndarray,
                   groups: Sequence[tuple[int, int]]) -> tuple[np.ndarray, np.ndarray]:
    st, sl, U = d["steps"], d["sleep"], d["U"]
    cols = [np.ones_like(st), (st - 8000) / 2000, (lag(st) - 8000) / 2000,
            (past_mean(st, 7) - 8000) / 1500, (sl - 420) / 35]
    k = np.clip((st // 1000).astype(int), 0, 15)
    oh = np.zeros(st.shape + (16,)); np.put_along_axis(oh, k[..., None], 1.0, axis=2)
    pub = [d["weekend"], d["season"], d["sseason"], d["W"]]
    ul = [(lag_group_mean(U, a, b) - mU) / 3 for a, b in groups]
    ub = np.clip(U - medU, -6, 6).astype(int) + 6
    ohu = np.zeros(st.shape + (N_U_BINS,)); np.put_along_axis(ohu, ub[..., None], 1.0, axis=2)
    X = np.concatenate([np.stack(cols + pub + ul, axis=2), oh, ohu], axis=2)
    return X.astype(np.float32), ub


class PrivateCache:
    def __init__(self, d: dict[str, np.ndarray], mU: np.ndarray, medU: np.ndarray,
                 params: SimParams, K: int | None = None):
        XP, ub = feats_private(d, mU, medU, params.lag_groups)
        self._setup(XP, ub, IU0, IUB, params, K)

    @classmethod
    def from_features(cls, XP: np.ndarray, ub: np.ndarray, iu0: int, iub: int,
                      params: SimParams, K: int | None = None) -> "PrivateCache":
        self = cls.__new__(cls)
        self._setup(XP, ub, iu0, iub, params, K)
        return self

    def _setup(self, XP: np.ndarray, ub: np.ndarray, iu0: int, iub: int,
               params: SimParams, K: int | None) -> None:
        self.params = params
        self.K = K = params.private_window if K is None else K
        self.XP, self.ub, self.iu0, self.iub = XP, ub, iu0, iub
        N, n, p = XP.shape
        if n != params.n_days:
            raise ValueError(f"data has {n} days, parameters expect {params.n_days}")
        A0, T = params.warmup_days, params.audit_days
        if K >= T:
            raise ValueError(f"window K = {K} must be shorter than the audit ({T} days)")
        self.invP = []; XtX = np.zeros((N, p, p)); tp = params.fit_start
        for s0 in range(A0, A0 + T - K, params.private_refit_days):
            tf = s0 + K
            Xb = XP[:, tp:tf].astype(np.float64)
            XtX += np.matmul(Xb.transpose(0, 2, 1), Xb); tp = tf
            self.invP.append(np.linalg.inv(XtX + params.ridge * np.eye(p)))


def ar_fit(r: np.ndarray, p: int = 8) -> tuple[np.ndarray, np.ndarray]:
    L = r.shape[1]
    X = np.stack([r[:, p - j - 1:L - j - 1] for j in range(p)], axis=2)
    y = r[:, p:]
    phi = np.linalg.solve(np.einsum("ntp,ntq->npq", X, X) + 1e-3 * np.eye(p),
                          np.einsum("ntp,nt->np", X, y)[..., None])[..., 0]
    s2 = np.var(y - np.einsum("ntp,np->nt", X, phi), axis=1)
    return phi, np.maximum(s2, 1e-3)


def whiten(r: np.ndarray, phi: np.ndarray) -> np.ndarray:
    p = phi.shape[1]; L = r.shape[1]
    out = r[:, p:].copy()
    for j in range(1, p + 1):
        out -= phi[:, j - 1:j] * r[:, p - j:L - j]
    return out


def whiten_irf(g: np.ndarray, phi: np.ndarray) -> np.ndarray:
    out = g.copy()
    for j in range(1, phi.shape[1] + 1):
        out[:, j:] -= phi[:, j - 1:j] * g[:, :g.shape[1] - j]
    return out


@dataclass
class PrivateResult:
    K: int
    first_alarm: np.ndarray
    log_e_path: np.ndarray
    increments: np.ndarray | None = None
    residuals: np.ndarray | None = None

    def first_crossing(self, threshold: float) -> np.ndarray:
        hit = self.log_e_path >= math.log(threshold)
        return np.where(hit.any(1), hit.argmax(1) + self.K, np.inf)


def private_test(Y: np.ndarray, C: PrivateCache, streams: Sequence[tuple[np.ndarray, np.ndarray]],
                 keep_increments: bool = False, keep_residuals: bool = False) -> PrivateResult:
    p_ = C.params
    A0, T, K, BLK_P, FIT0 = p_.warmup_days, p_.audit_days, C.K, p_.private_refit_days, p_.fit_start
    LAM_P, GROUPS, L_H, W = p_.private_lambdas, p_.lag_groups, p_.response_len, p_.whiten_order
    IU0_, IUB_ = C.iu0, C.iub
    N = Y.shape[0]
    for _, a in streams:
        if a.shape[1] != K + 1:
            raise ValueError(f"stream response has {a.shape[1]} lags, window K = {K} needs {K + 1}")
    nc = 2 * len(LAM_P)
    logs = np.zeros((nc, N)); first = np.full(N, np.inf)
    p = C.XP.shape[2]; XtY = np.zeros((N, p)); tp = FIT0
    lam = np.array(LAM_P)[:, None, None]
    kept_e = []; kept_inc = []; kept_res = []
    for bi, s0 in enumerate(range(A0, A0 + T - K, BLK_P)):
        s1 = min(s0 + BLK_P, A0 + T - K); B = s1 - s0
        tf = s0 + K
        XtY += np.einsum("ntp,nt->np", C.XP[:, tp:tf], Y[:, tp:tf]); tp = tf
        beta = np.einsum("npq,nq->np", C.invP[bi], XtY)
        lo_f = max(FIT0, tf - p_.sd_window_days)
        rf = Y[:, lo_f:tf] - np.einsum("ntp,np->nt", C.XP[:, lo_f:tf], beta)
        phi, s2 = ar_fit(rf, W)
        r = Y[:, s0 - W:s1 + K] - np.einsum("ntp,np->nt", C.XP[:, s0 - W:s1 + K], beta)
        rt = whiten(r, phi)
        win = sliding_window_view(rt, K + 1, axis=1)[:, :B, :]
        h = np.zeros((N, L_H))
        for gi, (a, b) in enumerate(GROUPS):
            h[:, a:b] = beta[:, IU0_ + gi:IU0_ + gi + 1] / (3.0 * (b - a))
        th = beta[:, IUB_:IUB_ + N_U_BINS]
        thp = np.concatenate([th[:, :1], th, th[:, -1:]], axis=1)
        slope_tab = (thp[:, 2:] - thp[:, :-2]) / 2.0
        slope = h[:, :1] + np.take_along_axis(slope_tab, C.ub[:, s0:s1], axis=1)
        inc_lin = np.zeros((len(LAM_P), N, B)); inc_loc = np.zeros((len(LAM_P), N, B))
        for eta, a in streams:
            g = fftconvolve(h, a, axes=1)[:, :K + 1]
            gt = whiten_irf(g, phi)
            c_lin = np.clip(np.einsum("nsk,nk->ns", win, gt) / s2[:, None], -p_.private_clip, p_.private_clip)
            c_loc = np.clip(slope * a[:, :1] * rt[:, :B] / s2[:, None], -p_.private_clip, p_.private_clip)
            e = eta[:, s0:s1]
            inc_lin += lam * c_lin * e - 0.5 * lam ** 2 * c_lin ** 2
            inc_loc += lam * c_loc * e - 0.5 * lam ** 2 * c_loc ** 2
        inc = np.concatenate([inc_lin, inc_loc])
        paths = logs[:, :, None] + np.cumsum(inc, axis=2)
        first = first_alarm(paths, s0 - A0 + K, first, p_.alpha)
        logs = paths[:, :, -1]
        kept_e.append(mixture_log_e(paths))
        if keep_increments:
            kept_inc.append(inc)
        if keep_residuals:
            kept_res.append(rt[:, :B].copy())
    return PrivateResult(K=K, first_alarm=first, log_e_path=np.concatenate(kept_e, axis=1),
                         increments=np.concatenate(kept_inc, axis=2) if keep_increments else None,
                         residuals=np.concatenate(kept_res, axis=1) if keep_residuals else None)


def union_first_alarm(results: Sequence[PrivateResult], alpha: float) -> np.ndarray:
    threshold = len(results) / alpha
    return np.minimum.reduce([r.first_crossing(threshold) for r in results])
