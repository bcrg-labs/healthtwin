from __future__ import annotations

import math

import numpy as np

from healthtwin.config import SimParams

AR_ORDER = 5


def passive_drsign(Y: np.ndarray, U: np.ndarray, params: SimParams) -> np.ndarray:
    P = AR_ORDER
    N, n = Y.shape
    A0, T = params.warmup_days, params.audit_days

    def innov(Z):
        X = np.stack([Z[:, P - l - 1:n - l - 1] for l in range(P)] + [np.ones((N, n - P))], axis=2)
        tgt = Z[:, P:]
        out = np.zeros((N, T))
        for s0 in range(0, T, 28):
            t0 = A0 + s0 - P; B = min(28, T - s0)
            Xb, yb = X[:, :t0], tgt[:, :t0]
            b = np.linalg.solve(np.einsum("ntp,ntq->npq", Xb, Xb) + np.eye(P + 1),
                                np.einsum("ntp,nt->np", Xb, yb)[..., None])[..., 0]
            sl = slice(t0, t0 + B)
            out[:, s0:s0 + B] = tgt[:, sl] - np.einsum("ntp,np->nt", X[:, sl], b)
        return out
    x = np.sign(innov(Y)) * np.sign(innov(U))
    Ws = []
    for sg in (1, -1):
        xs = sg * x
        cs = np.cumsum(xs, axis=1); cs2 = np.cumsum(xs ** 2, axis=1)
        k = np.arange(1, T + 1)
        mu = np.concatenate([np.zeros((N, 1)), (cs / k)[:, :-1]], axis=1)
        m2 = np.concatenate([np.ones((N, 1)), (cs2 / k)[:, :-1]], axis=1)
        lamb = np.clip(mu / np.maximum(m2, 1e-6), 0, 0.5)
        Ws.append(np.cumsum(np.log1p(lamb * xs), axis=1))
    m = np.maximum(Ws[0], Ws[1])
    E = m + np.log(0.5 * (np.exp(Ws[0] - m) + np.exp(Ws[1] - m)))
    hit = E >= math.log(1 / params.alpha)
    return np.where(hit.any(1), hit.argmax(1), np.inf)
