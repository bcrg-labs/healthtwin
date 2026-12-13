from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from healthtwin.config import SimParams
from healthtwin.eproc.alarm import first_alarm, mixture_log_e
from healthtwin.rolling import lag, past_mean

PUBLIC_FEATURE_KEYS = ("steps", "sleep", "weekend", "season", "sseason", "W")

N_STEP_BINS = 16


FEATURE_BLOCK = 64


def feats_public(d: dict[str, np.ndarray]) -> np.ndarray:
    N = d["steps"].shape[0]
    if N <= FEATURE_BLOCK:
        return _feats_public(d)
    return np.concatenate([_feats_public({k: d[k][i:i + FEATURE_BLOCK] for k in PUBLIC_FEATURE_KEYS})
                           for i in range(0, N, FEATURE_BLOCK)], axis=0)


def _feats_public(d: dict[str, np.ndarray]) -> np.ndarray:
    st, sl = d["steps"], d["sleep"]
    cols = [np.ones_like(st), (st - 8000) / 2000, (lag(st) - 8000) / 2000,
            (past_mean(st, 7) - 8000) / 1500, (sl - 420) / 35,
            d["weekend"], d["season"], d["sseason"], d["W"]]
    k = np.clip((st // 1000).astype(int), 0, 15)
    oh = np.zeros(st.shape + (N_STEP_BINS,)); np.put_along_axis(oh, k[..., None], 1.0, axis=2)
    return np.concatenate([np.stack(cols, axis=2), oh], axis=2).astype(np.float32)


class PublicCache:
    def __init__(self, d: dict[str, np.ndarray], params: SimParams):
        self.params = params
        self.XD = feats_public({k: d[k] for k in PUBLIC_FEATURE_KEYS})
        N, n, q = self.XD.shape
        if n != params.n_days:
            raise ValueError(f"data has {n} days, parameters expect {params.n_days}")
        A0, T = params.warmup_days, params.audit_days
        self.invD = []; XtX = np.zeros((N, q, q)); tp = params.fit_start
        for s0 in range(A0, A0 + T, params.public_refit_days):
            Xb = self.XD[:, tp:s0].astype(np.float64)
            XtX += np.matmul(Xb.transpose(0, 2, 1), Xb); tp = s0
            self.invD.append(np.linalg.inv(XtX + params.ridge * np.eye(q)))


@dataclass
class PublicResult:
    first_alarm: np.ndarray
    log_e: np.ndarray
    increments: np.ndarray | None = None
    log_e_path: np.ndarray | None = None


def public_test(Y: np.ndarray, C: PublicCache, zeta: np.ndarray,
                valid_mask: np.ndarray | None = None, keep_paths: bool = False) -> PublicResult:
    p = C.params
    A0, T, BLK_D, FIT0 = p.warmup_days, p.audit_days, p.public_refit_days, p.fit_start
    LAM_D = np.array(p.public_lambdas)
    N = Y.shape[0]
    logs = np.zeros((len(LAM_D), N)); first = np.full(N, np.inf)
    q = C.XD.shape[2]; XtY = np.zeros((N, q)); tp = FIT0
    lam = LAM_D[:, None, None]
    kept_inc = []; kept_e = []
    for bi, s0 in enumerate(range(A0, A0 + T, BLK_D)):
        s1 = min(s0 + BLK_D, A0 + T)
        XtY += np.einsum("ntp,nt->np", C.XD[:, tp:s0], Y[:, tp:s0]); tp = s0
        beta = np.einsum("npq,nq->np", C.invD[bi], XtY)
        lo_f = max(FIT0, s0 - p.sd_window_days)
        sd = (Y[:, lo_f:s0] - np.einsum("ntp,np->nt", C.XD[:, lo_f:s0], beta)).std(1) + 1e-3
        r = Y[:, s0:s1] - np.einsum("ntp,np->nt", C.XD[:, s0:s1], beta)
        c = np.clip(r / sd[:, None], -p.public_clip, p.public_clip)
        z = zeta[:, s0:s1]
        inc = lam * c * z - 0.5 * lam ** 2 * c ** 2
        if valid_mask is not None:
            inc = inc * valid_mask[:, s0:s1][None]
        paths = logs[:, :, None] + np.cumsum(inc, axis=2)
        first = first_alarm(paths, s0 - A0, first, p.alpha)
        logs = paths[:, :, -1]
        if keep_paths:
            kept_inc.append(inc); kept_e.append(mixture_log_e(paths))
    return PublicResult(
        first_alarm=first,
        log_e=mixture_log_e(logs[:, :, None])[:, 0],
        increments=np.concatenate(kept_inc, axis=2) if keep_paths else None,
        log_e_path=np.concatenate(kept_e, axis=1) if keep_paths else None)
