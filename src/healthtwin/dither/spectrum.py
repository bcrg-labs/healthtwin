from __future__ import annotations

import numpy as np

MAX_ROOT = 0.99


def fit_ar(U: np.ndarray, lo: int, hi: int, p: int = 3) -> np.ndarray:
    x = U[:, lo:hi] - U[:, lo:hi].mean(1, keepdims=True)
    L = hi - lo
    X = np.stack([x[:, p - j - 1:L - j - 1] for j in range(p)], axis=2)
    y = x[:, p:]
    phi = np.linalg.solve(np.einsum("ntp,ntq->npq", X, X) + 1e-3 * np.eye(p),
                          np.einsum("ntp,nt->np", X, y)[..., None])[..., 0]
    comp = np.zeros((U.shape[0], p, p)); comp[:, 0, :] = phi
    comp[:, 1:, :-1] = np.eye(p - 1)
    rmax = np.abs(np.linalg.eigvals(comp)).max(1)
    f = np.where(rmax > MAX_ROOT, MAX_ROOT / rmax, 1.0)
    phi = phi * f[:, None] ** np.arange(1, p + 1)[None, :]
    return phi


def ar_irf(phi: np.ndarray, L: int) -> np.ndarray:
    R, p = phi.shape
    a = np.zeros((R, L)); a[:, 0] = 1.0
    for k in range(1, L):
        for j in range(p):
            if k - 1 - j >= 0:
                a[:, k] += phi[:, j] * a[:, k - 1 - j]
    return a


def max_root_modulus(phi: np.ndarray) -> np.ndarray:
    R, p = phi.shape
    comp = np.zeros((R, p, p)); comp[:, 0, :] = phi
    comp[:, 1:, :-1] = np.eye(p - 1)
    return np.abs(np.linalg.eigvals(comp)).max(1)
