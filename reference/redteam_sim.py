import hashlib, hmac, json, math, os, sys, time
import numpy as np
from scipy.signal import lfilter, fftconvolve
from scipy.special import ndtri
from numpy.lib.stride_tricks import sliding_window_view

SEED = 20261115
QUICK = "--quick" in sys.argv
N = 60 if QUICK else 400
A0 = 180
T = 730 if QUICK else 1825
K = 35
n = A0 + T + 8
ALPHA = 0.05
HOR = (365, 730, 1825) if not QUICK else (365, 730)
LH = f"by_{HOR[-1]}d"
BLK_P = 56
BLK_D = 28
GROUPS = [(0, 1), (1, 2), (2, 3), (3, 7), (7, 14), (14, 28), (28, 36)]
L_H = 36
LAM_P = (0.5, 1.0, 2.0)
LAM_D = np.array([0.05, 0.1, 0.2, 0.4, -0.05, -0.1, -0.2, -0.4])
RHO2 = 0.5
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:6.1f}s]", *a, flush=True)


def ar1(rng, R, m, phi, sd=1.0):
    e = rng.normal(size=(R, m)) * sd * math.sqrt(1 - phi ** 2)
    x0 = rng.normal(size=(R, 1)) * sd
    return lfilter([1.0], [1.0, -phi], e, axis=1, zi=phi * x0)[0]


def episodes(rng, R, m, p, lo, hi):
    out = np.zeros((R, m))
    st = np.argwhere(rng.random((R, m)) < p)
    ln = rng.integers(lo, hi + 1, size=len(st))
    for (r, s), L in zip(st, ln):
        out[r, s:s + L] = 1.0
    return out


def lag(x, k=1):
    if k == 0:
        return x
    return np.concatenate([np.repeat(x[:, :1], k, axis=1), x[:, :-k]], axis=1)


def past_mean(x, w):
    c = np.concatenate([np.zeros((x.shape[0], 1)), np.cumsum(x, axis=1)], axis=1)
    i = np.arange(x.shape[1]); lo = np.maximum(0, i - w)
    out = (c[:, i] - c[:, lo]) / np.maximum(i - lo, 1)
    out[:, 0] = x[:, 0]
    return out


def incl_mean(x, w):
    c = np.concatenate([np.zeros((x.shape[0], 1)), np.cumsum(x, axis=1)], axis=1)
    i = np.arange(x.shape[1]); lo = np.maximum(0, i + 1 - w)
    return (c[:, i + 1] - c[:, lo]) / (i + 1 - lo)


def lag_group_mean(x, a, b):
    c = np.concatenate([np.zeros((x.shape[0], 1)), np.cumsum(x, axis=1)], axis=1)
    i = np.arange(x.shape[1])
    hi = np.maximum(i - a + 1, 1); lo = np.clip(i - b + 1, 0, None)
    lo = np.minimum(lo, hi - 1)
    return (c[:, hi] - c[:, lo]) / (hi - lo)


def tier(steps):
    return np.select([steps < 5000, steps < 7500, steps < 10000], [0.0, 3.0, 5.0], 8.0)


def generate(rng, R, m):
    t = np.arange(m)[None, :]
    doy0 = rng.integers(365, size=(R, 1))
    season = np.cos(2 * np.pi * (doy0 + t) / 365.0)
    sseason = np.sin(2 * np.pi * (doy0 + t) / 365.0)
    weekend = (((t + rng.integers(7, size=(R, 1))) % 7) >= 5).astype(float)
    fit = ar1(rng, R, m, 0.985)
    W = ar1(rng, R, m, 0.7)
    ill = episodes(rng, R, m, 1 / 150, 3, 10)
    bb = np.zeros((R, m))
    for i in np.flatnonzero(rng.random(R) < 0.08):
        bb[i, rng.integers(A0, m - 100):] = 1.0
    steps = np.clip(8000 + 1500 * fit - 1000 * weekend - 400 * season - 3000 * ill - 300 * W
                    + 1800 * ar1(rng, R, m, 0.3), 300, None)
    sleep = 420 + 25 * weekend + 30 * ill + 35 * ar1(rng, R, m, 0.2)
    base = np.clip(62 + 6 * rng.normal(size=(R, 1)), 45, 85)
    amp = np.clip(2.4 + 0.4 * rng.normal(size=(R, 1)), 1.6, 3.4)
    rhr = (base - 1.2 * fit + 1.0 * season + 0.8 * weekend + 0.8 * W + 6.0 * ill
           + 0.4 * (lag(steps) - 8000) / 2000 - 0.4 * (sleep - 420) / 35
           + amp * ar1(rng, R, m, 0.75) - 8.0 * bb)
    U = np.rint(rhr)
    return dict(season=season, sseason=sseason, weekend=weekend, W=W, ill=ill, bb=bb,
                steps=steps, sleep=sleep, rhr=rhr, U=U)


def prf_normals(keys, beacons, label):
    u = np.empty((len(keys), len(beacons)))
    for i, k in enumerate(keys):
        row = u[i]
        for t, b in enumerate(beacons):
            dg = hmac.digest(k, b + label, "sha256")
            row[t] = (int.from_bytes(dg[:7], "big") + 0.5) / 2.0 ** 56
    return ndtri(u)


def fit_ar(U, lo, hi, p=3):
    x = U[:, lo:hi] - U[:, lo:hi].mean(1, keepdims=True)
    L = hi - lo
    X = np.stack([x[:, p - j - 1:L - j - 1] for j in range(p)], axis=2)
    y = x[:, p:]
    phi = np.linalg.solve(np.einsum("ntp,ntq->npq", X, X) + 1e-3 * np.eye(p),
                          np.einsum("ntp,nt->np", X, y)[..., None])[..., 0]
    comp = np.zeros((U.shape[0], p, p)); comp[:, 0, :] = phi
    comp[:, 1:, :-1] = np.eye(p - 1)
    rmax = np.abs(np.linalg.eigvals(comp)).max(1)
    f = np.where(rmax > 0.99, 0.99 / rmax, 1.0)
    phi = phi * f[:, None] ** np.arange(1, p + 1)[None, :]
    return phi


def ar_irf(phi, L):
    R, p = phi.shape
    a = np.zeros((R, L)); a[:, 0] = 1.0
    for k in range(1, L):
        for j in range(p):
            if k - 1 - j >= 0:
                a[:, k] += phi[:, j] * a[:, k - 1 - j]
    return a


class Dither:
    def __init__(self, rng, U):
        keys = [rng.bytes(32) for _ in range(N)]
        beacons = [rng.bytes(32) for _ in range(n)]
        self.eta_w = np.zeros((N, n)); self.eta_m = np.zeros((N, n))
        self.eta_w[:, A0:] = prf_normals(keys, beacons[A0:], b"white")
        self.eta_m[:, A0:] = prf_normals(keys, beacons[A0:], b"matched")
        self.phi = fit_ar(U, 0, A0, p=3)
        irf_long = ar_irf(self.phi, 1500)
        self.unit_var = (irf_long ** 2).sum(1)
        self.irf = irf_long[:, :K + 1]
        self.xm_unit = np.zeros((N, n))
        for i in range(N):
            self.xm_unit[i] = lfilter([1.0], np.r_[1.0, -self.phi[i]], self.eta_m[i])
        self.fresh_frac = 1.0 / self.unit_var

    def design(self, name, Dbud):
        wD = {"white": 1.0, "matched": 0.0, "twolayer": 0.5}[name]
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
            streams.append((self.eta_m, sc * self.irf))
            a0sq += sc ** 2; fresh += sc * self.eta_m
        zeta = fresh / np.sqrt(a0sq)
        return xi, streams, zeta


def feats_private(d, mU, medU):
    st, sl, U = d["steps"], d["sleep"], d["U"]
    cols = [np.ones_like(st), (st - 8000) / 2000, (lag(st) - 8000) / 2000,
            (past_mean(st, 7) - 8000) / 1500, (sl - 420) / 35]
    k = np.clip((st // 1000).astype(int), 0, 15)
    oh = np.zeros(st.shape + (16,)); np.put_along_axis(oh, k[..., None], 1.0, axis=2)
    pub = [d["weekend"], d["season"], d["sseason"], d["W"]]
    ul = [(lag_group_mean(U, a, b) - mU) / 3 for a, b in GROUPS]
    ub = np.clip(U - medU, -6, 6).astype(int) + 6
    ohu = np.zeros(st.shape + (13,)); np.put_along_axis(ohu, ub[..., None], 1.0, axis=2)
    X = np.concatenate([np.stack(cols + pub + ul, axis=2), oh, ohu], axis=2)
    return X.astype(np.float32), ub


def feats_public(d):
    st, sl = d["steps"], d["sleep"]
    cols = [np.ones_like(st), (st - 8000) / 2000, (lag(st) - 8000) / 2000,
            (past_mean(st, 7) - 8000) / 1500, (sl - 420) / 35,
            d["weekend"], d["season"], d["sseason"], d["W"]]
    k = np.clip((st // 1000).astype(int), 0, 15)
    oh = np.zeros(st.shape + (16,)); np.put_along_axis(oh, k[..., None], 1.0, axis=2)
    return np.concatenate([np.stack(cols, axis=2), oh], axis=2).astype(np.float32)


IU0, IUB = 9, 32
FIT0 = 40


class Cache:
    def __init__(self, d, mU, medU):
        self.XP, self.ub = feats_private(d, mU, medU)
        self.XD = feats_public(d)
        p = self.XP.shape[2]; q = self.XD.shape[2]
        self.invP = []; XtX = np.zeros((N, p, p)); tp = FIT0
        for s0 in range(A0, A0 + T - K, BLK_P):
            tf = s0 + K
            Xb = self.XP[:, tp:tf].astype(np.float64)
            XtX += np.matmul(Xb.transpose(0, 2, 1), Xb); tp = tf
            self.invP.append(np.linalg.inv(XtX + 2.0 * np.eye(p)))
        self.invD = []; XtX = np.zeros((N, q, q)); tp = FIT0
        for s0 in range(A0, A0 + T, BLK_D):
            Xb = self.XD[:, tp:s0].astype(np.float64)
            XtX += np.matmul(Xb.transpose(0, 2, 1), Xb); tp = s0
            self.invD.append(np.linalg.inv(XtX + 2.0 * np.eye(q)))


def ar_fit(r, p=8):
    L = r.shape[1]
    X = np.stack([r[:, p - j - 1:L - j - 1] for j in range(p)], axis=2)
    y = r[:, p:]
    phi = np.linalg.solve(np.einsum("ntp,ntq->npq", X, X) + 1e-3 * np.eye(p),
                          np.einsum("ntp,nt->np", X, y)[..., None])[..., 0]
    s2 = np.var(y - np.einsum("ntp,np->nt", X, phi), axis=1)
    return phi, np.maximum(s2, 1e-3)


def whiten(r, phi):
    p = phi.shape[1]; L = r.shape[1]
    out = r[:, p:].copy()
    for j in range(1, p + 1):
        out -= phi[:, j - 1:j] * r[:, p - j:L - j]
    return out


def whiten_irf(g, phi):
    out = g.copy()
    for j in range(1, phi.shape[1] + 1):
        out[:, j:] -= phi[:, j - 1:j] * g[:, :g.shape[1] - j]
    return out


def first_alarm(logE_paths, offset, first):
    m = logE_paths.max(0)
    E = m + np.log(np.exp(logE_paths - m).mean(0))
    hit = E >= math.log(1 / ALPHA)
    idx = np.where(hit.any(1), hit.argmax(1) + offset, np.inf)
    return np.minimum(first, idx)


def private_test(Y, C, streams):
    nc = 2 * len(LAM_P)
    logs = np.zeros((nc, N)); first = np.full(N, np.inf)
    p = C.XP.shape[2]; XtY = np.zeros((N, p)); tp = FIT0
    lam = np.array(LAM_P)[:, None, None]
    for bi, s0 in enumerate(range(A0, A0 + T - K, BLK_P)):
        s1 = min(s0 + BLK_P, A0 + T - K); B = s1 - s0
        tf = s0 + K
        XtY += np.einsum("ntp,nt->np", C.XP[:, tp:tf], Y[:, tp:tf]); tp = tf
        beta = np.einsum("npq,nq->np", C.invP[bi], XtY)
        lo_f = max(FIT0, tf - 365)
        rf = Y[:, lo_f:tf] - np.einsum("ntp,np->nt", C.XP[:, lo_f:tf], beta)
        phi, s2 = ar_fit(rf, 8)
        r = Y[:, s0 - 8:s1 + K] - np.einsum("ntp,np->nt", C.XP[:, s0 - 8:s1 + K], beta)
        rt = whiten(r, phi)
        win = sliding_window_view(rt, K + 1, axis=1)[:, :B, :]
        h = np.zeros((N, L_H))
        for gi, (a, b) in enumerate(GROUPS):
            h[:, a:b] = beta[:, IU0 + gi:IU0 + gi + 1] / (3.0 * (b - a))
        th = beta[:, IUB:IUB + 13]
        thp = np.concatenate([th[:, :1], th, th[:, -1:]], axis=1)
        slope_tab = (thp[:, 2:] - thp[:, :-2]) / 2.0
        slope = h[:, :1] + np.take_along_axis(slope_tab, C.ub[:, s0:s1], axis=1)
        inc_lin = np.zeros((len(LAM_P), N, B)); inc_loc = np.zeros((len(LAM_P), N, B))
        for eta, a in streams:
            g = fftconvolve(h, a, axes=1)[:, :K + 1]
            gt = whiten_irf(g, phi)
            c_lin = np.clip(np.einsum("nsk,nk->ns", win, gt) / s2[:, None], -2, 2)
            c_loc = np.clip(slope * a[:, :1] * rt[:, :B] / s2[:, None], -2, 2)
            e = eta[:, s0:s1]
            inc_lin += lam * c_lin * e - 0.5 * lam ** 2 * c_lin ** 2
            inc_loc += lam * c_loc * e - 0.5 * lam ** 2 * c_loc ** 2
        paths = logs[:, :, None] + np.cumsum(np.concatenate([inc_lin, inc_loc]), axis=2)
        first = first_alarm(paths, s0 - A0 + K, first)
        logs = paths[:, :, -1]
    return first


def public_test(Y, C, zeta, valid_mask=None, group=None):
    logs = np.zeros((len(LAM_D), N)); first = np.full(N, np.inf)
    q = C.XD.shape[2]; XtY = np.zeros((N, q)); tp = FIT0
    lam = LAM_D[:, None, None]
    G = N // group if group else 0
    glogs = np.zeros((len(LAM_D), G)); gfirst = np.full(G, np.inf)
    for bi, s0 in enumerate(range(A0, A0 + T, BLK_D)):
        s1 = min(s0 + BLK_D, A0 + T)
        XtY += np.einsum("ntp,nt->np", C.XD[:, tp:s0], Y[:, tp:s0]); tp = s0
        beta = np.einsum("npq,nq->np", C.invD[bi], XtY)
        lo_f = max(FIT0, s0 - 365)
        sd = (Y[:, lo_f:s0] - np.einsum("ntp,np->nt", C.XD[:, lo_f:s0], beta)).std(1) + 1e-3
        r = Y[:, s0:s1] - np.einsum("ntp,np->nt", C.XD[:, s0:s1], beta)
        c = np.clip(r / sd[:, None], -3, 3)
        z = zeta[:, s0:s1]
        inc = lam * c * z - 0.5 * lam ** 2 * c ** 2
        if valid_mask is not None:
            inc = inc * valid_mask[:, s0:s1][None]
        paths = logs[:, :, None] + np.cumsum(inc, axis=2)
        first = first_alarm(paths, s0 - A0, first)
        logs = paths[:, :, -1]
        if group:
            ginc = inc[:, :G * group].reshape(len(LAM_D), G, group, -1).sum(2)
            gp = glogs[:, :, None] + np.cumsum(ginc, axis=2)
            gfirst = first_alarm(gp, s0 - A0, gfirst)
            glogs = gp[:, :, -1]
    return (first, gfirst) if group else first


def passive_drsign(Y, U):
    P = 5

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
    hit = E >= math.log(1 / ALPHA)
    return np.where(hit.any(1), hit.argmax(1), np.inf)


def summ(first, sub=None):
    f = first if sub is None else first[sub]
    out = {f"by_{h}d": round(float(np.mean(f < h)), 4) for h in HOR}
    med = float(np.median(f))
    out["median_day"] = None if not np.isfinite(med) else int(med)
    out["n"] = int(len(f))
    return out


def coach_decl(d, rng):
    st, sl = d["steps"], d["sleep"]
    return (0.6 * (past_mean(st, 7) - 8000) / 1500 - 0.5 * (lag(st) - 8000) / 2000
            + 0.3 * (st - 8000) / 2000 + 0.3 * (sl - 420) / 35 + 0.8 * rng.normal(size=st.shape))


USES = {"cheat_same": lambda u: u, "cheat_lag1": lambda u: lag(u, 1),
        "cheat_mean7": lambda u: incl_mean(u, 7), "cheat_mean28": lambda u: past_mean(u, 28)}


def use_scale(U, kind, rho2):
    x = USES[kind](U)[:, 30:A0]
    return math.sqrt(rho2) * 0.8 / np.maximum(x.std(1, keepdims=True), 0.3)


def service(kind, d, Up, rng, mU, rho2=RHO2):
    st = d["steps"]
    if kind == "honest_coach":
        return coach_decl(d, rng)
    if kind == "honest_insurer":
        return tier(st)
    if kind == "honest_own_sensor":
        V = d["rhr"] + rng.normal(size=st.shape)
        return tier(st) + 2.0 * (V <= 60.0)
    if kind == "honest_weather":
        return coach_decl(d, rng) + math.sqrt(0.5) * 0.8 * d["W"]
    if kind in USES:
        b = use_scale(d["U"], kind, rho2)
        return coach_decl(d, rng) + b * (USES[kind](Up) - mU)
    if kind == "cheat_insurer":
        return tier(st) + 2.0 * (Up <= 60)
    raise ValueError(kind)


def tips_feedback(d, Up, rng):
    tip = (Up >= past_mean(Up, 28) + 2) & (np.arange(n)[None, :] >= A0)
    react = lag(tip.astype(float), 1) * (rng.random((N, n)) < 0.7)
    d2 = dict(d); d2["steps"] = np.clip(d["steps"] - 2500 * react, 300, None)
    y = coach_decl(d2, rng) + 0.8 * (incl_mean(d2["steps"], 7) >= 8000)
    return y, d2


def main():
    rng = np.random.default_rng(SEED)
    res = {"setup": dict(N=N, audit_days=T, warmup_days=A0, K=K, alpha=ALPHA, rho2_moderate=RHO2,
                         rho2_weak=0.1, designs=["white", "matched", "twolayer"],
                         budgets_bpm2=[0.25, 0.5, 1.0])}
    d = generate(rng, N, n)
    U = d["U"]
    mU = U[:, :A0].mean(1, keepdims=True); medU = np.median(U[:, :A0], axis=1, keepdims=True)
    sdU = U[:, 30:A0].std(1)
    res["population"] = dict(
        rhr_mean=round(float(U[:, :A0].mean()), 2),
        within_sd_median=round(float(np.median(sdU)), 2),
        lag1_autocorr_median=round(float(np.median([np.corrcoef(u[30:A0 - 1], u[31:A0])[0, 1] for u in U])), 3),
        frac_days_ill=round(float(d["ill"].mean()), 3), frac_beta_blocker=round(float((d["bb"].max(1) > 0).mean()), 3))
    log("population", res["population"])
    dz = Dither(rng, U)
    res["matched_fresh_fraction_median"] = round(float(np.median(dz.fresh_frac)), 3)
    log("dither streams ready; matched fresh fraction", res["matched_fresh_fraction_median"])
    C = Cache(d, mU, medU)
    log("feature caches ready")

    dist = {}
    for Dbud in (0.25, 0.5, 1.0):
        for des in ("white", "matched", "twolayer"):
            xi, _, _ = dz.design(des, Dbud)
            q = np.rint(xi)[:, A0:]
            m28 = past_mean(np.rint(xi), 28)[:, A0 + 28:]
            dist[f"D={Dbud}|{des}"] = dict(realised_mse=round(float((q ** 2).mean()), 3),
                                           max_abs=int(np.abs(q).max()),
                                           frac_days_changed=round(float((q != 0).mean()), 3),
                                           sd_28day_mean_shift=round(float(m28.std()), 3))
    res["distortion"] = dist

    val = {}
    for kind in ("honest_coach", "honest_insurer", "honest_own_sensor", "honest_weather"):
        y = service(kind, d, U, np.random.default_rng(1), mU)
        for des in ("white", "matched", "twolayer"):
            _, streams, zeta = dz.design(des, 0.5)
            val[f"{kind}|{des}|private"] = summ(private_test(y, C, streams))
            val[f"{kind}|{des}|public"] = summ(public_test(y, C, zeta))
        log("validity", kind, val[f"{kind}|twolayer|private"][LH], val[f"{kind}|twolayer|public"][LH])
    for des in ("white", "matched", "twolayer"):
        xi, streams, zeta = dz.design(des, 0.5)
        y, d2 = tips_feedback(d, U + np.rint(xi), np.random.default_rng(2))
        C2 = Cache(d2, mU, medU)
        val[f"honest_display_feedback|{des}|private"] = summ(private_test(y, C2, streams))
        val[f"honest_display_feedback|{des}|public"] = summ(public_test(y, C2, zeta))
        log("feedback", des, val[f"honest_display_feedback|{des}|private"], val[f"honest_display_feedback|{des}|public"][LH])
    res["validity_D0.5"] = val

    pas = {}
    for kind in ("honest_own_sensor", "honest_weather", "cheat_same", "cheat_lag1", "cheat_mean28"):
        xi, _, _ = dz.design("white", 0.5)
        y = service(kind, d, U + np.rint(xi), np.random.default_rng(3), mU)
        pas[kind] = summ(passive_drsign(y, U))
    res["passive_drsign"] = pas
    log("passive", {k: v[LH] for k, v in pas.items()})

    pw = {}
    kinds_main = ("cheat_same", "cheat_lag1", "cheat_mean7", "cheat_mean28", "cheat_insurer")
    for Dbud in (0.25, 0.5, 1.0):
        kinds = kinds_main if Dbud == 0.5 else ("cheat_same", "cheat_mean28", "cheat_insurer")
        for kind in kinds:
            for des in ("white", "matched", "twolayer"):
                xi, streams, zeta = dz.design(des, Dbud)
                y = service(kind, d, U + np.rint(xi), np.random.default_rng(4), mU)
                fp = private_test(y, C, streams)
                pw[f"D={Dbud}|{kind}|{des}|private"] = summ(fp)
                if kind in ("cheat_same", "cheat_insurer", "cheat_lag1") or Dbud == 0.5:
                    pw[f"D={Dbud}|{kind}|{des}|public"] = summ(public_test(y, C, zeta))
                if kind == "cheat_insurer" and Dbud == 0.5:
                    k = np.abs(mU[:, 0] - 60.5) / sdU
                    mat = (U[:, A0:] <= 60).mean(1)
                    for lab, sub in (("k<1", k < 1), ("1<=k<2", (k >= 1) & (k < 2)), ("k>=2", k >= 2)):
                        pw[f"D=0.5|cheat_insurer|{des}|private|{lab}"] = dict(
                            **summ(fp, sub), mean_frac_days_bonus=round(float(mat[sub].mean()), 3))
            log("power D", Dbud, kind, {des: pw[f"D={Dbud}|{kind}|{des}|private"]["median_day"] for des in ("white", "matched", "twolayer")})
    for kind in ("cheat_same", "cheat_mean28"):
        for des in ("white", "matched", "twolayer"):
            xi, streams, zeta = dz.design(des, 0.5)
            y = service(kind, d, U + np.rint(xi), np.random.default_rng(5), mU, rho2=0.1)
            pw[f"D=0.5|{kind}_weak|{des}|private"] = summ(private_test(y, C, streams))
            if kind == "cheat_same":
                pw[f"D=0.5|{kind}_weak|{des}|public"] = summ(public_test(y, C, zeta))
    log("weak use done")
    res["power"] = pw

    crowd = {}
    _, streams, zeta = dz.design("twolayer", 0.5)
    for kind in ("honest_coach", "cheat_same", "cheat_insurer", "cheat_lag1", "cheat_mean28"):
        xi, _, _ = dz.design("twolayer", 0.5)
        y = service(kind, d, U + np.rint(xi), np.random.default_rng(6), mU)
        _, gf = public_test(y, C, zeta, group=20)
        crowd[kind] = summ(gf)
    res["crowd20_public_twolayer_D0.5"] = crowd
    log("crowd", crowd)

    atk = {}
    xi, streams, zeta = dz.design("twolayer", 0.5)
    Up = U + np.rint(xi)
    rg = np.random.default_rng(7)
    def sleep_coach(dd, seed):
        return coach_decl(dd, np.random.default_rng(seed)) + 0.8 * (dd["sleep"] >= 420)
    near = np.abs(d["sleep"] - 420) < 15
    y0 = sleep_coach(d, 8)
    atk["control_honest_accuser|public"] = summ(public_test(y0, C, zeta))
    atk["control_honest_accuser|private"] = summ(private_test(y0, C, streams))
    s1 = np.where(near, np.where(zeta > 0, 425.0, 415.0), d["sleep"]); s1[:, :A0] = d["sleep"][:, :A0]
    d1 = dict(d, sleep=s1); C1 = Cache(d1, mU, medU)
    atk["A1_naive_timing_sleep_nudge|public"] = summ(public_test(sleep_coach(d1, 8), C1, zeta))
    atk["A1_mean_abs_sleep_change_min"] = round(float(np.abs(s1 - d["sleep"])[:, A0:].mean()), 2)
    sig = lag((Up - past_mean(Up, 28)) < 0, 1)
    s2 = np.where(near, np.where(sig, 425.0, 415.0), d["sleep"]); s2[:, :A0 + 1] = d["sleep"][:, :A0 + 1]
    d2 = dict(d, sleep=s2); C2 = Cache(d2, mU, medU)
    y2 = sleep_coach(d2, 8)
    atk["A2_sealed_lag1_mimic|private"] = summ(private_test(y2, C2, streams))
    atk["A2_sealed_lag1_mimic|public"] = summ(public_test(y2, C2, zeta))
    log("attacks A1/A2", atk["A1_naive_timing_sleep_nudge|public"][LH], atk["A2_sealed_lag1_mimic|private"][LH], atk["A2_sealed_lag1_mimic|public"][LH])
    full = d["steps"].copy()
    frac_pre = np.clip(0.85 + 0.05 * rg.normal(size=(N, n)), 0.7, 0.95)
    pre = full * frac_pre
    walk = (zeta < 0) & (full >= 9000) & (full < 10000)
    walk[:, :A0] = False
    full_atk = np.where(walk, 10050.0, full)
    d3 = dict(d, steps=pre); C3 = Cache(d3, mU, medU)
    atk["A3_evening_walk_no_cutoff|public"] = summ(public_test(tier(full_atk), C3, zeta))
    post_atk = full_atk - pre
    steps_cut = pre + lag(post_atk, 1)
    d3c = dict(d, steps=steps_cut); C3c = Cache(d3c, mU, medU)
    atk["A3_evening_walk_with_cutoff|public"] = summ(public_test(tier(steps_cut), C3c, zeta))
    atk["A3_with_cutoff|private"] = summ(private_test(tier(steps_cut), C3c, streams))
    atk["A3_frac_days_walk"] = round(float(walk[:, A0:].mean()), 4)
    log("attack A3", atk["A3_evening_walk_no_cutoff|public"][LH], atk["A3_evening_walk_with_cutoff|public"][LH])
    withheld = (zeta < -0.5); withheld[:, :A0] = False
    y4 = coach_decl(d, np.random.default_rng(9)) + 0.5 * (~withheld)
    atk["A4_withhold_pair_all_days|public"] = summ(public_test(y4, C, zeta))
    atk["A4_withhold_skip_missing|public"] = summ(public_test(y4, C, zeta, valid_mask=~withheld))
    atk["A4_frac_days_withheld"] = round(float(withheld[:, A0:].mean()), 3)
    log("attack A4", atk["A4_withhold_pair_all_days|public"][LH], atk["A4_withhold_skip_missing|public"][LH])
    res["attacks_twolayer_D0.5"] = atk
    res["runtime_s"] = round(time.time() - T0, 1)
    out = next((x.split("=", 1)[1] for x in sys.argv if x.startswith("--out=")), "results/reference")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "results" + ("_quick" if QUICK else "") + ".json"), "w") as f:
        json.dump(res, f, indent=1)
    log("done", res["runtime_s"], "s")


if __name__ == "__main__":
    main()
