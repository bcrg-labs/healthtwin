import json, math, time
import numpy as np
from scipy.stats import norm
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import redteam_sim as S
_OUT = next((x.split("=", 1)[1] for x in sys.argv if x.startswith("--out=")), "results/reference")
os.makedirs(_OUT, exist_ok=True)

t0 = time.time()
rng = np.random.default_rng(S.SEED)
d = S.generate(rng, S.N, S.n)
U = d["U"]
mU = U[:, :S.A0].mean(1, keepdims=True); medU = np.median(U[:, :S.A0], axis=1, keepdims=True)
dz = S.Dither(rng, U)
out = {}

xi, streams, zeta = dz.design("twolayer", 0.5)
Up = U + np.rint(xi)
r2 = np.random.default_rng(11)
dev = S.lag(Up - S.past_mean(Up, 28), 1)
p_up = norm.cdf(-dev / 1.5)
st = d["steps"].copy()
near = np.abs(st - 7500) < 500
up = r2.random(st.shape) < p_up
st_atk = np.where(near, np.where(up, 7550.0, 7450.0), st)
st_atk[:, :S.A0 + 1] = st[:, :S.A0 + 1]
dA = dict(d, steps=st_atk)
CA = S.Cache(dA, mU, medU)
yA = S.tier(st_atk)
out["E1_tier_lag1_mimic|private"] = S.summ(S.private_test(yA, CA, streams))
out["E1_tier_lag1_mimic|public"] = S.summ(S.public_test(yA, CA, zeta))
out["E1_mean_abs_step_change"] = round(float(np.abs(st_atk - st)[:, S.A0:].mean()), 1)
out["E1_frac_days_nudged"] = round(float((near & (st_atk != st))[:, S.A0:].mean()), 3)
C0 = S.Cache(d, mU, medU)
out["E1_control_honest|private"] = S.summ(S.private_test(S.tier(st), C0, streams))
print("E1", out, round(time.time() - t0, 1), flush=True)

_orig_K = S.K
res2 = {}
for K in (35, 120):
    S.K = K
    dz2 = S.Dither(np.random.default_rng(S.SEED + 5), U)
    C2 = S.Cache(d, mU, medU)
    for Dbud in (0.5, 1.0):
        xi2, st2, _ = dz2.design("matched", Dbud)
        y = S.service("cheat_mean28", d, U + np.rint(xi2), np.random.default_rng(4), mU)
        res2[f"K={K}|D={Dbud}|matched"] = S.summ(S.private_test(y, C2, st2))
        print("E2", K, Dbud, res2[f"K={K}|D={Dbud}|matched"], round(time.time() - t0, 1), flush=True)
    y0 = S.service("honest_coach", d, U, np.random.default_rng(1), mU)
    _, st0, _ = dz2.design("matched", 0.5)
    res2[f"K={K}|NULL|matched"] = S.summ(S.private_test(y0, C2, st0))
S.K = _orig_K
out["E2_mean28_window"] = res2
out["matched_irf_energy_within_35d_median"] = round(float(np.median(
    (dz.irf[:, :36] ** 2).sum(1) / dz.unit_var)), 3)
out["runtime_s"] = round(time.time() - t0, 1)
json.dump(out, open(os.path.join(_OUT, "results_extra.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
