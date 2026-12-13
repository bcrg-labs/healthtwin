import json, time
import numpy as np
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
S.K = 120
dz = S.Dither(rng, U)
C = S.Cache(d, mU, medU)
out = {"K": S.K}
for des in ("white", "matched", "twolayer"):
    _, st0, _ = dz.design(des, 0.5)
    y0 = S.service("honest_coach", d, U, np.random.default_rng(1), mU)
    out[f"NULL_honest_coach|{des}|private"] = S.summ(S.private_test(y0, C, st0))
    y0 = S.service("honest_own_sensor", d, U, np.random.default_rng(1), mU)
    out[f"NULL_own_sensor|{des}|private"] = S.summ(S.private_test(y0, C, st0))
for Dbud in (0.25, 0.5, 1.0):
    for kind in ("cheat_same", "cheat_mean7", "cheat_mean28"):
        for des in ("white", "matched", "twolayer"):
            xi, streams, _ = dz.design(des, Dbud)
            y = S.service(kind, d, U + np.rint(xi), np.random.default_rng(4), mU)
            out[f"D={Dbud}|{kind}|{des}|private"] = S.summ(S.private_test(y, C, streams))
        print(Dbud, kind, {des: out[f"D={Dbud}|{kind}|{des}|private"]["median_day"] for des in ("white", "matched", "twolayer")},
              round(time.time() - t0, 1), flush=True)
for des in ("white", "matched", "twolayer"):
    xi, streams, _ = dz.design(des, 0.5)
    y = S.service("cheat_mean28", d, U + np.rint(xi), np.random.default_rng(5), mU, rho2=0.1)
    out[f"D=0.5|cheat_mean28_weak|{des}|private"] = S.summ(S.private_test(y, C, streams))
out["runtime_s"] = round(time.time() - t0, 1)
json.dump(out, open(os.path.join(_OUT, "results_frontier_k120.json"), "w"), indent=1)
for k, v in out.items():
    print(k, v)
