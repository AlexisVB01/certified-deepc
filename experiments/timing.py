"""Online cost per step (one thread): DeePC (QP, Clarabel 1e-9) against the saturated linear law and the 4x4 network, in closed loop with the plant.
Usage: python timing.py
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import gc
import time

import clarabel

from common import ORDER2, case, save, np, prepare_all, net
from certdeepc.deepc import samples
from certdeepc.optim import AJQ

if __name__ == "__main__":
    cfg = ORDER2()
    prepare_all([(cfg, cfg.v, 401)], [(cfg, cfg.v, 401, (), 1), (cfg, cfg.v, 401, (4, 4), 1)])
    cs, law = case(cfg, cfg.v, 401)
    k, R, cap, T = net(cfg, cfg.v, 401, (), 1)["a"], net(cfg, cfg.v, 401, (4, 4), 1), cfg.cap, cfg.T
    (W1, b1), (W2, b2) = R["layers"]
    Hc, Ac, F, Ax, b, w3, c3, a3 = cs.Hc, cs.Ac, cs.F, cs.Ax, cs.b, R["w"], R["c"], R["a"]
    UM, UN, cone, aj_def = (cs.U0 @ cs.M).ravel(), (cs.U0 @ cs.N).ravel(), [clarabel.NonnegativeConeT(len(cs.b))], clarabel.DefaultSettings()
    aj_def.verbose = False
    clip = lambda u: cap if u > cap else -cap if u < -cap else u
    laws = {"DeePC_QP_tol1e-9": lambda x: float(UM @ x + UN @ np.array(clarabel.DefaultSolver(Hc, F @ x, Ac, b - Ax @ x, cone, AJQ).solve().x)),
             "DeePC_QP_tol_default": lambda x: float(UM @ x + UN @ np.array(clarabel.DefaultSolver(Hc, F @ x, Ac, b - Ax @ x, cone, aj_def).solve().x)),
             "sat_linear": lambda x: clip(k @ x), "4x4": lambda x: clip(a3 @ x + w3 @ np.maximum(W2 @ np.maximum(W1 @ x + b1, 0.0) + b2, 0.0) + c3)}
    X0 = samples(law, 4000, np.random.default_rng(17))[::20][:200] * 0.8
    result = {}
    for label, f in laws.items():
        for x in X0[:100]:
            f(x)
        ts, i = np.empty(len(X0) * 50), 0
        gc.collect()
        gc.disable()
        for x in X0:
            x, xs = x.copy(), cfg.S_x @ x
            for _ in range(50):
                t0 = time.perf_counter_ns()
                u = f(x)
                ts[i] = time.perf_counter_ns() - t0
                i += 1
                y = float(xs[0])
                xs = cfg.A @ xs + cfg.B[:, 0] * u
                x = np.r_[x[1:T], u, x[T + 1:], y]
        gc.enable()
        result[label] = {"mean_us": float(ts.mean() / 1e3), "median_us": float(np.median(ts) / 1e3), "p99_us": float(np.percentile(ts, 99) / 1e3), "max_us": float(ts.max() / 1e3)}
        print(label, result[label], flush=True)
    import platform
    import sys
    try:
        import winreg
        cpu = winreg.QueryValueEx(winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"), "ProcessorNameString")[0].strip()
    except Exception:
        cpu = platform.processor()
    result["environment"] = {"cpu": cpu, "cores": os.cpu_count(), "system": platform.platform(), "python": sys.version.split()[0], "numpy": np.__version__, "clarabel": clarabel.__version__, "threads": 1, "realization": 401}
    save("cost", result)
