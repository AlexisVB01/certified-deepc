"""Size of the explicit DeePC law against networks as a function of N (no certificate; exact data, or 0.1 % noise and realization 401 with CERTDEEPC_NOISE=1).
Usage: python law_size.py laws | nets | times [cases]
"""
import os
import sys

if sys.argv[1:2] == ["times"]:
    for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[_v] = "1"
import gc
import time

from common import C, ORDER2, ORDER3, case, save, np, pool, prepare_all, net
from certdeepc.deepc import diagnosis, samples, u_law
from certdeepc.laws import max_error, numbers, regions, u_net

ARCH, LIM = ((2, 2), (4, 4), (8, 8)), 14400
NOISE = os.environ.get("CERTDEEPC_NOISE", "0") == "1"
SUF = "_noise" if NOISE else ""
CASES = [(2, 5), (2, 10), (2, 20), (2, 30), (3, 5), (3, 7), (3, 10), (3, 20), (3, 30)]


def config(order, N):
    """Configuration of an order and horizon N."""
    c = ORDER2() if order == 2 else ORDER3()
    return c.updated(N=N, samples=18 if N <= 10 else c.T + N + 6)


def dat(order):
    """Data seed and noise of an order."""
    return ((0.004 if order == 2 else 0.005), 401) if NOISE else (0.0, None)


def opt(order, N):
    """Explicit-law options (order 2 with N = 30 and noise uses facets and Farkas certificates)."""
    return {"use_hull": order == 2 and not (NOISE and N == 30)}


def coef(law):
    """Numbers of the explicit law: own facets (D + 1 per row) and gain (D + 1) of every region."""
    D = law["cfg"].D
    return int(sum(g["F"].shape[0] * (D + 1) + D + 1 for g in law["regions"]))


def flops_law(law):
    """Products and sums of a full sequential region search plus the gain."""
    D = law["cfg"].D
    return int(2 * D * sum(g["F"].shape[0] for g in law["regions"]) + 2 * D)


def flops_net(R, D):
    """Products and sums of a network evaluation."""
    return int(sum(2 * W.size for W, _ in R["layers"]) + 2 * R["w"].size + 2 * D + 1)


def t_law(a):
    """Worker: explicit law of one case."""
    order, N = a
    cfg = config(order, N)
    try:
        cs, law = case(cfg, *dat(order), None, limit=LIM, **opt(order, N))
        d = diagnosis(cs, law, 2000)
        return a, {"complete": bool(law["complete"]), "regions": len(law["regions"]), "without_region_sets_active": law["without_region"], "numbers": coef(law), "facets": int(sum(g["F"].shape[0] for g in law["regions"])),
                   "flops": flops_law(law), "time_enumeration_s": law["time_s"], "gaps": law.get("gaps"), "diag": d}
    except Exception as e:
        return a, {"error": f"{type(e).__name__}: {str(e)[:200]}"}


def laws(sel):
    """Explicit laws for the selected (order, N) cases."""
    result = {}
    with pool() as p:
        for a, r in p.imap_unordered(t_law, sel, chunksize=1):
            result[f"{a[0]}|{a[1]}"] = r
            print(a, r, flush=True)
    save("size_laws" + SUF + ("" if len(sel) == len(CASES) else "_" + "_".join(f"{o}n{n}" for o, n in sel)), result)


def nets(sel):
    """Networks for the selected cases and their region counts."""
    result = {}
    prepare_all([], [(config(o, n), *dat(o), q, r, opt(o, n)) for o, n in sel for q in ARCH for r in C.NET_SEEDS], C.PROCESSES)
    with pool() as p:
        for o, n in sel:
            cfg = config(o, n)
            _, law = case(cfg, *dat(o), None, limit=LIM, **opt(o, n))
            X = samples(law, 100000, np.random.default_rng(23), 0.2)
            u = u_law(X, law)
            for q in ARCH:
                for r in C.NET_SEEDS:
                    R = net(cfg, *dat(o), q, r, **opt(o, n))
                    regs = regions(R, cfg)
                    e = {"numbers": numbers(R), "regions_net": len(regs), "flops": flops_net(R, cfg.D), "loss_val": R["loss_val"], "error_sampled": float(np.nanmax(np.abs(u_net(R, X, cfg.cap) - u)))}
                    e["pairs"] = len(regs) * len(law["regions"])
                    e["error_max"] = max_error(p, regs, law) if e["pairs"] <= 1_500_000 else None
                    result[f"{o}|{n}|{'x'.join(map(str, q))}|{r}"] = e
                    print(o, n, q, r, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in e.items()}, flush=True)
    save("size_nets" + SUF + ("" if len(sel) == len(CASES) else "_" + "_".join(f"{o}n{n}" for o, n in sel)), result)


def times(sel):
    """Evaluation time per step (one thread): region search against the network; median and mean over 5000 windows, 5 rounds."""
    result = {}
    for o, n in sel:
        cfg = config(o, n)
        _, law = case(cfg, *dat(o), None, limit=LIM, **opt(o, n))
        X = samples(law, 5000, np.random.default_rng(29))
        Fs = np.vstack([g["F"] for g in law["regions"]])
        bs = np.concatenate([g["b"] for g in law["regions"]]) + 1e-8
        nf = np.array([len(g["F"]) for g in law["regions"]])
        ini, updated = np.r_[0, np.cumsum(nf)[:-1]], nf > 0
        ini, K, k0 = ini[updated], np.array([g["Ku"] for g in law["regions"]])[updated], np.array([g["ku"] for g in law["regions"]])[updated]

        def law_f(x):
            i = int(np.argmax(np.logical_and.reduceat(Fs @ x <= bs, ini)))
            return K[i] @ x + k0[i]

        fs = {"law": (lambda x: float(K[0] @ x + k0[0])) if len(ini) == 0 else law_f}
        for q in ARCH:
            R, cap = net(cfg, *dat(o), q, 1, **opt(o, n)), cfg.cap
            (W1, b1), (W2, b2) = R["layers"]

            def f(x, W1=W1, b1=b1, W2=W2, b2=b2, w=R["w"], c=R["c"], a=R["a"], cap=cap):
                u = a @ x + w @ np.maximum(W2 @ np.maximum(W1 @ x + b1, 0.0) + b2, 0.0) + c
                return cap if u > cap else -cap if u < -cap else u
            fs["x".join(map(str, q))] = f
        row = {}
        u0 = u_law(X, law)
        row["law_matches"] = float(np.nanmax(np.abs(np.array([law_f(x) for x in X[:2000]]) - u0[:2000])))
        for label, f in fs.items():
            for x in X[:500]:
                f(x)
            ts = np.empty((5, len(X)))
            gc.collect()
            gc.disable()
            for j in range(5):
                for i, x in enumerate(X):
                    t0 = time.perf_counter_ns()
                    f(x)
                    ts[j, i] = time.perf_counter_ns() - t0
            gc.enable()
            row[label] = {"median_us": float(np.median(ts) / 1e3), "mean_us": float(ts.mean() / 1e3), "p99_us": float(np.percentile(ts, 99) / 1e3)}
        result[f"{o}|{n}"] = row
        print(o, n, row, flush=True)
    save("size_times" + SUF, result)


if __name__ == "__main__":
    sel = [tuple(int(y) for y in x.split("n")) for x in sys.argv[2:]] or CASES
    {"laws": laws, "nets": nets, "times": times}[sys.argv[1]](sel)
