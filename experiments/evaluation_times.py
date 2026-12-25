"""Evaluation of the explicit DeePC law (search over the regions and binary search tree) against the saturated linear law and the 4x4 network: time per step (one thread, same CPU), operations and stored numbers.
Order 2 and order 3 at 0.1 % (realization 401), two inputs and two outputs and quadruple tank at 0.1 % (realization 401).
Usage: python evaluation_times.py [order2] [order3] [two_outputs] [tank]
"""
import os
import sys
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import gc
import time

from common import C, ORDER2, ORDER3, case, save, np, net
from certdeepc import search_tree
from certdeepc.deepc import samples

ROUNDS, N_X = 5, 4000


def pieces(n=20000):
    """Regions, affine pieces and distance to the saturated gain of the region of the origin, for every realization at 0.1 % (order 2 also with exact data)."""
    import four_tanks
    from certdeepc.mimo import two_inputs as t2
    o3, r = {"use_hull": False}, {}
    laws = {"order2|exact": lambda: case(ORDER2(), 0.0, None)[1]}
    laws.update({f"order2|{s}": lambda s=s: case(ORDER2(), 0.004, s)[1] for s in C.REALIZATIONS})
    laws.update({f"order3|{s}": lambda s=s: case(ORDER3(), 0.005, s, **o3)[1] for s in (401, 402, 403)})
    laws.update({f"two_outputs|{s}": lambda s=s: t2.case2(0.1, s)[1] for s in (401, 402, 403)})
    laws.update({f"tank|{s}": lambda s=s: four_tanks.case("P-", 0.1, s)[1] for s in (401, 402, 403)})
    for k, f in laws.items():
        law = f()
        cap, X = law["cfg"].cap, samples(law, n, np.random.default_rng(31))
        gains, which = search_tree.affine_pieces(law)
        i0 = next(i for i, g in enumerate(law["regions"]) if len(g["F"]) == 0 or (g["b"] >= -1e-9).all())
        K0 = gains[which[i0]][:, :-1]
        u = np.full((len(X), len(K0)), np.nan)
        for g, q in zip(law["regions"], which):
            I = (X @ g["F"].T <= g["b"] + 1e-8).all(1) & np.isnan(u[:, 0])
            u[I] = X[I] @ gains[q][:, :-1].T + gains[q][:, -1]
        r[k] = {"regions": len(law["regions"]), "affine_pieces": len(gains), "against_saturated_gain_at_origin": float(np.abs(np.clip(X @ K0.T, -cap, cap) - u).max())}
        print(k, r[k], flush=True)
    return r


def problem(which):
    """(law, {name: network}) of one example."""
    if which == "two_outputs":
        from certdeepc.mimo import two_inputs as t2
        _, law, _ = t2.case2(0.1, 401)
        return law, {"sat_linear": t2.net2((401, "linear", (), 1)), "4x4": t2.net2((401, "4x4", (4, 4), 1))}
    if which == "tank":
        import four_tanks
        return four_tanks.case("P-", 0.1, 401)[1], {"sat_linear": four_tanks.net("P-", 401, "linear"), "4x4": four_tanks.net("P-", 401, "4x4")}
    cfg, v, o = (ORDER2(), 0.004, {}) if which == "order2" else (ORDER3(), 0.005, {"use_hull": False})
    _, law = case(cfg, v, 401, **o)
    return law, {"sat_linear": net(cfg, v, 401, (), 1, **o), "4x4": net(cfg, v, 401, (4, 4), 1, **o)}


def network(R, m, D, cap):
    """Function x -> u (m,) of a network and its operation count."""
    a, w, c, L = np.reshape(R["a"], (m, D)), np.reshape(R["w"], (m, -1)), np.reshape(R["c"], m), R["layers"]
    if not L:
        return (lambda x: np.minimum(np.maximum(a @ x, -cap), cap)), 2 * a.size + 2 * m, a.size + 1
    (W1, b1), (W2, b2) = L
    f = lambda x: np.minimum(np.maximum(a @ x + w @ np.maximum(W2 @ np.maximum(W1 @ x + b1, 0.0) + b2, 0.0) + c, -cap), cap)
    ops = 2 * (a.size + w.size + W1.size + W2.size) + len(b1) + len(b2) + 3 * m
    return f, ops, a.size + w.size + W1.size + W2.size + len(b1) + len(b2) + m + 1


def explicit(law):
    """Evaluators of the explicit law: {name: (function, operations at the sampled windows, numbers)}; regions with their own facets, first match."""
    regs, D, m = law["regions"], law["cfg"].D, np.atleast_2d(law["regions"][0]["Ku"]).shape[0]
    F, b = [g["F"] for g in regs], [g["b"] + 1e-8 for g in regs]
    nf = np.array([len(x) for x in F])
    Fs, bs, K, k = np.vstack(F), np.concatenate(b), np.array([np.atleast_2d(g["Ku"]) for g in regs]), np.array([np.atleast_1d(g["ku"]) for g in regs])
    ini = np.r_[0, np.cumsum(nf)[:-1]]
    assert nf.min() > 0
    T = search_tree.build(law)

    def one_product(x):
        i = int(np.argmax(np.logical_and.reduceat(Fs @ x <= bs, ini)))
        return K[i] @ x + k[i]

    def sequential(x):
        for i in range(len(F)):
            if (F[i] @ x <= b[i]).all():
                return K[i] @ x + k[i]

    def ops_seq(X):
        """Facet tests of the search that stops at the first violated facet of a region and at the first region that contains the window."""
        n = np.zeros(len(X))
        todo = np.ones(len(X), bool)
        for i in range(len(F)):
            v = X @ F[i].T > b[i]
            first = np.where(v.any(1), v.argmax(1) + 1, nf[i])
            n += todo * first
            todo &= v.any(1)
        return n
    num = int(Fs.size + len(bs) + K.size + k.size)
    return T, m, {"region_search_one_product": (one_product, lambda X: np.full(len(X), nf.sum()), num), "region_search_sequential": (sequential, ops_seq, num),
                  "binary_tree": (lambda x: search_tree.evaluate(T, x)[0], lambda X: np.array([search_tree.evaluate(T, x)[1] for x in X]), search_tree.numbers(T))}


def measure(which):
    """Times, operations and numbers of every law of one example."""
    law, nets = problem(which)
    cfg, D = law["cfg"], law["cfg"].D
    X = samples(law, N_X, np.random.default_rng(29))
    t0 = time.time()
    T, m, laws = explicit(law)
    row = {"window_dimension": D, "inputs": m, "regions": len(law["regions"]), "different_affine_laws": len(T["K"]), "tree": {"nodes": len(T["d"]), "leaves": T["leaves"], "depth": T["depth"], "mean_depth": T["mean_depth"], "build_s": round(time.time() - t0, 1)}}
    f0 = laws["region_search_one_product"][0]
    row["tree_against_search"] = float(max(np.abs(laws["binary_tree"][0](x) - f0(x)).max() for x in X))
    fs = {}
    for nb, (f, ops, num) in laws.items():
        n = ops(X)
        fs[nb] = f
        row[nb] = {"operations_mean": float(2 * D * n.mean() + 2 * D * m), "operations_max": float(2 * D * n.max() + 2 * D * m), "numbers": num}
    for nb, R in nets.items():
        f, ops, num = network(R, m, D, cfg.cap)
        fs[nb], row[nb] = f, {"operations_mean": ops, "operations_max": ops, "numbers": num}
    ts = {nb: np.empty((ROUNDS, len(X))) for nb in fs}
    for f in fs.values():
        for x in X[:500]:
            f(x)
    gc.collect()
    gc.disable()
    for j in range(ROUNDS):                                         # the laws alternate, so that a slow moment of the machine affects all of them
        for nb, f in fs.items():
            for i, x in enumerate(X):
                t = time.perf_counter_ns()
                f(x)
                ts[nb][j, i] = time.perf_counter_ns() - t
    gc.enable()
    for nb, t in ts.items():
        row[nb].update({"median_us": float(np.median(t) / 1e3), "mean_us": float(t.mean() / 1e3), "p99_us": float(np.percentile(t, 99) / 1e3)})
        print(which, nb, {k: round(v, 1) for k, v in row[nb].items()}, flush=True)
    print({k: v for k, v in row.items() if not isinstance(v, dict) or k == "tree"}, flush=True)
    return row


if __name__ == "__main__":
    result = {q: measure(q) for q in (sys.argv[1:] or ["order2", "order3", "two_outputs", "tank"])}
    if not sys.argv[1:]:
        result["pieces"] = pieces()
    save("evaluation_times", result)
