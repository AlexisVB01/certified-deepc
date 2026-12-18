"""Closed-loop cost on the true plant: excess cost of the saturated linear law and networks against the explicit DeePC law from the same windows.
Usage: python closed_loop_cost.py
"""
from common import C, ORDER2, case, save, np, prepare_all, net
from certdeepc.deepc import samples
from certdeepc.plant import step_windows
from certdeepc.laws import law_of
from law_sweep import config

LAWS = [(n, q, r) for n, q in (("linear", ()), ("2x2", (2, 2)), ("4x4", (4, 4)), ("8x8", (8, 8))) for r in C.NET_SEEDS]


def cost(cfg, law, R, X, steps=120):
    """Accumulated cost Q y^2 + R u^2, windows with undefined law, constraint violations and final norm."""
    pol, x = law_of(R, law), X @ cfg.S_x.T
    J, nd, vi = np.zeros(len(X)), np.zeros(len(X), bool), np.zeros(len(X), bool)
    for _ in range(steps):
        u = pol(X)
        nd |= np.isnan(u)
        u = np.nan_to_num(u)
        x, X, y = step_windows(cfg, x, X, u)
        vi |= np.abs(y) > cfg.y_max + 1e-9
        J += cfg.Q * y ** 2 + cfg.R * u ** 2
    return J, nd, vi, np.linalg.norm(X, axis=1) > 1e-3


def measure(cfg, v, s, n=10000):
    """Cost of every law for one case."""
    cs, law = case(cfg, v, s)
    X = samples(law, n, np.random.default_rng(77))
    J0, nd, vi0, nc0 = cost(cfg, law, None, X.copy())
    result = {"windows": n, "DeePC_undefined": int(nd.sum()), "DeePC_not_converged": int(nc0.sum()), "DeePC_violates_y": int(vi0.sum()), "laws": {}}
    for nb, q, r in LAWS:
        J, _, vi, nc = cost(cfg, law, net(cfg, v, s, q, r), X.copy())
        g = ~nd & ~nc0 & ~nc & (J0 > 1e-3)
        z = J[g] / J0[g] - 1
        result["laws"][f"{nb}|{r}"] = {"windows_used": int(g.sum()), "not_converged": int(nc.sum()), "violates_y": int(vi.sum()), "overcost_total": float(J[g].sum() / J0[g].sum() - 1), "mean": float(z.mean()), "median": float(np.median(z)), "p95": float(np.quantile(z, 0.95)), "max": float(z.max())}
    return result


if __name__ == "__main__":
    c9, o2 = config(1.6, 0.4), ORDER2()
    tasks = [(o2, 0.004, s) for s in C.REALIZATIONS] + [(c9, 0.0, None)]
    prepare_all(tasks, [(c, v, s, q, r) for c, v, s in tasks for _, q, r in LAWS], 5)
    result = {}
    for c, v, s in tasks:
        k = "case9" if s is None else f"noise|{s}"
        result[k] = e = measure(c, v, s)
        print(k, {q: x for q, x in e.items() if q != "laws"}, flush=True)
        for nb, x in e["laws"].items():
            print("  ", nb, x["not_converged"], x["violates_y"], {q: f"{100 * x[q]:.3f} %" for q in ("overcost_total", "mean", "median", "p95", "max")}, flush=True)
    save("cost_loop", result)
