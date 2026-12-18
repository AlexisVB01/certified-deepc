"""Order 3 (poles 1.2, 0.7, 0.4; T = 3). Usage: python order3.py nominal | noise <v> <seed> [q_e]"""
import sys

import cvxpy as cp

from common import ORDER3, C, case, short, save, np, pool, prepare_all, net, predictor_set_of
from certdeepc.deepc import U_fun, V_law, diagnosis, window_fraction, samples
from certdeepc.plant import simulate_certified
from certdeepc.laws import law_of, regions_of
from certdeepc.predictor_set import summary
from certdeepc.verification import Domain, evaluate


def nominal(cfg):
    """Exact data: explicit law and certificate on the whole domain."""
    prepare_all([(cfg, 0.0, None)], [(cfg, 0.0, None, (), s) for s in C.NET_SEEDS])
    cs, law = case(cfg)
    dm, result = Domain(cfg, cs.f, np.zeros((cfg.D, cfg.D)), cs=cs), {"law": diagnosis(cs, law, 2000), "laws": {}}
    X = samples(law, 10000, np.random.default_rng(301))
    with pool() as p:
        for nb in ("DeePC", "s1", "s2", "s3"):
            R = None if nb == "DeePC" else net(cfg, rng_seed=int(nb[1]))
            ev = evaluate(law, regions_of(R, law), dm, p)
            ev["window_fraction"] = window_fraction(law, ev["c_cert"])
            ev["simulation"] = simulate_certified(cfg, X, law_of(R, law), U_fun(law), np.inf)
            result["laws"][nb] = ev
            print(nb, short(ev, ("c", "cells", "fail_without_level", "alpha_origin", "window_fraction")), ev["simulation"], flush=True)
    save("order3_nominal", result)


def pset_samples(law, R, f, P, n=100000):
    """Windows with y at both ends of the predictor set."""
    cfg, T = law["cfg"], law["cfg"].T
    X = samples(law, n, np.random.default_rng(3), 0.3)
    V0, u, s = V_law(X, law), law_of(R, law)(X), np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", X, P, X), 0))
    ok = np.isfinite(V0) & np.isfinite(u)
    X, V0, u, s, G, dV, U_ = X[ok], V0[ok], u[ok], s[ok], [], [], []
    for sg in (-1, 1):
        Xs = np.column_stack([X[:, 1:T], u, X[:, T + 1:], X @ f + sg * s])
        Vs = V_law(Xs, law)
        g = np.isfinite(Vs)
        G.append(Xs[g] ** 2 - X[g] ** 2)
        dV.append(Vs[g] - V0[g])
        U_.append(np.column_stack([V0[g], np.sum(X[g] ** 2, 1)]))
    return np.vstack(G), np.concatenate(dV), np.vstack(U_)


def origin_region(law):
    """Critical region of the explicit law that contains the origin."""
    return law["regions"][int(np.argmin([np.linalg.norm(g["center"]) if np.allclose(g["h"], 0, atol=1e-7) else 1e9 for g in law["regions"]]))]


def design_weights(law, tb, R):
    """Diagonal W (D numbers) by LP on predictor-set samples plus the exact LMI of the origin cell (S-lemma)."""
    cfg, D = law["cfg"], law["cfg"].D
    G, dV, U_ = pset_samples(law, R, tb["f"], tb["P"])
    n2, V0, g0 = U_[:, 1], U_[:, 0], origin_region(law)
    A = cfg.SH + np.outer(np.eye(D)[cfg.IU], g0["Ku"] if R is None else R["a"]) + np.outer(np.eye(D)[cfg.IY], tb["f"])
    wb = float(np.sqrt(np.linalg.eigvalsh(tb["P"]).max()))
    Z, Q, I = np.hstack([A, (np.eye(D)[cfg.IY] * wb)[:, None]]), np.zeros((D + 1, D + 1)), np.zeros((D + 1, D + 1))
    Q[:D, :D], Q[D, D], I[:D, :D] = tb["P"] / wb ** 2, -1.0, np.eye(D)
    rng = np.random.default_rng(0)
    for c_v in (np.inf, 80, 60, 40, 30, 25, 20, 15, 10, 6, 3):
        idx = np.where(V0 <= c_v)[0]
        act, w, tv = rng.choice(idx, min(3000, len(idx)), replace=False), None, -1.0
        W, lam, t = cp.Variable(D, nonneg=True), cp.Variable(nonneg=True), cp.Variable()
        for _ in range(25):
            HW = g0["H"] + cp.diag(W)
            M = Z.T @ HW @ Z - cp.bmat([[HW, np.zeros((D, 1))], [np.zeros((1, D)), np.zeros((1, 1))]]) + lam * Q + t * I
            pr = cp.Problem(cp.Maximize(t), [-(M + M.T) / 2 >> 0, W >= 1e-3, cp.sum(W) <= 50, t <= 1, dV[act] + G[act] @ W <= -t * n2[act]])
            try:
                pr.solve(solver=cp.CLARABEL)
            except cp.error.SolverError:
                break
            if W.value is None:
                w = None
                break
            w, tv = np.asarray(W.value), float(t.value)
            viol = dV[idx] + G[idx] @ w + tv * n2[idx]
            if viol.max() <= 1e-6:
                break
            act = np.unique(np.r_[act, idx[np.argsort(-viol)[:400]]])
        if w is not None and tv > 1e-4:
            return w, tv, c_v
    return None, -1.0, 0.0


def with_noise(cfg, v, seed):
    """Noisy data: V with all bounds, memory weights by LP plus the origin LMI, ellipsoid."""
    sc = {"use_hull": False}
    prepare_all([(cfg, v, seed, sc)], [(cfg, v, seed, (), 1, sc)])
    cs, law = case(cfg, v, seed, use_hull=False)
    tb = predictor_set_of(cfg, v, seed)
    result = {"v": v, "rng_seed": seed, "q_e": cfg.q_e, "predictor_set": summary(tb), "regions": len(law["regions"]), "V_min_gaps": law["V_min_gaps"]}
    with pool() as p:
        for nb in ("DeePC", "s1"):
            R = None if nb == "DeePC" else net(cfg, v, seed, (), 1, use_hull=False)
            w, t, c_v = design_weights(law, tb, R)
            q = {"W": w, "t": t, "c_V_design": c_v}
            if w is not None:
                ev = evaluate(law, regions_of(R, law), Domain(cfg, tb["f"], tb["P"], w, cs=cs), p)
                if ev["c"] > 0:
                    ev["c_cert"] = min(ev["c_cert"], 0.98 * law["V_min_gaps"])
                    ev["window_fraction"] = window_fraction(law, ev["c_cert"], w, 30000)
                q.update(ev)
            result[nb] = q
            print(v, seed, nb, short(q, ("c", "c_cert", "limited_by", "fail_without_level", "window_fraction", "margin_LMI_min", "t")), flush=True)
    save(f"order3_v{v:g}_s{seed}_q{cfg.q_e}", result)


if __name__ == "__main__":
    if sys.argv[1:2] == ["noise"]:
        with_noise(ORDER3(q_e=int(sys.argv[4]) if len(sys.argv) > 4 else 768), float(sys.argv[2]), int(sys.argv[3]))
    else:
        nominal(ORDER3())
