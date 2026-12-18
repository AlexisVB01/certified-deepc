"""Two outputs, m = 1: three realizations x {DeePC, saturated linear law, 4x4 network} (3 seeds), full W with ellipsoids.
Usage: python mimo_laws.py base        (0.1 %: certificate, sampling check, true plant)
       python mimo_laws.py ceiling <pct ...>   (noise grid; networks fixed at 0.1 %; DeePC, predictor set and W recomputed)
"""
import json
import multiprocessing as mp
import os
import sys
import time

from mimo_minimal import CACHE, case
from certdeepc.mimo.core import LAWS, RECOMPUTE
from certdeepc.mimo.core import RES, ConfigM, np, rank_test, experiments, noise
from certdeepc.deepc import U_fun, samples, weight
from certdeepc.laws import from_json, train, law_of, regions_of, t_error
from certdeepc.mimo.ellipsoids import DomainE, design_W, evaluate, fraction, task
from certdeepc.verification import light

REAL = (401, 402, 403)
NETS = [("linear", (), r) for r in (1, 2, 3)] + [("4x4", (4, 4), r) for r in (1, 2, 3)]
GRID = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.2, 1.35)


def j(o):
    """JSON-serializable copy."""
    return o.tolist() if hasattr(o, "tolist") else str(o)


def save(name, d):
    """Write results/two_outputs/<name>.json without overwriting."""
    os.makedirs(RES, exist_ok=True)
    k, file_path = 1, os.path.join(RES, name + ".json")
    while os.path.exists(file_path):
        k += 1
        file_path = os.path.join(RES, f"{name}_{k}.json")
    with open(file_path, "x", encoding="utf-8") as f:
        json.dump(d, f, indent=1, default=j)
    print("saved", os.path.basename(file_path), flush=True)


def k_origin(R):
    """Gain of the network on the origin region."""
    A, h = np.eye(len(R["a"])), np.zeros(len(R["a"]))
    for W, b in R["layers"]:
        z = W @ h + b
        A, h = (z > 0)[:, None] * (W @ A), np.maximum(z, 0)
    return np.asarray(R["a"]) + (R["w"] @ A if R["layers"] else 0.0)


def net(a):
    """Network of one realization (cached)."""
    s, nb, widths, r = a
    file_path = os.path.join(LAWS[0], f"net_s{s}_{nb}_r{r}.json")
    if RECOMPUTE or not os.path.exists(file_path):
        os.makedirs(CACHE, exist_ok=True)
        file_path = os.path.join(CACHE, f"net_s{s}_{nb}_r{r}.json")
    if not os.path.exists(file_path):
        cs, law, _ = case(ConfigM(), s, None)
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(train(cs, law, widths, r), f, default=j)
    with open(file_path, encoding="utf-8") as f:
        R = from_json(json.load(f))
    return {**R, "k0": k_origin(R)}


def samples_Sc(law, c, w, n):
    """n windows in S_c = {U <= c}."""
    out, k = [], 0
    while sum(len(q) for q in out) < n and k < 40:
        Z = samples(law, 40000, np.random.default_rng(300 + k), 0.1)
        out.append(Z[U_fun(law, w)(Z) <= c])
        k += 1
    return np.vstack(out)[:n]


def true_plant(cfg, law, R, w, c, n=10000, steps=50):
    """True plant from S_c: increases of U, exits from {U <= c}, constraint violations, non-convergence."""
    X, U, pi = samples_Sc(law, c, w, n), U_fun(law, w), law_of(R, law)
    x, U0 = X @ cfg.S_x.T, U(X)
    increases, exits, violates, nodef = np.zeros(len(X), bool), np.zeros(len(X), bool), np.zeros(len(X), bool), 0
    for _ in range(steps):
        u = np.asarray(pi(X)).reshape(len(X), cfg.m)
        nodef += int(np.isnan(u).sum())
        u = np.nan_to_num(u)
        y = x @ cfg.C.T
        x, X = x @ cfg.A.T + u @ cfg.B.T, X @ cfg.SH.T + u @ cfg.EU.T + y @ cfg.EY.T
        U1 = U(X)
        increases |= ~(U1 <= U0 + 1e-12)
        exits |= ~(U1 <= c + 1e-9)
        violates |= np.any(np.abs(y) > np.array(cfg.yb) + 1e-9, axis=1) | np.any(np.abs(u) > np.array(cfg.ub) + 1e-9, axis=1)
        U0 = U1
    return {"trajectories": len(X), "U_no_decrease": int(increases.sum()), "exit": int(exits.sum()), "violate": int(violates.sum()), "law_undefined": nodef, "no_converge_1e-4": int(np.sum(np.linalg.norm(X, axis=1) > 1e-4))}


def control(cs, law, set_kind, R, w, c, n=400000, n_qp=5000):
    """Pairs (xi, F) with xi in S_c and F_i on the boundary of E_i (half at the worst corner of the output box): (Y), (I), U decreasing; n_qp pairs with V from the QP."""
    cfg, rng, pi = cs.cfg, np.random.default_rng(11), law_of(R, law)
    X = samples_Sc(law, c, w, 100000)
    X = X[rng.integers(0, len(X), n)]
    f, r = np.array([q["f"] for q in set_kind]), np.column_stack([np.sqrt(np.einsum("ij,jk,ik->i", X, q["P"], X)) for q in set_kind])
    s = np.where(rng.uniform(size=(n, 1)) < 0.5, np.sign(rng.standard_normal((n, cfg.p))), rng.uniform(-1, 1, (n, cfg.p)))
    y, u = X @ f.T + s * r, np.asarray(pi(X)).reshape(n, cfg.m)
    Xs, U = X @ cfg.SH.T + u @ cfg.EU.T + y @ cfg.EY.T, U_fun(law, w)
    U0, U1 = U(X), U(Xs)
    DW, qp_failures, without_qp = weight(cfg, w), 0, 0
    for x, xs in zip(X[:n_qp], Xs[:n_qp]):
        a, b = cs.qp(x), cs.qp(xs)
        if a is None or b is None:
            without_qp += 1
            continue
        qp_failures += int(b[1] + xs @ DW @ xs > a[1] + x @ DW @ x - 1e-9)
    return {"pairs": n, "Y": int(np.sum(np.any(np.abs(y) > np.array(cfg.yb) + 1e-9, axis=1))), "outside_of_X": int(np.sum(~np.isfinite(U1))), "U_no_decrease": int(np.sum(U1 >= U0)), "max_dU_over_xi2": float(np.max((U1 - U0) / np.sum(X ** 2, 1))),
            "pairs_qp": n_qp, "qp_without_solve": without_qp, "qp_U_no_decrease": qp_failures}


def coverage(law, regs, set_kind, R, w, dm, pool, n=200000):
    """Every sampled transition (law region, region i, next region j) must be in the list of cells."""
    cfg, lg = law["cfg"], light(law)
    rs = pool.map(task, [(k, g, i, lg, dm) for k, g in enumerate(regs) for i in range(len(lg["regions"]))], chunksize=1)
    has = {(c["i"], c["j"]) for r in rs for c in r["cell_list"]}
    X, rng = samples(law, n, np.random.default_rng(21), 0.1), np.random.default_rng(22)
    f, r = np.array([q["f"] for q in set_kind]), np.column_stack([np.sqrt(np.einsum("ij,jk,ik->i", X, q["P"], X)) for q in set_kind])
    u = np.asarray(law_of(R, law)(X)).reshape(n, cfg.m)
    Xs = X @ cfg.SH.T + u @ cfg.EU.T + (X @ f.T + rng.uniform(-1, 1, (n, cfg.p)) * r) @ cfg.EY.T

    def where_idx(Z):
        q = np.full(len(Z), -1)
        for k, g in enumerate(law["regions"]):
            q[(q < 0) & np.all(Z @ g["Fall"].T <= g["ball"] - 1e-7, axis=1)] = k
        return q
    a, b = where_idx(X), where_idx(Xs)
    ok = (a >= 0) & (b >= 0)
    vis = set(zip(a[ok].tolist(), b[ok].tolist()))
    return {"transitions_seen": len(vis), "pairs_in_cells": len(has), "no_covered": len(vis - has)}


def certified(cs, law, set_kind, R, pool, n=60000):
    """Certificate, checks and true plant of one law."""
    cfg, t0 = cs.cfg, time.time()
    W, t, cv = design_W(law, set_kind, R, n=n)
    if W is None:
        return None, {"c": 0.0, "fraction": 0.0, "limited_by": "without W"}, None, None
    regs, dm = regions_of(R, law), DomainE(cfg, set_kind, W, cs)
    e = evaluate(law, regs, dm, pool)
    e.update({"W": W, "t": t, "time_W_s": round(time.time() - t0 - e["time_s"], 1), "eigval_min_W": float(np.linalg.eigvalsh(W).min())})
    e["fraction"], e["error_typical"] = fraction(law, e["c_cert"], W) if e["c"] > 0 else (0.0, 0.0)
    return W, e, regs, dm


def base():
    """All laws at 0.1 % noise."""
    cfg, result = ConfigM(), {}
    with mp.Pool(10) as p:
        for s in REAL:
            case(cfg, s, p)
        nets = dict(zip([(s, nb, r) for s in REAL for nb, _, r in NETS], p.map(net, [(s, nb, q, r) for s in REAL for nb, q, r in NETS], chunksize=1)))
        for s in REAL:
            cs, law, set_kind = case(cfg, s, p)
            result[f"data|{s}"] = {"regions_V": len(law["regions"]), "facets_X": len(law["hk"]), "gaps": law["gaps"], "time_law_s": law["time_s"], "outputs": [{k: v for k, v in q.items() if k not in ("V",)} for q in set_kind], "vertices_product": int(np.prod([q["vertices"] for q in set_kind]))}
            print(s, result[f"data|{s}"]["regions_V"], [q["vertices"] for q in set_kind], result[f"data|{s}"]["vertices_product"], flush=True)
            for nb, r, R in [("DeePC", 0, None)] + [(nb, r, nets[s, nb, r]) for nb, _, r in NETS]:
                W, e, regs, dm = certified(cs, law, set_kind, R, p)
                if e["c"] > 0:
                    e["coverage"] = coverage(law, regs, set_kind, R, W, dm, p)
                    e["control"] = control(cs, law, set_kind, R, W, e["c_cert"])
                    e["true_plant"] = true_plant(cfg, law, R, W, e["c_cert"])
                    if R is not None:
                        e["error_max_domain_eps"] = max(p.map(t_error, [(g, q, cfg) for g in regs for q in law["regions"]], chunksize=20)) / cfg.eps
                result[f"{s}|{nb}|{r}"] = e
                print(s, nb, r, {k: e.get(k) for k in ("law_regions", "cells", "cells_with_products", "fail_without_level", "c", "limited_by", "fraction", "margin_min", "eigval_min_W", "time_W_s", "time_s", "coverage", "control", "true_plant", "error_max_domain_eps")}, flush=True)
    save("m3_base", result)


def t_case(a):
    """Worker: one case of the ceiling grid."""
    cfg, s = a
    from multiprocessing.pool import ThreadPool
    with ThreadPool(1) as q:
        case(cfg, s, q)
    return cfg.vb[0] / cfg.yb[0] * 100, s


def ceiling(levels=()):
    """Certified fraction on a grid of noise levels."""
    b, result = ConfigM(), {}
    cfgs = {v: b.updated(vb=tuple(v / 100 * y for y in b.yb)) for v in levels or GRID}
    U, Y = experiments(b)
    with mp.Pool(8) as p:
        for r in p.imap_unordered(t_case, [(c, s) for c in cfgs.values() for s in REAL], chunksize=1):
            print("case", r, flush=True)
        for v, cfg in cfgs.items():
            for s in REAL:
                cs, law, set_kind = case(cfg, s, p)
                T = rank_test(cfg, U, noise(cfg, Y, s))[0]
                x = {"T_estimated": T, "rank": cs.rank, "regions_V": len(law["regions"]), "bounded": all(q["bounded"] for q in set_kind), "f0_inside": [q.get("f0_inside") for q in set_kind], "vertices": [q.get("vertices") for q in set_kind], "gaps": law["gaps"]}
                for nb, r in (("DeePC", 0), ("linear", 1), ("4x4", 1)):
                    R = None if r == 0 else net((s, nb, None, r))
                    if not x["bounded"]:
                        continue
                    W, e, _, _ = certified(cs, law, set_kind, R, p)
                    x[nb] = {k: e.get(k) for k in ("c", "c_cert", "limited_by", "fraction", "cells", "fail_without_level", "fail_saturated", "time_s", "eigval_min_W", "W")}
                    if e["c"] > 0:
                        x[nb]["true_plant"] = true_plant(cfg, law, R, W, e["c_cert"])
                result[f"{v}|{s}"] = x
                print(v, s, {k: x[k] for k in ("T_estimated", "rank", "regions_V", "f0_inside")}, {k: (round(x[k]["fraction"], 3), x[k]["limited_by"], x[k].get("true_plant", {}).get("violate"), x[k].get("true_plant", {}).get("U_no_decrease")) for k in ("DeePC", "linear", "4x4") if k in x}, flush=True)
    save("_".join(["m3_ceiling", *map(str, levels)]), result)


if __name__ == "__main__":
    base() if sys.argv[1] == "base" else ceiling([float(v) for v in sys.argv[2:]])
