"""Quadruple-tank process of Johansson (2000), two inputs and two outputs: explicit DeePC law, saturated linear law and 4x4 network certified from noisy data of the linearized model, and simulated on the nonlinear one.
The model, its operating points and the bounds are those of quadruple_tank.py. Units of the certificate: u in 0.5 V and y in 2.5 V (5 cm of level), so both boxes are +-1; levels in 5 cm.
Data as in the example with two inputs of mimo_two_inputs.py (experiments, samples, noise, weights and margins; the initial states cover the same part of the output range).
Usage: python four_tanks.py law <point> <pct> <seed>            explicit law and predictor sets, stored in the local cache
       python four_tanks.py base <point> <pct> [seeds]          certificates with U = V + xi'W xi and checks; the network only at the minimum-phase point with 0.1 % noise
       python four_tanks.py pwq <point> <pct> <limit in s> [seeds]   synthesized piecewise-quadratic function
       python four_tanks.py nonlinear <point> <pct> [seeds]     closed loop on the nonlinear plant from windows of the certified sets
       python four_tanks.py rank <point>                        largest noise at which the rank test returns T = 2
"""
import json
import multiprocessing as mp
import os
import sys
import time

import mimo_laws as m3
import quadruple_tank as qt
from certdeepc.deepc import U_fun, explicit_law
from certdeepc.mimo import two_inputs as t2
from certdeepc.mimo.core import CACHE, LAWS, RECOMPUTE, RES, ConfigM, experiments, noise, np, predictor_set, rank_test
from certdeepc.mimo.ellipsoids import DomainE, design_W, evaluate, fraction, pieces
from certdeepc.storage import load_case, proposals, save_case

m3.law_of = t2.pi_of
TS, HORIZON = float(os.environ.get("CERTDEEPC_TANKS_TS", "30")), int(os.environ.get("CERTDEEPC_TANKS_N", "10"))     # sampling period (s) and horizon N of DeePC
U_SCALE, H_SCALE = 0.5, 5.0                                       # V, cm; y = kc dh, so that y / (kc H_SCALE) = dh / H_SCALE
SEEDS = (401, 402, 403)
LAWS_T = ("DeePC", "linear")
WIDTHS = {"linear": (), "4x4": (4, 4)}                             # hidden layers of the trained laws


def config(point="P-", pct=0.1, Ts=TS, **kw):
    """Linearized model in scaled units with noise pct % of each output bound."""
    A, B, C, _, _ = qt.continuous(qt.OP[point])
    Ad, Bd = qt.zoh(A, B, Ts)
    return ConfigM(A=Ad, B=Bd * U_SCALE / H_SCALE, C=C / qt.GEOM["kc"], ub=(1.0, 1.0), yb=(1.0, 1.0), vb=(pct / 100,) * 2, amp_x0=0.125, N=HORIZON).updated(**kw)


def name(point, pct, s):
    """File name of a case."""
    return f"tanks_{'minus' if point == 'P-' else 'plus'}_Ts{TS:g}_N{HORIZON}_v{pct:g}_s{s}"


def case(point, pct, s, pool=None):
    """(case, law, predictor sets) of one realization, stored or computed."""
    key, cfg = name(point, pct, s), config(point, pct)
    for d in ((CACHE,) if RECOMPUTE else LAWS + (CACHE,)):
        p = os.path.join(d, key + ".npz")
        if os.path.exists(p):
            return load_case(p, cfg, lambda U, Y, v, rel: t2.CaseM2(cfg, U, Y))
    U, Y = experiments(cfg)
    Yn = noise(cfg, Y, s)
    cs = t2.CaseM2(cfg, U, Yn)
    r = (cs, explicit_law(cs, vertices=False), predictor_set(cfg, U, Yn, pool or t2_serial()))
    save_case(os.path.join(CACHE, key + ".npz"), U, Yn, float(np.mean(cfg.vb)), 0.0, r[1], r[2])
    return r


class t2_serial:
    """Pool interface in the same process."""

    def map(self, f, x, chunksize=1):
        """[f(a) for a in x]."""
        return [f(a) for a in x]


def laws_of(point, pct):
    """Laws certified with U in one case."""
    return LAWS_T + (("4x4",) if (point, pct) == ("P-", 0.1) else ())


def net(point, s, nb):
    """Saturated linear law or network of realization s, trained at 0.1 % noise as in the example with two inputs, first training seed (cached)."""
    f = f"{name(point, 0.1, s)}_{nb}.json"
    p = os.path.join(LAWS[0], f)
    if RECOMPUTE or not os.path.exists(p):
        os.makedirs(CACHE, exist_ok=True)
        p = os.path.join(CACHE, f)
    if not os.path.exists(p):
        cs, law, _ = case(point, 0.1, s)
        with open(p, "w", encoding="utf-8") as g:
            json.dump(t2.train2(cs, law, WIDTHS[nb], 1), g, default=lambda o: o.tolist())
    return t2.read_net(p)


def certified(point, pct, s, nb, pool):
    """Certificate of one law, with the checks of the other example with two inputs."""
    cs, law, sets = case(point, pct, s, pool)
    R, t0 = None if nb == "DeePC" else net(point, s, nb), time.time()
    regs = t2.regs_of(R, law)
    for W, t, origin in proposals(f"tanks|{point}|{TS:g}|{HORIZON}|{pct:g}|{s}|{nb}", lambda: design_W(law, sets, R, n=60000)):
        tw = time.time() - t0
        if W is None:
            return {"c": 0.0, "limited_by": "without W", "fraction": 0.0, "time_total_s": round(time.time() - t0, 1)}
        dm = DomainE(cs.cfg, sets, W, cs)
        e = evaluate(law, regs, dm, pool, rs=pieces(law, regs, dm, processes=8, diagonal=R is None))
        if e["c"] > 0:
            break
    e.update({"W": W, "t": t, "W_from": origin, "time_W_s": round(tw, 1), "time_total_s": round(time.time() - t0, 1), "eigval_min_W": float(np.linalg.eigvalsh(W).min())})
    e["fraction"] = fraction(law, e["c_cert"], W)[0] if e["c"] > 0 else 0.0
    if e["c"] > 0:
        e["true_plant"], e["control"] = m3.true_plant(cs.cfg, law, R, W, e["c_cert"]), m3.control(cs, law, sets, R, W, e["c_cert"], n_qp=3000)
    return e


def base(point, pct, seeds):
    """Certificates with U of every realization and law."""
    out = {}
    with mp.Pool(8) as p:
        for s in seeds:
            cs, law, sets = case(point, pct, s, p)
            U, Y = experiments(cs.cfg)
            out[f"data|{s}"] = {"T_estimated": rank_test(cs.cfg, U, noise(cs.cfg, Y, s))[0], "rank": cs.rank, "regions_V": len(law["regions"]), "facets": len(law["hk"]), "time_law_s": law["time_s"], "closure": law["closure"], "outputs": [{a: b for a, b in q.items() if a != "V"} for q in sets]}
            print(s, {a: out[f"data|{s}"][a] for a in ("T_estimated", "rank", "regions_V", "facets", "time_law_s")}, [(q["vertices"], q["L"], q["f0_inside"]) for q in sets], flush=True)
            for nb in laws_of(point, pct):
                out[f"{s}|{nb}"] = e = certified(point, pct, s, nb, p)
                print(point, pct, s, nb, {a: e.get(a) for a in ("law_regions", "pieces", "cells", "with_level", "c", "c_Y", "c_I", "limited_by", "fraction", "margin_min", "discarded_radius_max", "time_W_s", "time_total_s", "true_plant", "control")}, flush=True)
    m3.save(f"tanks_{'minus' if point == 'P-' else 'plus'}_Ts{TS:g}_N{HORIZON}_{pct:g}", out)


def problem(point, pct, s, nb):
    """The same tuple as candidate_costs.problem."""
    cs, law, sets = case(point, pct, s)
    R = None if nb == "DeePC" else net(point, s, nb)
    return cs.cfg, cs, law, R, t2.regs_of(R, law), sets


def one_pwq(a):
    """Worker: synthesis for one law."""
    import candidate_costs as cc
    point, pct, s, nb, limit = a
    cc.problem = lambda *_: problem(point, pct, s, nb)
    return a, cc.cost_pwq("two_outputs_tanks", pct, s, nb, limit)


def synthesized(point, pct, limit, seeds):
    """Piecewise-quadratic function synthesized over the parts of each law, with a time limit (CPU s) per case."""
    out = {}
    with mp.Pool(3) as p:                                           # memory of the SDPs
        for a, e in p.imap_unordered(one_pwq, [(point, pct, s, nb, limit) for nb in LAWS_T[::-1] for s in seeds], chunksize=1):
            out[f"{a[2]}|{a[3]}"] = e
            print(a, {k: v for k, v in e.items() if k != "P"}, flush=True)
    m3.save(f"tanks_{'minus' if point == 'P-' else 'plus'}_Ts{TS:g}_N{HORIZON}_{pct:g}_pwq", out)


def flow(h, v, op, Ts=TS, k=50):
    """Levels (n, 4) in cm after Ts seconds with constant pump voltages v (n, 2): nonlinear model, Runge-Kutta of order 4 with k steps. Tanks do not go below empty."""
    G = qt.GEOM
    (k1, k2), (g1, g2) = op["k"], op["gamma"]
    a, A = np.array([G[f"a{i}"] for i in (1, 2, 3, 4)]), np.array([G[f"A{i}"] for i in (1, 2, 3, 4)])
    q = np.column_stack([g1 * k1 * v[:, 0], g2 * k2 * v[:, 1], (1 - g2) * k2 * v[:, 1], (1 - g1) * k1 * v[:, 0]])

    def f(x):
        o = a * np.sqrt(2 * G["g"] * np.maximum(x, 0.0))
        return (q - o + np.column_stack([o[:, 2], o[:, 3], 0 * o[:, 2], 0 * o[:, 3]])) / A
    d = Ts / k
    for _ in range(k):
        s1 = f(h)
        s2 = f(h + d / 2 * s1)
        s3 = f(h + d / 2 * s2)
        h = np.maximum(h + d / 6 * (s1 + 2 * s2 + 2 * s3 + f(h + d * s3)), 0.0)
    return h


def nonlinear(point, pct, seeds, n=10000, steps=300):
    """Closed loop of each certified law with the nonlinear plant around its equilibrium for v^0. The initial windows are recorded on the nonlinear plant (levels between empty and full, inputs in the box) and kept if they are in the certified set."""
    op, out = qt.OP[point], {}
    he, v0 = qt.equilibrium(op), np.array(op["v"])
    ref = m3_read(f"tanks_{'minus' if point == 'P-' else 'plus'}_Ts{TS:g}_N{HORIZON}_{pct:g}")
    for s in seeds:
        cs, law, sets = case(point, pct, s)
        cfg, D = cs.cfg, cs.cfg.D
        f, Ps = np.array([q["f"] for q in sets]), [q["P"] for q in sets]
        for nb in laws_of(point, pct):
            e = ref[f"{s}|{nb}"]
            if e["c"] <= 0:
                continue
            U, pi, c = U_fun(law, np.array(e["W"])), t2.pi_of(None if nb == "DeePC" else net(point, s, nb), law), e["c_cert"]
            rng, X, H, tried = np.random.default_rng(31), [], [], 0
            lo, hi = np.maximum(he - H_SCALE, 0.0), np.minimum(he + H_SCALE, qt.H_TANK)
            while sum(map(len, X)) < n and tried < 4e6:
                h, u = rng.uniform(lo, hi, (50000, 4)), rng.uniform(-1, 1, (50000, cfg.T, 2))
                h = he + (h - he) * rng.uniform(size=(50000, 1)) ** 0.25
                y = []
                for k in range(cfg.T):
                    y.append((h[:, :2] - he[:2]) / H_SCALE)
                    h = flow(h, v0 + U_SCALE * u[:, k], op)
                Z = np.hstack([u.reshape(-1, 2 * cfg.T), *y])
                ok = np.all(np.abs(Z) <= 1, axis=1)
                ok[ok] = U(Z[ok]) <= c
                X.append(Z[ok])
                H.append(h[ok])
                tried += len(Z)
            X, h = np.vstack(X)[:n], np.vstack(H)[:n]
            r = {"trajectories": len(X), "tried": tried, "U0_over_c": np.quantile(U(X) / c, (0.05, 0.5, 0.95, 1.0)).tolist(), "steps": steps}
            viol, exits, incr, undef, e_max, y_max, h_min, h_max, out_box, Up = np.zeros(len(X), bool), np.zeros(len(X), bool), np.zeros(len(X), bool), np.zeros(len(X), bool), 0.0, 0.0, np.inf, 0.0, 0, U(X)
            for _ in range(steps):
                u = pi(X)
                undef |= np.any(np.isnan(u), axis=1)
                u = np.nan_to_num(u)
                y = (h[:, :2] - he[:2]) / H_SCALE
                err, rad = y - X @ cfg.F_true.T, np.column_stack([np.sqrt(np.einsum("ij,jk,ik->i", X, P, X)) for P in Ps])
                e_max, y_max, out_box = max(e_max, float(np.abs(err).max())), max(y_max, float(np.abs(y).max())), out_box + int(np.sum(np.any(np.abs(y - X @ f.T) > rad + 1e-12, axis=1)))
                viol |= np.any(np.abs(y) > 1 + 1e-9, axis=1) | np.any(np.abs(u) > 1 + 1e-9, axis=1)
                h = flow(h, v0 + U_SCALE * u, op)
                h_min, h_max = np.minimum(h_min, h.min(0)), np.maximum(h_max, h.max(0))
                X = X @ cfg.SH.T + u @ cfg.EU.T + y @ cfg.EY.T
                U1 = U(X)
                exits |= ~(U1 <= c + 1e-9)
                incr |= ~(U1 <= Up + 1e-9)
                Up = U1
            r.update({"violate": int(viol.sum()), "exit": int(exits.sum()), "U_increases": int(incr.sum()), "law_undefined": int(undef.sum()), "final_level_error_cm": float(np.abs(h - he).max()), "largest_y": y_max, "levels_min_cm": h_min.tolist(), "levels_max_cm": h_max.tolist(),
                      "equation_error_max": e_max, "outputs_outside_predictor_set": out_box / (len(X) * steps)})
            out[f"{s}|{nb}"] = r
            print(point, pct, s, nb, r, flush=True)
    m3.save(f"tanks_{'minus' if point == 'P-' else 'plus'}_Ts{TS:g}_N{HORIZON}_{pct:g}_nonlinear", out)


def rank_limit(point, seeds=SEEDS):
    """Largest noise (% of the output bounds) at which the rank test returns the lag, by bisection."""
    out = {}
    for s in seeds:
        lo, hi = 0.1, 1.0
        for _ in range(12):
            m = 0.5 * (lo + hi)
            cfg = config(point, m)
            U, Y = experiments(cfg)
            lo, hi = (m, hi) if rank_test(cfg, U, noise(cfg, Y, s))[0] == 2 else (lo, m)
        out[str(s)] = {"max_pct_with_T2": lo}
        print(point, s, out[str(s)], flush=True)
    m3.save(f"tanks_{'minus' if point == 'P-' else 'plus'}_Ts{TS:g}_rank", out)


def m3_read(f):
    """Stored result (results of this run first, then the published ones)."""
    from certdeepc.config import ROOT
    for d in (RES, os.path.join(ROOT, "results", "two_outputs")):
        if os.path.exists(os.path.join(d, f + ".json")):
            with open(os.path.join(d, f + ".json"), encoding="utf-8") as g:
                return json.load(g)
    raise FileNotFoundError(f)


if __name__ == "__main__":
    mode, point, pct, rest = sys.argv[1], sys.argv[2], float((sys.argv[3:] or [0.1])[0]), sys.argv[4:]
    if mode == "rank":
        rank_limit(point)
    elif mode == "law":
        cs, law, sets = case(point, pct, int(rest[0]))
        print(name(point, pct, int(rest[0])), len(law["regions"]), "regions,", len(law["hk"]), "facets,", law["closure"], [(q["vertices"], q["L"], q["f0_inside"]) for q in sets])
    elif mode == "base":
        base(point, pct, [int(x) for x in rest] or SEEDS)
    elif mode == "pwq":
        synthesized(point, pct, float(rest[0]), [int(x) for x in rest[1:]] or SEEDS)
    else:
        nonlinear(point, pct, [int(x) for x in rest] or SEEDS)
