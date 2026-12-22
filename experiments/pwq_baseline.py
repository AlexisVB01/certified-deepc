"""Baseline: piecewise-quadratic Lyapunov function synthesized over the regions of the law (certdeepc.pwq), against U = V + xi'W xi with the full W, on the same predictor sets, tests (Y), (I) and acceptance rule.
Exact data and noise, orders 2 and 3, saturated linear law and DeePC law.
The synthesized function is in general neither convex nor continuous in the new output y, so the tests at the vertices of the predictor polytope would not be valid for it: the synthesis and the
validation treat y as a free variable of the cell, with the quadratic constraint (y - f xi)^2 <= xi'P xi and its own multiplier. "maximum" checks this independently on samples.
Usage: python pwq_baseline.py order2 | order3 | ceiling3 | maximum
"""
import sys
import time
from functools import lru_cache

from common import C, ORDER2, ORDER3, case, read, save, np, pool, net, predictor_set_of
from certdeepc import pwq, search_tree
from certdeepc.deepc import area_X0, explicit_law, prepare, samples, state_area
from certdeepc.laws import law_of, regions_of
from certdeepc.optim import cheb, row_norm
from certdeepc.plant import simulate_certified
from certdeepc.verification import Domain


ARCH = {"sat": (), "4x4": (4, 4), "8x8": (8, 8)}


def merged(law):
    """Regions of the explicit law with the same input merged when their union is the polytope where the search tree returns that input."""
    T, cfg, out = search_tree.build(law), law["cfg"], []

    def leaf(i, F, b):
        if i < 0:
            F, b = np.array(F).reshape(-1, cfg.D), np.array(b)
            if cheb(np.vstack([F, cfg.F_box, law["hk"]]), np.r_[b, cfg.b_box, law["dk"]])[1] > 0:
                out.append({"F": F, "b": b, "k": T["K"][-1 - i][0], "c": float(T["k"][-1 - i][0])})
            return
        h, d = T["h"][i], T["d"][i]
        leaf(T["child"][i][0], F + [h], b + [d])
        leaf(T["child"][i][1], F + [-h], b + [-d])
    leaf(T["root"], [], [])
    return out


@lru_cache(maxsize=2)
def data(order, v, s):
    """Data, explicit law and verification domain of one realization."""
    cfg, o = ORDER2() if order == 2 else ORDER3(), {} if order == 2 else {"use_hull": False}
    if v == 0:
        cs, law = case(cfg, **o)
        return cfg, cs, law, Domain(cfg, cs.f, np.zeros((cfg.D, cfg.D)), cs=cs)
    if order == 2 and v != cfg.v:
        cs = prepare(cfg, v, s)
        law = explicit_law(cs, vertices=False)
    else:
        cs, law = case(cfg, v, s, **o)
    tb = predictor_set_of(cfg, v, s)
    return cfg, cs, law, Domain(cfg, tb["f"], tb["P"], cs=cs)


def setup(a):
    """Data, law, domain and partition of one case."""
    order, v, s, nb, mode = a
    cfg, cs, law, dm = data(order, v, s)
    R = None if nb == "DeePC" else net(cfg, 0.0 if v == 0 else (cfg.v if order == 2 else v), s, ARCH[nb], 1, **({} if order == 2 else {"use_hull": False}))
    parts = merged(law) if R is None else regions_of(R, law)
    return cfg, cs, law, dm, R, pwq.refine(parts, dm) if mode == "refined" else parts


def maximum(a):
    """Worker: exact maximum over y in [f xi - r, f xi + r], r^2 = xi'P xi, of w(xi+) for sampled windows with w <= 1, against its values at the two ends of the interval.
    For a fixed xi, xi+ is affine in the scalar y and w(xi+) is a quadratic function of y on the interval where xi+ is in each part, so the maximum is at an end of such an interval or at an interior stationary point.
    """
    case_, Ps, n = a
    order, mode = case_[0], case_[4]
    cfg, cs, law, dm, R, parts = setup(case_)
    q = object.__new__(pwq.Synthesis)
    q.parts = [g for g in parts if cheb(*row_norm(np.vstack([g["F"], law["hk"], cfg.F_box]), np.r_[g["b"], law["dk"], cfg.b_box]))[1] > 0]
    Ps = [np.array(P) for P in Ps]
    assert len(q.parts) == len(Ps)
    X = samples(law, 4 * n, np.random.default_rng(11))
    w0 = q.value(X, Ps)
    X, w0 = X[w0 <= 1][:n], w0[w0 <= 1][:n]
    D, u = cfg.D, law_of(R, law)(X)
    rad, mid = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", X, dm.P, X), 0)), X @ dm.f
    x0, ey = X @ cfg.SH.T, np.eye(D)[cfg.IY]
    x0[:, cfg.IU] += u
    best = np.full(len(X), -np.inf)
    for g, P in zip(q.parts, Ps):
        c, s = x0 @ g["F"].T, g["F"] @ ey                                   # part j: c + s y <= b
        lo, hi, ok = mid - rad, mid + rad, np.ones(len(X), bool)
        for k in range(len(s)):
            z = g["b"][k] + 1e-9 - c[:, k]
            if abs(s[k]) < 1e-12:
                ok &= z >= 0
            elif s[k] > 0:
                hi = np.minimum(hi, z / s[k])
            else:
                lo = np.maximum(lo, z / s[k])
        ok &= lo <= hi
        Z, e = np.column_stack([x0, np.ones(len(X))]), np.r_[ey, 0.0]
        a2, a1, a0 = e @ P @ e, 2 * Z @ P @ e, np.einsum("ij,jk,ik->i", Z, P, Z)
        f = lambda y: a2 * y ** 2 + a1 * y + a0
        m = np.maximum(f(lo), f(hi))
        if a2 < 0:
            y = -a1 / (2 * a2)
            m = np.where((y > lo) & (y < hi), np.maximum(m, f(y)), m)
        best[ok] = np.maximum(best[ok], m[ok])
    ends = np.max([q.value(x0 + np.outer(mid + g * rad, ey), Ps) for g in (-1.0, 1.0)], axis=0)
    x2 = np.einsum("ij,ij->i", X, X)
    inner = best > ends + 1e-6 * np.maximum(ends, 1e-6)
    return case_, {"windows": len(X), "parts": len(Ps), "parts_concave_in_y": int(sum(P[cfg.IY, cfg.IY] < 0 for P in Ps)), "interior_maximum": int(inner.sum()),
                   "interior_excess_max": float(np.max((best - ends)[np.isfinite(best)])), "increases": int(np.sum(best > w0)), "max_dw_over_xi2": float(np.max((best - w0) / x2))}


def one(a):
    """Worker: synthesis, validation, sampling checks and size of the certified set for one case."""
    order, v, s, nb, mode = a
    t0 = time.time()
    cfg, cs, law, dm, R, parts = setup(a)
    q = pwq.Synthesis(parts, dm, law["hk"], law["dk"], mode == "common")
    e = {"parts": len(q.parts), "cells": len(q.cells), "unknowns": q.n_P, "failing_sets": len(q.fails), "discarded_radius_max": q.dropped}
    r = q.solve(samples(law, 1500, np.random.default_rng(3)))
    e["time_synthesis_s"] = round(time.time() - t0, 1)
    if r is None:
        return a, {**e, "certified": False, "status": getattr(q, "status", ""), "window_fraction": 0.0, "area": 0.0}
    m = [pwq.t_validate(x) for x in q.tasks(r["P"])]
    e.update({"certified": pwq.accepted(m), "margin_min": float(min(m)), "P": r["P"]})
    Z = samples(law, 200000, np.random.default_rng(7))
    w = q.value(Z, r["P"])
    e["window_fraction"] = float(np.mean(w <= 1))
    if order == 2:
        b = np.floor(Z @ cfg.S_x.T / 0.1).astype(int)
        e["area"] = len(np.unique(b[w <= 1], axis=0)) / len(np.unique(b, axis=0))
        e["domain_over_X0"] = state_area(cs, 1e9)[0] / area_X0(cfg)[0]
        e["over_X0"] = e["area"] * e["domain_over_X0"]
    X, w0, rng, pol = Z[w <= 1], w[w <= 1], np.random.default_rng(1), law_of(R, law)
    u, rad = pol(X), np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", X, dm.P, X), 0))
    T, n = cfg.T, {"pairs": 0, "increases": 0, "y_outside": 0, "outside_X": 0}
    for g in (-1.0, 1.0, rng.uniform(-1, 1, len(X))):
        y = X @ dm.f + g * rad
        X1 = np.column_stack([X[:, 1:T], u, X[:, T + 1:], y])
        n["pairs"] += len(X)
        n["increases"] += int(np.sum(q.value(X1, r["P"]) > w0))
        n["y_outside"] += int(np.sum(np.abs(y) > cfg.y_max + 1e-9))
        n["outside_X"] += int(np.sum(np.any(X1 @ law["hk"].T > law["dk"] + 1e-8, axis=1)))
    e["control"] = n
    e["true_plant"] = simulate_certified(cfg, X[:10000], pol, lambda x: q.value(x, r["P"]), 1.0)
    e["time_s"] = round(time.time() - t0, 1)
    return a, e


if __name__ == "__main__":
    mode, result = sys.argv[1], {}
    if mode == "maximum":
        tasks = []
        for order, name in ((2, "pwq_order2"), (3, "pwq_order3"), (3, "pwq_ceiling3")):
            for k, e in read(name).items():
                v, s, nb, m = k.split("|")
                if e["certified"] and float(v) > 0:
                    tasks.append(((order, float(v), int(s), nb, m), e["P"], 5000))
        with pool() as p:
            for (order, v, s, nb, m), e in p.imap_unordered(maximum, sorted(tasks, key=lambda x: x[0][:3]), chunksize=4):
                result[f"{order}|{v:g}|{s}|{nb}|{m}"] = e
                print(order, v, s, nb, m, e, flush=True)
        save("pwq_maximum", result)
        sys.exit()
    if mode == "order2":
        tasks = [(2, 0.0, None, nb, m) for nb in ("sat", "DeePC") for m in ("common", "law")]
        tasks += [(2, pct / 100 * 4, s, nb, m) for pct in (0.1, 1.0, 2.0, 3.0, 3.52) for s in C.REALIZATIONS for nb in ("sat", "DeePC") for m in ("common", "law", "refined")]
        tasks += [(2, 0.004, s, nb, m) for s in C.REALIZATIONS for nb in ("4x4", "8x8") for m in ("common", "law")]
    elif mode == "ceiling3":                                        # noise above the ceiling of U in order 3
        tasks = [(3, v, s, nb, "law") for v in (0.025, 0.05) for s in (401, 402, 403) for nb in ("sat", "DeePC")]
    else:
        tasks = [(3, v, s, nb, m) for v in (0.005, 0.01, 0.015, 0.0175) for s in (401, 402, 403) for nb in ("sat", "DeePC") for m in ("common", "law")]
        tasks += [(3, 0.005, 401, "4x4", m) for m in ("common", "law")]
    with pool() as p:
        for (_, v, s, nb, m), e in p.imap_unordered(one, tasks, chunksize=1):
            result[f"{v:g}|{s}|{nb}|{m}"] = e
            print(v, s, nb, m, {k: (round(x, 4) if isinstance(x, float) else x) for k, x in e.items() if k != "P"}, flush=True)
    save("pwq_" + mode, result)
