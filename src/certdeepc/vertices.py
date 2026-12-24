"""Reduction to the vertices (Theorem 2): if V is convex, (D'), (Y) and (I) for every f in the polytope hold if the nominal tests hold at every vertex f_v, with the same U.
Exact vertices in rational arithmetic (cdd, checked against all inequalities) and cell-by-cell verification at every vertex.
"""
import itertools
import time
from fractions import Fraction

import numpy as np
from scipy.spatial import HalfspaceIntersection, QhullError

from .config import EMPTY_RADIUS, MARGIN_MIN
from .deepc import U_fun, state_area, area_fraction, samples
from .optim import cheb, cheb_solid, cell_scale, join_thin, lp_max, no_net, row_norm, sdp, thin, wider
from .forms import corner, form, form_U, local
from .verification import Domain, bound_QP, bound_sdp, light






def inequalities_F(tb):
    """F(L*) of eq. (5): |y - f x| <= wb, as inequalities in f."""
    X, y, wb = tb["X"], tb["y"], tb["wb"]
    return np.vstack([X.T, -X.T]), np.r_[y + wb, wb - y]


def inequalities_S(cfg, tb):
    """S of eq. (3) as the union over nonempty orthants of f_y: list of (A, b)."""
    X, y, v, e, T, result = tb["X"], tb["y"], tb["v"], tb.get("e", 0.0), cfg.T, []
    for s in itertools.product((1, -1), repeat=T):
        if tb["orthants"][str(s)]["state"] != "optimal":
            continue
        sv = np.r_[np.zeros(T), s]
        result.append((np.vstack([-X.T - v * sv, X.T - v * sv, np.diag(np.r_[np.zeros(T), -np.array(s)])[T:]]), np.r_[v + e - y, v + e + y, np.zeros(T)]))
    return result


def center(A, b):
    """Chebyshev center and radius of {A x <= b}."""
    n = np.linalg.norm(A, axis=1)
    c, r = cheb(A / n[:, None], b / n)
    return c, r


def vertices_float(A, b):
    """Vertices by Qhull in scaled coordinates; returns (vertices, rows active at some vertex)."""
    esc = np.linalg.norm(A, axis=0)
    c, _ = center(A, b)
    Ae, be = A / esc, b - A @ c
    n = be.copy()
    if np.any(n <= 0):
        return None, None
    hs = HalfspaceIntersection(np.hstack([Ae, -be[:, None]]), np.zeros(A.shape[1]))
    ok = np.all(np.isfinite(hs.intersections), axis=1)
    V = np.unique(np.round(hs.intersections[ok] / esc, 12), axis=0)
    rows = np.unique(np.concatenate([np.asarray(f) for f, o in zip(hs.dual_facets, ok) if o]))
    return V + c, rows


def exact_vertices(A, b, iterations=20, limit=3600):
    """Exact rational vertices of {f : A f <= b}, with the double-precision data taken as rationals. Cutting planes: start from the rows Qhull finds active,
    enumerate with cdd (GMP), check against all rows, add the violated ones and repeat. Returns a dict.
    """
    import cdd
    import cdd.gmp as gmp
    t0 = time.time()
    Vf, rows = vertices_float(A, b)
    rows = set(int(i) for i in rows)
    for iteration in range(iterations):
        fl = sorted(rows)
        mat = gmp.matrix_from_array([[Fraction(float(b[i]))] + [-Fraction(float(x)) for x in A[i]] for i in fl], rep_type=cdd.RepType.INEQUALITY)
        gmp.matrix_redundancy_remove(mat)
        gen = gmp.copy_generators(gmp.polyhedron_from_matrix(mat)).array
        rays = sum(1 for g in gen if g[0] == 0)
        Vq = [g[1:] for g in gen if g[0] != 0]
        V = np.array([[float(x) for x in g] for g in Vq])
        H = V @ A.T - b
        near = np.argwhere(H > -1e-9 * (1 + np.abs(b)))
        bad, A_q = set(), {}
        for i, j in near:
            if j in rows:
                continue
            if j not in A_q:
                A_q[j] = ([Fraction(float(x)) for x in A[j]], Fraction(float(b[j])))
            a, bq = A_q[j]
            if sum((x * q for x, q in zip(a, Vq[i])), Fraction(0)) > bq:
                bad.add(int(j))
        if (not bad and rays == 0) or time.time() - t0 > limit:
            break
        rows |= bad
    return {"V": V, "exact": len(V), "rays": rays, "rows_used": len(fl), "facets": len(mat.array), "iterations": iteration + 1, "rows_violated_at_final": len(bad), "vertices_qhull": len(Vf), "Vf": Vf, "time_s": round(time.time() - t0, 1)}


def set_distance(V1, V2):
    """Hausdorff distance between two vertex lists (Qhull against exact)."""
    from scipy.spatial import cKDTree
    return float(max(cKDTree(V2).query(V1)[0].max(), cKDTree(V1).query(V2)[0].max()))


def widen(V, f, q=1e-9):
    """Vertices widened by 1 + q around f (covers double-precision rounding)."""
    return f + (V - f) * (1 + q)




def _piece(reg, Ci, cfg):
    F1, b1 = row_norm(np.vstack([reg["F"], Ci["F"], cfg.F_box]), np.r_[reg["b"], Ci["b"], cfg.b_box])
    x, r, b1 = cheb_solid(F1, b1)
    if r <= 0:
        return float(r)
    F1, b1 = no_net(F1, b1)
    try:
        P = HalfspaceIntersection(np.hstack([F1, -b1[:, None]]), x).intersections
        P = P[np.all(np.isfinite(P), axis=1)]
        if len(P) <= cfg.D or np.max(P @ F1.T - b1) > 1e-6:
            P = None
    except QhullError:
        P = None
    return F1, b1, P


def _L(E, Pr, mult, Tm):
    """Tm' [sum of the multipliers of the cell {E [z; 1] >= 0}] Tm."""
    l, p, Lam, _ = mult
    a = np.outer(Tm.T @ (E.T @ l), Tm[-1])
    S = 0.5 * (a + a.T)
    if p is not None:
        S = S + Tm.T @ np.tensordot(p, Pr, axes=1) @ Tm
    if Lam is not None:
        K = E @ Tm
        K = K.T @ Lam @ K
        S = S + 0.5 * (K + K.T)
    return S


def _value(E, Pr, mult, M0, level, Tm):
    """(largest eigenvalue of Tm' [M0 + multipliers] Tm, largest entry of Tm' M0 Tm)."""
    A = local(M0, Tm)
    S = A + _L(E, Pr, mult, Tm)
    if level is not None and mult[3] > 0:
        S = S + mult[3] * local(level, Tm)
    return float(np.linalg.eigvalsh(0.5 * (S + S.T)).max()), max(np.abs(A).max(), 1e-300)


def _margin(M0, F, b, dm, level, memo, cache_key, Pr, check_empty=False):
    E = np.hstack([-F, b[:, None]])
    for Tm, mult in memo.get(cache_key, []):
        x, s0 = _value(E, Pr, mult, M0, level, Tm)
        m = -x / s0
        if m > 10 * MARGIN_MIN:
            return m, True
    if check_empty:
        _, r, b = cheb_solid(F, b)
        if r <= 0:
            return None, r
    best = _solve(M0, F, b, dm, level, Pr)
    if best[0] <= MARGIN_MIN:                                       # a thin cell that fails is retried on larger cells that contain it
        for b2 in wider(F, b):
            best = max(best, _solve(M0, F, b2, dm, level, Pr), key=lambda x: x[0])
            if best[0] > MARGIN_MIN:
                break
    if best[0] > 1e-5:
        memo.setdefault(cache_key, []).insert(0, best[1])
        del memo[cache_key][6:]
    return best[0], False


def _solve(M0, F, b, dm, level, Pr):
    """(margin, (scaling, multipliers)) of the LMI of one cell."""
    E, Tm = np.hstack([-F, b[:, None]]), cell_scale(F, b)
    if Tm is None:
        return -np.inf, None
    M0t = local(M0, Tm)
    s0 = max(np.abs(M0t).max(), 1e-300)
    M0t = M0t / s0
    best, nf = (-np.inf, None), len(F)
    for pairs in (False, True):
        Ms = dm.mults(F, b, pairs) + ([level] if level is not None else [])
        Mt = [local(M, Tm) for M in Ms]
        es = np.array([max(np.abs(M).max(), 1e-300) for M in Mt])
        r = sdp(M0t, [M / e for M, e in zip(Mt, es)], np.eye(len(M0t)), 1.0)
        if r is not None:
            lam = r[1] / es * s0
            Lam = None
            if pairs:
                Lam, k = np.zeros((nf, nf)), nf + dm.cfg.D
                iu = np.triu_indices(nf)
                Lam[iu] = lam[k:k + len(iu[0])]
            mult = (lam[:nf], lam[nf:nf + dm.cfg.D], Lam, lam[-1] if level is not None else 0.0)
            m = -_value(E, Pr, mult, M0, level, Tm)[0] / s0
            if m > best[0]:
                best = (m, (Tm, mult))
        if best[0] > 1e-2:
            break
    return best


def task(a):
    """One piece (region x C_i) at all vertices. Mode 'all': (Y), (I) and (D') without level; mode 'level': only the listed cells, with {U <= c}."""
    ir, reg, i, law, dm, Fv, mode, c, which = a
    cfg, Ci, D = dm.cfg, law["regions"][i], dm.cfg.D
    q = _piece(reg, Ci, cfg)
    nothing = {"ir": ir, "i": i, "fail": [], "c_Y": np.inf, "c_I": np.inf, "cells": 0, "reused": 0, "margin": np.inf, "origin": np.inf}
    if isinstance(q, float):
        return {**nothing, "thin": thin([q])}
    F1, b1, P = q
    U = form_U(Ci, dm.DW, D)
    A0 = cfg.SH + np.outer(np.eye(D)[cfg.IU], reg["k"])
    m = np.zeros(D)
    m[cfg.IU] = reg["c"]
    ey, c_Y, c_I = np.eye(D)[cfg.IY], np.inf, np.inf
    Pr = np.array(dm.prod)

    def boundU(F, b):
        F, b = row_norm(F, b)
        q = bound_QP(dm, F, b)
        return q if q > 1e-2 else max(q, bound_sdp(dm, U, F, b))
    if P is None:
        lo = np.array([-lp_max(-e, F1, b1) for e in np.eye(D)])
        hi = np.array([lp_max(e, F1, b1) for e in np.eye(D)])
        P = np.array(list(itertools.product(*zip(lo, hi))))
    Yv = P @ Fv.T
    if mode == "all":
        for sg, lim in ((1, cfg.y_max), (-1, -cfg.y_inf)):
            for v in np.where((sg * Yv).max(0) > lim + 1e-9)[0]:
                c_Y = min(c_Y, boundU(np.vstack([F1, -sg * Fv[v]]), np.r_[b1, -lim]))
        for h, d in zip(law["hk"], law["dk"]):
            base = P @ (A0.T @ h) + float(h @ m)
            if abs(h[cfg.IY]) < 1e-12:
                hA = A0.T @ h
                if np.linalg.norm(hA) > 1e-12 and abs(h @ m) < 1e-12 and np.any(np.all(np.abs(cfg.F_box - hA / np.linalg.norm(hA)) < 1e-9, axis=1)) and np.any(np.all(np.abs(cfg.F_box - h / np.linalg.norm(h)) < 1e-9, axis=1)):
                    continue
                if base.max() > d + 1e-8:
                    c_I = min(c_I, boundU(np.vstack([F1, -hA]), np.r_[b1, float(h @ m) - d]))
                continue
            if np.sum(np.abs(h)) - abs(h[cfg.IY]) < 1e-12:
                pass
            for v in np.where((base[:, None] + h[cfg.IY] * Yv).max(0) > d + 1e-8)[0]:
                c_I = min(c_I, boundU(np.vstack([F1, -(A0.T @ h + h[cfg.IY] * Fv[v])]), np.r_[b1, float(h @ m) - d]))
    level = None if c is None else -U + corner(D + 1, c)
    memo, out, result = {}, [], {**nothing, "c_Y": c_Y, "c_I": c_I}
    base_U = None
    for j, Cj in enumerate(law["regions"]):
        if mode == "level":
            vs = which.get(j, ())
            if len(vs) == 0:
                continue
        FA, r0 = Cj["F"] @ A0, Cj["F"] @ m - Cj["b"]
        base = P @ FA.T + r0
        hy = Cj["F"][:, cfg.IY]
        val_min, val_max = np.empty((len(hy), len(Fv))), np.empty((len(hy), len(Fv)))
        for r in range(len(hy)):
            z = base[:, r][:, None] + hy[r] * Yv
            val_min[r], val_max[r] = z.min(0), z.max(0)
        if mode == "all":
            vs = np.where(~np.any(val_min > EMPTY_RADIUS, axis=0))[0]
        Tj = None
        for v in vs:
            keep = np.where(val_max[:, v] > -1e-12)[0]
            F, b = row_norm(np.vstack([F1, FA[keep] + np.outer(hy[keep], Fv[v])]), np.r_[b1, -r0[keep]])
            A = A0 + np.outer(ey, Fv[v])
            Wp = np.hstack([A, m[:, None]])
            M0 = form(Cj, Wp) + Wp.T @ dm.DW @ Wp - U
            if bool(np.all(b >= -1e-10)) and np.abs((Md := M0.matrix())[-1]).max() < 1e-9:
                result["cells"] += 1
                al = -float(np.linalg.eigvalsh(Md[:D, :D]).max())
                result["origin"] = min(result["origin"], al)
                if al <= 0:
                    result["fail"].append((ir, i, j, int(v), True, 0.0))
                continue
            mg, reu = _margin(M0, F, b, dm, level, memo, (j, tuple(keep)), Pr, mode == "all" and len(keep) > 0)
            if mg is None:
                out.append(reu)
                continue
            result["cells"] += 1
            result["reused"] += reu
            if mg <= MARGIN_MIN:
                lo_U = boundU(F, b) if mode == "all" else 0.0
                result["fail"].append((ir, i, j, int(v), False, lo_U))
            else:
                result["margin"] = min(result["margin"], mg)
    result["thin"] = thin(out)
    return result


def evaluate(law, regs, dm, Fv, pool, M=None, cs=None, a0=None, w=None, bisection=14):
    """Largest c with (D'), (Y), (I) at all vertices Fv (rows f_v), on the box, X and {U <= c}."""
    t0, lg = time.time(), light(law)
    pieces = [(k, g, i) for k, g in enumerate(regs) for i in range(len(lg["regions"]))]
    rs = pool.map(task, [(k, g, i, lg, dm, Fv, "all", None, None) for k, g, i in pieces], chunksize=1)
    bad = [f for r in rs for f in r["fail"]]
    c_Y, c_I = min(r["c_Y"] for r in rs), min(r["c_I"] for r in rs)
    res = {"W": dm.DW, "vertices": len(Fv), "cells": sum(r["cells"] for r in rs), "multipliers_reused": sum(r["reused"] for r in rs), "fail_without_level": len(bad), "c_Y": c_Y, "c_I": c_I, "alpha_origin": min(r["origin"] for r in rs), "margin_LMI_min_without_level": min(r["margin"] for r in rs), **join_thin(rs)}
    if any(f[4] for f in bad):
        return {**res, "c": 0.0, "c_cert": 0.0, "limited_by": "origin", "area": 0.0, "over_X0": 0.0, "time_s": round(time.time() - t0, 1)}
    c_hi, lim = min(c_Y, c_I, 1e4), "Y" if c_Y <= c_I else "I"
    c_s, mg = c_hi, res["margin_LMI_min_without_level"]
    if bad:
        by_piece = {}
        for ir, i, j, v, _, lo in bad:
            by_piece.setdefault((ir, i), []).append((j, v, lo))

        def ok(c):
            tasks = []
            for (ir, i), L in by_piece.items():
                cu = {}
                for j, v, lo in L:
                    if lo < c:
                        cu.setdefault(j, []).append(v)
                if cu:
                    tasks.append((ir, regs[ir], i, lg, dm, Fv, "level", c, cu))
            q = pool.map(task, tasks, chunksize=1)
            return not any(r["fail"] for r in q), min((r["margin"] for r in q), default=np.inf)
        ok_mask, mm = ok(c_hi)
        if ok_mask:
            mg = min(mg, mm)
        else:
            lo, hi, lim = max(min(f[5] for f in bad), 0.0), c_hi, "D'"
            for _ in range(bisection):
                if hi - lo < 0.01 * hi:
                    break
                md = 0.5 * (lo + hi)
                ok_mask, mm2 = ok(md)
                if ok_mask:
                    lo, mm = md, mm2
                else:
                    hi = md
            c_s = lo
    c_s = float(min(c_s, 1e4))
    c_c = 0.995 * c_s
    res.update({"c": c_s, "c_cert": c_c, "limited_by": lim, "margin_LMI_min": float(mg)})
    if M is not None and c_s > 0:
        res["area"] = area_fraction(c_c, dm.DW, M)
    if cs is not None and a0 is not None and c_s > 0:
        res["over_X0"] = state_area(cs, c_c, w)[0] / a0
    res["time_s"] = round(time.time() - t0, 1)
    return res


def domain(cfg, f, cs, w=None):
    """Nominal domain (no ellipsoid) for the vertex certificate."""
    return Domain(cfg, f, np.zeros((cfg.D, cfg.D)), w, cs=cs)


def control(law, pol, Fv, c, w=None, n=1000000, rng_seed=5, batch=100000):
    """Sampling check: pairs (xi in {U <= c}, f a random convex combination of the vertices): U+ <= U, bounds and invariance."""
    cfg, UU, rng = law["cfg"], U_fun(law, w), np.random.default_rng(rng_seed)
    T, r = cfg.T, {"pairs": 0, "U_increases": 0, "exits_of_S_c": 0, "y_outside": 0, "max_dU_over_xi2": -np.inf}
    while r["pairs"] < n:
        X = samples(law, batch, rng, 0.3)
        U0 = UU(X)
        s = U0 <= c
        X, U0 = X[s], U0[s]
        k = rng.integers(0, len(Fv), (len(X), cfg.D + 1))
        a = rng.dirichlet(np.full(cfg.D + 1, 0.5), len(X))
        f = np.einsum("ij,ijk->ik", a, Fv[k])
        ex = rng.uniform(size=len(X)) < 0.5
        f[ex] = Fv[k[ex, 0]]
        u, y = pol(X), np.einsum("ij,ij->i", X, f)
        U1 = UU(np.column_stack([X[:, 1:T], u, X[:, T + 1:], y]))
        r["pairs"] += len(X)
        r["U_increases"] += int(np.sum(~(U1 <= U0 + 1e-10)))
        r["exits_of_S_c"] += int(np.sum(~(U1 <= c + 1e-9)))
        r["y_outside"] += int(np.sum((y > cfg.y_max + 1e-9) | (y < cfg.y_inf - 1e-9)))
        r["max_dU_over_xi2"] = max(r["max_dU_over_xi2"], float(np.max((U1 - U0) / np.sum(X ** 2, 1))))
    return r
