"""Certificate with one ellipsoid per output. Cell variables: z = (xi, y'), y_i = f_i xi + wbar_i y'_i, (wbar_i y'_i)^2 <= xi'Sigma_i xi, one quadratic
constraint (and one multiplier) per output. (Y) and (I) are checked at the extreme points of each piece (law region x region of V), where they are convex in xi.
"""
import multiprocessing as mp
import time

import cvxpy as cp
import numpy as np
from scipy.optimize import linprog
from scipy.spatial import HalfspaceIntersection, QhullError

import certdeepc.optim as _optim
import certdeepc.verification as _verify
from certdeepc.config import MARGIN_MIN
from certdeepc.deepc import U_fun, V_law, samples, weight
from certdeepc.memory_design import origin_region
from certdeepc.optim import LPO, max_eigval, cell_scale, cheb_solid, join_thin, lin, no_net, row_norm, normalize, prod, sdp, thin, wider
from certdeepc.laws import law_of
from certdeepc.verification import bound_U, form, light, origin_margin

SLACK = 1e-4


def cheb_s(F, b, fine=True):
    """Chebyshev center with a time limit: an LP that is not solved is retried with another method and otherwise raises (never counted as an empty cell)."""
    n = F.shape[1]
    for met in ("highs", "highs-ds", "highs-ipm"):
        s = linprog(np.r_[np.zeros(n), -1.0], A_ub=np.hstack([F, np.ones((len(b), 1))]), b_ub=b, bounds=[(None, None)] * n + [(None, 1.0)], method=met, options={**LPO, "time_limit": 20.0})
        if s.status == 0:
            return s.x[:n], float(s.x[-1])
    raise RuntimeError(f"Chebyshev LP not solved: {s.message}")


_optim.cheb = _verify.cheb = cheb_s


class DomainE:
    """Same interface as verification.Domain (n, Q, prod, DW, mults, qp), with p ellipsoids."""

    def __init__(self, cfg, set_kind, w, cs=None, dbar=None):
        D, p = cfg.D, cfg.p
        self.dbar = None if dbar is None else np.asarray(dbar, float)
        self.cfg, self.n, self.DW = cfg, D + p + (0 if dbar is None else cfg.m), weight(cfg, w)
        self.f, self.P = np.array([q["f"] for q in set_kind]), [q["P"] for q in set_kind]
        self.wbar = np.array([np.sqrt(np.linalg.eigvalsh(P).max()) for P in self.P])
        self.qp = None if cs is None else (cs.Ax, cs.Az, cs.b, cs.Cg, cs.M, cs.N)
        self.Q = []
        for i in range(p):
            M = np.zeros((self.n + 1,) * 2)
            M[:D, :D], M[D + i, D + i] = self.P[i] / self.wbar[i] ** 2, -1.0
            self.Q.append(M)
        for j in range(D + p, self.n):
            M = np.zeros((self.n + 1,) * 2)
            M[j, j], M[-1, -1] = -1.0, 1.0
            self.Q.append(M)
        self.Fb, self.bb = np.hstack([cfg.F_box, np.zeros((2 * D, self.n - D))]), cfg.b_box
        self.prod = [prod(self.Fb[i], self.bb[i], self.Fb[i + D], self.bb[i + D]) for i in range(D)]

    def radii(self, X):
        """r_i(xi) = sqrt(xi'Sigma_i xi), one column per output."""
        return np.column_stack([np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", X, P, X), 0.0)) for P in self.P])

    def mults(self, F, b, pairs):
        """Quadratic forms of the S-procedure multipliers for the cell {F z <= b}."""
        NN = self.n + 1
        return [lin(f, x, NN) for f, x in zip(F, b)] + self.prod + self.Q + ([prod(F[i], b[i], F[j], b[j]) for i in range(len(F)) for j in range(i, len(F))] if pairs else [])


def margin(dm, M0, F, b, level=None):
    """(normalized a posteriori margin, whether face products were needed). A thin cell that fails is retried on larger cells that contain it."""
    best = _margin(dm, M0, F, b, level)
    if best[0] <= MARGIN_MIN:
        for b2 in wider(F, b):
            best = max(best, _margin(dm, M0, F, b2, level), key=lambda x: x[0])
            if best[0] > MARGIN_MIN:
                break
    return best


def _margin(dm, M0, F, b, level):
    """Margin of one cell; tries linear multipliers first, then products."""
    Tm = cell_scale(F, b)
    if Tm is None:
        return -np.inf, True
    M0t = Tm.T @ M0 @ Tm
    M0t, best = 0.5 * (M0t + M0t.T) / max(np.abs(M0t).max(), 1e-300), -np.inf
    for pairs in (False, True):
        Mt = [normalize(Tm.T @ M @ Tm) for M in dm.mults(F, b, pairs) + ([level] if level is not None else [])]
        r = sdp(M0t, Mt, np.eye(len(M0t)), 1.0)
        if r is not None:
            best = max(best, -max_eigval(M0t + sum(x * M for x, M in zip(r[1], Mt))))
        if best > SLACK:
            break
    return best, pairs


def bound(dm, U, F, b):
    """Lower bound of U on {F z <= b}. If the solver returns none (0), it is computed on the widened polytope, which contains the cell, so it stays valid."""
    c = bound_U(dm, U, F, b)
    for q in (1e-6, 1e-5, 1e-4):
        if c > 0:
            break
        c = bound_U(dm, U, F, b + q)
    return c


def extremes(F, b, x):
    """Extreme points of {F x <= b} (None if Qhull does not return them accurately)."""
    try:
        P = HalfspaceIntersection(np.hstack([F, -b[:, None]]), x).intersections
        P = P[np.all(np.isfinite(P), axis=1)]
        return P if len(P) > F.shape[1] and np.max(P @ F.T - b) <= 1e-6 else None
    except QhullError:
        return None


def task(a):
    """One piece (law region ir x region i of V): levels c_Y and c_I and cells of (D')."""
    ir, reg, i, law, dm = a
    cfg, Ci, n, D, p = dm.cfg, law["regions"][i], dm.n, dm.cfg.D, dm.cfg.p
    vac = {"cell_list": [], "c_Y": np.inf, "c_I": np.inf, "piece": 0, "without_extremes": 0, "failures_Y": 0, "failures_I": 0, "t": 0.0}
    t0 = time.time()
    F1, b1 = row_norm(np.vstack([reg["F"], Ci["F"], cfg.F_box]), np.r_[reg["b"], Ci["b"], cfg.b_box])
    x, rad, b1 = cheb_solid(F1, b1)
    if rad <= 0:
        return {**vac, "thin": thin([rad])}
    F1, b1 = no_net(F1, b1)
    k, c0 = np.atleast_2d(reg["k"]), np.atleast_1d(reg["c"])
    E, without = extremes(F1, b1, x), 0
    if E is None:
        without, E = 1, None
        hi = np.array([_lp(e, F1, b1) for e in np.eye(D)])
        lo = -np.array([_lp(-e, F1, b1) for e in np.eye(D)])
        E = np.array(np.meshgrid(*zip(lo, hi))).reshape(D, -1).T
    r = dm.radii(E)
    nd = n - D - p
    db = np.zeros(cfg.m) if nd == 0 else dm.dbar
    U = form(Ci, np.hstack([np.eye(D), np.zeros((D, n - D + 1))]), n + 1)
    U[:D, :D] += dm.DW
    A = np.zeros((D, n))
    A[:, :D] = cfg.SH + cfg.EU @ k + cfg.EY @ dm.f
    A[:, D:D + p] = cfg.EY * dm.wbar
    if nd:
        A[:, D + p:] = cfg.EU * db
    m = cfg.EU @ c0
    ry = r.max(0) / dm.wbar * (1 + 1e-9) + 1e-12
    e = np.eye(n)[D:]
    Fz = np.vstack([np.hstack([F1, np.zeros((len(F1), n - D))]), e, -e])
    ry = np.r_[ry, np.ones(nd)]
    bz = np.r_[b1, ry, ry]
    yb, c_Y, c_I, nY, nI = np.array(cfg.yb), np.inf, np.inf, 0, 0
    for j in range(p):
        for sg in (1, -1):
            if np.max(sg * E @ dm.f[j] + r[:, j]) > yb[j] + 1e-9:
                nY += 1
                g = np.r_[sg * dm.f[j], np.zeros(n - D)]
                g[D + j] = sg * dm.wbar[j]
                c_Y = min(c_Y, bound(dm, U, *row_norm(np.vstack([Fz, -g]), np.r_[bz, -yb[j]])))
    for h, d in zip(law["hk"], law["dk"]):
        ay = h @ cfg.EY
        if np.max(E @ (h @ A[:, :D]) + h @ m + r @ np.abs(ay)) + np.abs(h @ cfg.EU) @ db > d + 1e-8:
            nI += 1
            c_I = min(c_I, bound(dm, U, *row_norm(np.vstack([Fz, -(h @ A)]), np.r_[bz, float(h @ m) - d])))
    Wp, cell_list, out = np.hstack([A, m[:, None]]), [], []
    for j, Cj in enumerate(law["regions"]):
        G, q = Cj["F"] @ A, Cj["b"] - Cj["F"] @ m

        if np.any((E @ G[:, :D].T - r @ np.abs(Cj["F"] @ cfg.EY).T).min(0) - np.abs(Cj["F"] @ cfg.EU) @ db > q + 1e-12):
            continue
        F, b = row_norm(np.vstack([Fz, G]), np.r_[bz, q])
        _, rad, b = cheb_solid(F, b)
        if rad <= 0:
            out.append(rad)
            continue
        F, b = no_net(F, b)
        M0 = form(Cj, Wp, n + 1) + Wp.T @ dm.DW @ Wp - U
        cell_list.append({"M0": 0.5 * (M0 + M0.T), "F": F, "b": b, "U": U, "rad": rad, "ir": ir, "i": i, "j": j, "sat": bool(np.linalg.norm(k) < 1e-9),
                    "orig": bool(np.all(b >= -1e-10)) and np.abs(M0[-1]).max() < 1e-9 and nd == 0})
    return {"cell_list": cell_list, "c_Y": c_Y, "c_I": c_I, "piece": 1, "without_extremes": without, "failures_Y": nY, "failures_I": nI, "t": time.time() - t0, "thin": thin(out)}


def _lp(f, F, b):
    from certdeepc.optim import lp_max
    return lp_max(f, F, b)


def t_margin(a):
    """Margin of one cell (worker)."""
    c, dm, nv = a
    if c["orig"]:
        return origin_margin(dm, c["M0"]), False
    E = None
    if nv is not None:
        E = -c["U"].copy()
        E[-1, -1] += nv
    return margin(dm, c["M0"], c["F"], c["b"], E)


def t_bound(a):
    """Lower bound of U on one cell (worker)."""
    c, dm = a
    return bound(dm, c["U"], c["F"], c["b"])


_G = {}


def _init(*a):
    _G["d"] = a


def _par(a):
    regs, lg, dm = _G["d"]
    k, i = a
    return task((k, regs[k], i, lg, dm))


def _touches(k):
    regs, lg, dm = _G["d"]
    g, cfg, result = regs[k], dm.cfg, []
    for i, C in enumerate(lg["regions"]):
        F, b = row_norm(np.vstack([g["F"], C["F"], cfg.F_box]), np.r_[g["b"], C["b"], cfg.b_box])
        if cheb_s(F, b)[1] > 0:                                     # the thin pieces are discarded, and counted, in task
            result.append((k, i))
    return result


def pieces(law, regs, dm, processes=8, diagonal=False):
    """Task results for all nonempty pieces; shared data are sent once per process. diagonal: the law is DeePC, with the same critical
    regions as V; on C_k both u = K_k xi + k_k and V = V_k hold, so the pieces (k, k) cover X_d.
    """
    with mp.Pool(processes, _init, (regs, light(law), dm)) as q:
        pairs = [(k, k) for k in range(len(regs))] if diagonal else [x for s in q.map(_touches, range(len(regs)), chunksize=1) for x in s]
        return q.map(_par, pairs, chunksize=2)


def evaluate(law, regs, dm, pool, report=False, rs=None):
    """Largest c with (Y), (I) and (D') for every F in E_1 x ... x E_p; bisection on the level if some cells fail without it."""
    t0, lg = time.time(), light(law)
    rs = rs or pool.map(task, [(k, g, i, lg, dm) for k, g in enumerate(regs) for i in range(len(lg["regions"]))], chunksize=1)
    cell_list = [c for r in rs for c in r["cell_list"]]
    cY, cI = min(r["c_Y"] for r in rs), min(r["c_I"] for r in rs)
    res = {"law_regions": len(regs), "regions_V": len(lg["regions"]), "pieces": sum(r["piece"] for r in rs), "pieces_without_extremes": sum(r["without_extremes"] for r in rs), "cells": len(cell_list),
           "failures_Y": sum(r["failures_Y"] for r in rs), "failures_I": sum(r["failures_I"] for r in rs), "c_Y": cY, "c_I": cI, **join_thin(rs), "time_cells_s": round(time.time() - t0, 1)}
    if report:
        print("   ", res, flush=True)
    mg = pool.map(t_margin, [(c, dm, None) for c in cell_list], chunksize=2)
    bad = [k for k in range(len(cell_list)) if mg[k][0] <= (MARGIN_MIN if cell_list[k]["orig"] else SLACK)]
    res.update({"cells_with_products": int(sum(x[1] for x in mg)), "fail_without_level": int(sum(x[0] <= MARGIN_MIN for x in mg)), "with_level": len(bad), "alpha_origin": min((mg[k][0] for k in range(len(cell_list)) if cell_list[k]["orig"]), default=None), "time_margins_s": round(time.time() - t0, 1)})
    if report:
        print("   ", {k: res[k] for k in ("cells_with_products", "fail_without_level", "alpha_origin", "time_margins_s")}, flush=True)
    c_hi, lim = min(cY, cI, 1e4), "Y" if cY <= cI else "I"
    if any(cell_list[k]["orig"] for k in bad):
        return {**res, "c": 0.0, "c_cert": 0.0, "limited_by": "origin", "time_s": round(time.time() - t0, 1)}
    if bad:
        lo_c = pool.map(t_bound, [(cell_list[k], dm) for k in bad], chunksize=1)
        with_c = lambda c: {k: max(x[0], mg[k][0]) for k, x in zip([k for k, l in zip(bad, lo_c) if l < c], pool.map(t_margin, [(cell_list[k], dm, c) for k, l in zip(bad, lo_c) if l < c], chunksize=1))}
        ok = lambda c: all(x > MARGIN_MIN for x in with_c(c).values())
        if not ok(c_hi):
            lo, hi, lim = max(min(min(lo_c), c_hi), 0.0), c_hi, "D'"
            for _ in range(14):
                if hi - lo < 0.01 * hi:
                    break
                md = 0.5 * (lo + hi)
                lo, hi = (md, hi) if ok(md) else (lo, md)
            c_hi = lo
    c_c = 0.995 * c_hi
    den = [mg[k][0] for k in range(len(cell_list)) if k not in set(bad) and not cell_list[k]["orig"]]
    if bad:
        fin = with_c(c_c)
        den += list(fin.values())
        res["cells_outside_of_Sc"] = len(bad) - len(fin)
    res.update({"c": float(c_hi), "c_cert": float(c_c), "limited_by": lim, "fail_saturated": int(sum(cell_list[k]["sat"] for k in bad)), "margin_min": float(min(den, default=np.inf)), "time_s": round(time.time() - t0, 1)})
    return res


def design_W(law, set_kind, R, n=100000, trace_max=50.0, floor=1e-3, c_min=3.0):
    """Design of eq. (8) with p outputs: samples with y at the 2^p corners of the box prod_i [f_i xi +- r_i(xi)], and the origin cell with one multiplier per ellipsoid."""
    cfg = law["cfg"]
    D, p, nu, m = cfg.D, cfg.p, cfg.nu, cfg.m
    f, Ps = np.array([q["f"] for q in set_kind]), [q["P"] for q in set_kind]
    X = samples(law, n, np.random.default_rng(3), 0.3)
    V0, u = V_law(X, law), np.asarray(law_of(R, law)(X)).reshape(len(X), m)
    ok = np.isfinite(V0) & np.all(np.isfinite(u), axis=1)
    X, V0, u = X[ok], V0[ok], u[ok]
    r = np.column_stack([np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", X, P, X), 0)) for P in Ps])
    iu = np.triu_indices(D)
    q = lambda Z: Z[:, iu[0]] * Z[:, iu[1]] * np.where(iu[0] == iu[1], 1.0, 2.0)
    G, dV, n2, lv = [], [], [], []
    for s in np.array(np.meshgrid(*[(1, -1)] * p)).reshape(p, -1).T:
        Xs = X @ cfg.SH.T + u @ cfg.EU.T + (X @ f.T + s * r) @ cfg.EY.T
        Vs = V_law(Xs, law)
        g = np.isfinite(Vs)
        G.append(q(Xs[g]) - q(X[g]))
        dV.append(Vs[g] - V0[g])
        n2.append(np.sum(X[g] ** 2, 1))
        lv.append(V0[g])
    G, dV, n2, lv = np.vstack(G), np.concatenate(dV), np.concatenate(n2), np.concatenate(lv)
    g0 = origin_region(law)
    A0 = cfg.SH + cfg.EU @ np.atleast_2d(g0["Ku"] if R is None else R["k0"]) + cfg.EY @ f
    wb = np.array([np.sqrt(np.linalg.eigvalsh(P).max()) for P in Ps])
    Z, Ie, Qs = np.hstack([A0, cfg.EY * wb]), np.zeros((D + p, D + p)), []
    Ie[:D, :D] = np.eye(D)
    for i in range(p):
        M = np.zeros((D + p, D + p))
        M[:D, :D], M[D + i, D + i] = Ps[i] / wb[i] ** 2, -1.0
        Qs.append(M)
    J, rng = np.eye(D + p)[:D], np.random.default_rng(0)
    for c_v in (np.inf, 60, 40, 25, 15, 10, 6, 3):
        if c_v < c_min:
            break
        idx = np.where(lv <= c_v)[0]
        act, w, tv = rng.choice(idx, min(3000, len(idx)), replace=False), None, -1.0
        W, t, lam = cp.Variable((D, D), symmetric=True), cp.Variable(), cp.Variable(p, nonneg=True)
        for _ in range(40):
            HW = g0["H"] + W
            M = Z.T @ HW @ Z - J.T @ HW @ J + sum(lam[i] * Qs[i] for i in range(p)) + t * Ie
            rs = [W >> floor * np.eye(D), cp.trace(W) <= trace_max, t <= 1, dV[act] + G[act] @ cp.hstack([W[i, j] for i, j in zip(*iu)]) <= -t * n2[act], -(M + M.T) / 2 >> 0]
            try:
                cp.Problem(cp.Maximize(t), rs).solve(solver=cp.CLARABEL)
            except cp.error.SolverError:
                break
            if W.value is None:
                w = None
                break
            w, tv = 0.5 * (W.value + W.value.T), float(t.value)
            if tv < 1e-5:
                break
            viol = dV[idx] + G[idx] @ w[iu] + tv * n2[idx]
            if viol.max() <= 1e-6:
                break
            act = np.unique(np.r_[act, idx[np.argsort(-viol)[:400]]])
        if w is not None and tv > 1e-4:
            return w, tv, c_v
    return None, -1.0, 0.0


def fraction(law, c, w, n=60000):
    """(fraction of the volume of D with U <= c, standard error)."""
    q = float(np.mean(U_fun(law, w)(samples(law, n, np.random.default_rng(7))) <= c))
    return q, float(np.sqrt(q * (1 - q) / n))
