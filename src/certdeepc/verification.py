"""Cell-by-cell verification (Sec. IV-D): U = V + xi'W xi decreases (D'), the output satisfies its bound (Y) and the next window stays in X (I), inside {U <= c}.
Cell variables: z = (xi, y' if there is a predictor set, d' if there is online noise); y_k = f xi + wbar y', y'^2 <= xi'P xi / wbar^2; u = k xi + c + dbar d', |d'| <= 1.
"""
import time

import clarabel
import numpy as np
import scipy.sparse as sp

from .config import MARGIN_MIN, TOL_LP, TOL_SDP
from .deepc import state_area, area_fraction, weight
from .optim import AJ, SOLVED, max_eigval, cheb, cheb_solid, cell_scale, join_thin, lin, lp_max, no_net, row_norm, normalize, prod, sdp, thin, wider


class Domain:
    """Verification domain: box, predictor ellipsoid (f, P), memory matrix W and optional online-noise bound dbar."""
    def __init__(self, cfg, f, P, w=None, dbar=0.0, cs=None):
        D = cfg.D
        self.cfg, self.f, self.P, self.dbar = cfg, f, P, dbar
        self.qp = None if cs is None else (cs.Ax, cs.Az, cs.b, cs.Cg, cs.M, cs.N)
        self.wbar = float(np.sqrt(max(np.linalg.eigvalsh(P).max(), 0.0)))
        self.has, self.hd = self.wbar > 1e-13, dbar > 0
        self.n = D + int(self.has) + int(self.hd)
        self.iy, self.idd, self.DW, NN = D, D + int(self.has), weight(cfg, w), self.n + 1
        self.Q = []
        if self.has:
            M = np.zeros((NN, NN))
            M[:D, :D], M[self.iy, self.iy] = P / self.wbar ** 2, -1.0
            self.Q.append(M)
        if self.hd:
            M = np.zeros((NN, NN))
            M[self.idd, self.idd], M[-1, -1] = -1.0, 1.0
            self.Q.append(M)
        self.Fb, self.bb = np.hstack([cfg.F_box, np.zeros((2 * D, self.n - D))]), cfg.b_box
        self.prod = [prod(self.Fb[i], self.bb[i], self.Fb[i + D], self.bb[i + D]) for i in range(D)]

    def extra(self):
        """Extra linear constraints on the auxiliary variables (y', d')."""
        F, b, e = [], [], np.eye(self.n)
        if self.has:
            F += [e[self.iy], -e[self.iy]]
            b += [np.sqrt(self.cfg.R2_max)] * 2
        if self.hd:
            F += [e[self.idd], -e[self.idd]]
            b += [1.0] * 2
        return np.array(F).reshape(-1, self.n), np.array(b)

    def mults(self, F, b, pairs):
        """Quadratic forms of the S-procedure multipliers (eq. (9)) for the cell {F z <= b}."""
        NN = self.n + 1
        return [lin(f, x, NN) for f, x in zip(F, b)] + self.prod + self.Q + ([prod(F[i], b[i], F[j], b[j]) for i in range(len(F)) for j in range(i, len(F))] if pairs else [])


def form(g, Tm, NN):
    """Quadratic form of V_g(Tm [z; 1])."""
    e = np.zeros(NN)
    e[-1] = 1.0
    q = np.outer(Tm.T @ g["h"], e)
    M = Tm.T @ g["H"] @ Tm + 0.5 * (q + q.T) + g["c"] * np.outer(e, e)
    return 0.5 * (M + M.T)


def margin(dm, M0, F, b, level=None):
    """Normalized margin of the cell LMI (a posteriori eigenvalue); > 0: certified. A thin cell that fails is retried on larger cells that contain it."""
    best = _margin(dm, M0, F, b, level)
    if best <= MARGIN_MIN:
        for b2 in wider(F, b):
            best = max(best, _margin(dm, M0, F, b2, level))
            if best > MARGIN_MIN:
                break
    return best


def _margin(dm, M0, F, b, level):
    """Margin of one cell; tries linear multipliers first, then products."""
    Tm = cell_scale(F, b)
    if Tm is None:
        return -np.inf
    M0t = Tm.T @ M0 @ Tm
    M0t = 0.5 * (M0t + M0t.T) / max(np.abs(M0t).max(), 1e-300)
    best = -np.inf
    for pairs in (False, True):
        Mt = [normalize(Tm.T @ M @ Tm) for M in dm.mults(F, b, pairs) + ([level] if level is not None else [])]
        r = sdp(M0t, Mt, np.eye(len(M0t)), 1.0)
        if r is not None:
            best = max(best, -max_eigval(M0t + sum(x * M for x, M in zip(r[1], Mt))))
        if best > 1e-2:
            break
    return best


def origin_margin(dm, M0):
    """Origin cell (homogeneous form): largest alpha with M0 + alpha I <= 0."""
    n = dm.n
    Ms = [m[:n, :n] for m in dm.Q]
    r = sdp(M0[:n, :n], Ms, np.eye(n), 1e3) if Ms else (0.0, [])
    return -np.inf if r is None else -max_eigval(M0[:n, :n] + sum((x * M for x, M in zip(r[1], Ms)), np.zeros((n, n))))


def bound_QP(dm, F, b):
    """Lower bound of U on {F z <= b} from the joint QP in (z, z_QP); inf if the set is empty, 0 if there is no bound.
    On a very thin set the solver may return no solution or declare it empty: the bound is then computed on slightly larger sets that contain it, so it stays valid, and "empty" is accepted only if a larger set is empty too.
    """
    for q in (0.0, 1e-7, 1e-6, 1e-5):
        c = _bound_QP(dm, F, b + q)
        if 0 < c < np.inf or (q > 0 and c == np.inf):
            return c
    return 0.0


def _bound_QP(dm, F, b):
    """Joint QP on one set."""
    Ax, Az, bq, Cg, M, N = dm.qp
    D, n, nz = dm.cfg.D, dm.n, Az.shape[1]
    G = np.hstack([M, np.zeros((M.shape[0], n - D)), N])
    H = 2 * G.T @ Cg @ G
    H[:D, :D] += 2 * dm.DW
    A = np.vstack([np.hstack([Ax, np.zeros((len(Ax), n - D)), Az]), np.hstack([F, np.zeros((len(F), nz))])])
    s = clarabel.DefaultSolver(sp.csc_matrix(np.triu(0.5 * (H + H.T))), np.zeros(n + nz), sp.csc_matrix(A), np.r_[bq, b], [clarabel.NonnegativeConeT(len(A))], AJ).solve()
    st = str(s.status)
    if st == "PrimalInfeasible":
        return np.inf
    return 0.0 if st not in SOLVED else min(float(s.obj_val), float(s.obj_val_dual)) * (1 - 1e-5) - 1e-5


def bound_sdp(dm, MU, F, b):
    """Lower bound of U on {F z <= b} by SDP (inf if the set is empty)."""
    Tm = cell_scale(F, b)
    if Tm is None:
        x, r = cheb(F, b)
        return np.inf if (x is None or r < -10 * TOL_LP) else 0.0
    E = np.zeros_like(MU)
    E[-1, -1] = 1.0
    Ut, r = Tm.T @ MU @ Tm, None
    for pairs in (True, False):
        Ms = [normalize(Tm.T @ M @ Tm) for M in dm.mults(F, b, pairs)]
        r = sdp(-Ut, Ms, E, 1e4)
        if r is not None:
            break
    if r is None:
        return 0.0
    L = Ut - r[0] * E - sum(x * M for x, M in zip(r[1], Ms))
    c = r[0] + min(0.0, float(np.linalg.eigvalsh(0.5 * (L + L.T)).min())) * (1 + len(F) ** 2)
    return np.inf if c > 5e3 else c                                 # above every value of U in the domain: the set is empty


def bound_U(dm, MU, F, b):
    """Lower bound of U on {F z <= b}: the larger of the SDP and QP bounds."""
    c = bound_sdp(dm, MU, F, b)
    return max(c, bound_QP(dm, F, b)) if dm.qp is not None else c


def light(law):
    """Law reduced to what the worker processes need."""
    return {"hk": law["hk"], "dk": law["dk"], "regions": [{k: g[k] for k in ("F", "b", "H", "h", "c")} for g in law["regions"]]}


def next_regions(dm, reg):
    """Affine map of the next window, xi+ = A z + m, for a law region."""
    cfg, D, n = dm.cfg, dm.cfg.D, dm.n
    col = np.zeros((D, n + 1))
    col[:, :D] = cfg.SH + np.outer(np.eye(D)[cfg.IU], reg["k"]) + np.outer(np.eye(D)[cfg.IY], dm.f)
    if dm.has:
        col[cfg.IY, dm.iy] = dm.wbar
    if dm.hd:
        col[cfg.IU, dm.idd] = dm.dbar
    col[cfg.IU, n] += reg["c"]
    return col[:, :n], col[:, n]


def task(a):
    """One piece (law region x region C_i of V): cells of (D'), levels c_Y and c_I of the output tests and LP slacks."""
    ir, reg, i, law, dm = a
    cfg, Ci, n, NN, D = dm.cfg, law["regions"][i], dm.n, dm.n + 1, dm.cfg.D
    Fe, be = dm.extra()
    pad = lambda F: np.hstack([F, np.zeros((len(F), n - D))])
    F1, b1 = row_norm(np.vstack([pad(reg["F"]), pad(Ci["F"]), dm.Fb, Fe]), np.r_[reg["b"], Ci["b"], dm.bb, be])
    _, rad, b1 = cheb_solid(F1, b1)
    if rad <= 0:
        return {"cell_list": [], "c_Y": np.inf, "c_I": np.inf, "sl_Y": np.inf, "sl_I": np.inf, "thin": thin([rad])}
    F1, b1 = no_net(F1, b1)
    U = form(Ci, np.hstack([np.eye(D), np.zeros((D, n - D + 1))]), NN)
    U[:D, :D] += dm.DW
    A, m = next_regions(dm, reg)
    c_Y = c_I = sl_Y = sl_I = np.inf
    for sg, lim in ((1, cfg.y_max), (-1, -cfg.y_inf)):
        q = lim - lp_max(sg * A[cfg.IY], F1, b1) - sg * m[cfg.IY]
        if q < -1e-9:
            c_Y = min(c_Y, bound_U(dm, U, *row_norm(np.vstack([F1, -sg * A[cfg.IY]]), np.r_[b1, sg * m[cfg.IY] - lim])))
        else:
            sl_Y = min(sl_Y, q)
    for h, d in zip(law["hk"], law["dk"]):
        hA = h @ A
        if np.linalg.norm(hA) > 1e-12 and np.any(np.all(np.abs(dm.Fb - hA / np.linalg.norm(hA)) < 1e-9, axis=1)) and abs(h @ m) < 1e-12 and np.any(np.all(np.abs(cfg.F_box - h / np.linalg.norm(h)) < 1e-9, axis=1)):
            continue
        q = d - lp_max(hA, F1, b1) - float(h @ m)
        if q < -1e-8:
            c_I = min(c_I, bound_U(dm, U, *row_norm(np.vstack([F1, -hA]), np.r_[b1, float(h @ m) - d])))
        else:
            sl_I = min(sl_I, q)
    Wp, cell_list, out = np.hstack([A, m[:, None]]), [], []
    for j, Cj in enumerate(law["regions"]):
        F, b = row_norm(np.vstack([F1, Cj["F"] @ A]), np.r_[b1, Cj["b"] - Cj["F"] @ m])
        _, rad, b = cheb_solid(F, b)
        if rad <= 0:
            out.append(rad)
            continue
        F, b = no_net(F, b)
        M0 = form(Cj, Wp, NN) + Wp.T @ dm.DW @ Wp - U
        cell_list.append({"M0": 0.5 * (M0 + M0.T), "F": F, "b": b, "U": U, "rad": rad, "ir": ir, "i": i, "j": j, "sat": bool(np.linalg.norm(reg["k"]) < 1e-9),
                    "orig": bool(np.all(b >= -1e-10)) and np.abs(M0[-1]).max() < 1e-9 and not dm.hd})
    return {"cell_list": cell_list, "c_Y": c_Y, "c_I": c_I, "sl_Y": sl_Y, "sl_I": sl_I, "thin": thin(out)}


def t_margin(a):
    """Margin of one cell (worker)."""
    c, dm, nv = a
    if c["orig"]:
        return origin_margin(dm, c["M0"])
    E = None
    if nv is not None:
        E = -c["U"].copy()
        E[-1, -1] += nv
    return margin(dm, c["M0"], c["F"], c["b"], E)


def t_alpha(a):
    """Largest alpha with U+ <= U - alpha |xi|^2 on one cell."""
    c, dm = a
    if c["orig"]:
        return origin_margin(dm, c["M0"])
    Id = np.zeros_like(c["M0"])
    Id[:dm.cfg.D, :dm.cfg.D] = np.eye(dm.cfg.D)
    r = sdp(c["M0"], dm.mults(c["F"], c["b"], True), Id, 1e3)
    return -np.inf if r is None else r[0]


def t_bound(a):
    """Lower bound of U on one cell (worker)."""
    c, dm = a
    return bound_U(dm, c["U"], c["F"], c["b"])


def cells(law, regs, dm, pool):
    """All cells of a law and the levels c_Y, c_I of (Y) and (I)."""
    lg = light(law)
    rs = pool.map(task, [(k, g, i, lg, dm) for k, g in enumerate(regs) for i in range(len(lg["regions"]))], chunksize=1)
    return [c for x in rs for c in x["cell_list"]], {**{k: min(x[k] for x in rs) for k in ("c_Y", "c_I", "sl_Y", "sl_I")}, **join_thin(rs)}


def evaluate(law, regs, dm, pool, M=None, cs=None, a0=None, margins=True, w=None):
    """Largest c with (D'), (Y), (I) on the box, X and {U <= c} (bisection); margins at c_cert = 0.995 c (Theorem 1)."""
    t0 = time.time()
    cell_list, ex = cells(law, regs, dm, pool)
    mg = np.array(pool.map(t_margin, [(c, dm, None) for c in cell_list], chunksize=2)) if cell_list else np.zeros(0)
    bad = [k for k in range(len(cell_list)) if mg[k] <= MARGIN_MIN]
    fin = [k for k in range(len(cell_list)) if cell_list[k]["rad"] < 1e-6]
    res = {"W": dm.DW, "cells": len(cell_list), "cells_thin_1e-6": len(fin), "fail_without_level": len(bad), "c_Y": ex["c_Y"], "c_I": ex["c_I"], "slack_LP_Y_min": ex["sl_Y"], "slack_LP_I_min": ex["sl_I"], **{k: x for k, x in ex.items() if k.startswith("discarded")},
           "alpha_origin": min((mg[k] for k in range(len(cell_list)) if cell_list[k]["orig"]), default=None), "radius_min": min((c["rad"] for c in cell_list), default=None)}
    c_hi, lim = min(ex["c_Y"], ex["c_I"]), "Y" if ex["c_Y"] <= ex["c_I"] else "I"
    if any(cell_list[k]["orig"] for k in bad):
        return {**res, "c": 0.0, "limited_by": "origin", "area": 0.0, "over_X0": 0.0, "time_s": round(time.time() - t0, 1)}
    c_s = c_hi
    if bad:
        lo_c = pool.map(t_bound, [(cell_list[k], dm) for k in bad], chunksize=1)
        ok = lambda c: all(x > MARGIN_MIN for x in pool.map(t_margin, [(cell_list[k], dm, c) for k, l in zip(bad, lo_c) if l < c], chunksize=1))
        hi_f = min(c_hi, 1e4)
        if not ok(hi_f):
            lo, hi, lim = max(min(lo_c), 0.0), hi_f, "D'"
            for _ in range(12):
                if hi - lo < 0.01 * hi:
                    break
                md = 0.5 * (lo + hi)
                lo, hi = (md, hi) if ok(md) else (lo, md)
            c_s = lo
    c_s = float(min(c_s, 1e4))
    c_c = 0.995 * c_s
    res.update({"c": c_s, "c_cert": c_c, "limited_by": lim, "fail_saturated": int(sum(cell_list[k]["sat"] for k in bad))})
    if margins and c_s > 0:
        cu = np.array(pool.map(t_bound, [(c, dm) for c in cell_list], chunksize=2))
        den = [k for k in range(len(cell_list)) if cu[k] <= c_c or cell_list[k]["orig"]]
        mn = dict(zip(den, pool.map(t_margin, [(cell_list[k], dm, c_c) for k in den], chunksize=1)))
        mn = {k: x if cell_list[k]["orig"] else max(x, mg[k]) for k, x in mn.items()}
        mm = min((mn[k] for k in den if not cell_list[k]["orig"]), default=np.inf)
        res.update({"cells_inside": len(den), "thin_inside": int(sum(cell_list[k]["rad"] < 1e-6 for k in den)), "U_min_of_thin": float(min((cu[k] for k in fin), default=np.inf)),
                    "margin_LMI_min": float(mm), "margin_LMI_min_over_tol": float(mm / TOL_SDP)})
    if M is not None and c_s > 0:
        res["area"] = area_fraction(c_c, dm.DW, M)
    if cs is not None and c_s > 0 and a0 is not None:
        res["over_X0"] = state_area(cs, c_c, w)[0] / a0
    res["time_s"] = round(time.time() - t0, 1)
    return res
