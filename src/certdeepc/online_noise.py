"""Online measurement noise (Proposition 1): u = law(measured xi), |error of u| <= dbar = v_on max ||K_y||_1. Per cell U+ <= U - alpha |xi|^2 + mu dbar^2;
ultimate set {U <= c_min} with c_min = max {U - alpha |xi|^2 + mu dbar^2 : alpha |xi|^2 <= mu dbar^2}.
"""
import time

import numpy as np

from .config import MARGIN_MIN, TOL_SDP
from .deepc import U_fun, samples
from .optim import cheb_solid, cell_scale, lin, row_norm, normalize, prod, sdp, wider
from .plant import step_windows
from .laws import law_of, regions_of
from .verification import Domain, cells, bound_U, form, margin, origin_margin, t_bound


def with_alpha(M0, alpha, mu_d2, D):
    """Cell form shifted by alpha |xi|^2 and mu dbar^2."""
    M = M0.copy()
    M[:D, :D] += alpha * np.eye(D)
    M[-1, -1] -= mu_d2
    return M


def t_mu(a):
    """Smallest mu dbar^2 of one cell at level c."""
    c, dm, nv, alpha = a
    for b in [c["b"]] + wider(c["F"], c["b"]):
        m = _mu(c, b, dm, nv, alpha)
        if np.isfinite(m):
            return m
    return np.inf


def _mu(c, b, dm, nv, alpha):
    """Smallest mu dbar^2 on {F z <= b}."""
    Tm = cell_scale(c["F"], b)
    if Tm is None:
        return np.inf
    M0t = Tm.T @ with_alpha(c["M0"], alpha, 0.0, dm.cfg.D) @ Tm
    E = np.zeros_like(M0t)
    E[-1, -1] = 1.0
    level = -c["U"].copy()
    level[-1, -1] += nv
    r = sdp(0.5 * (M0t + M0t.T), [normalize(Tm.T @ M @ Tm) for M in dm.mults(c["F"], b, True) + [level]], E, 0.0)
    return np.inf if r is None else max(-r[0], 0.0)


def t_mar(a):
    """Margin of one cell with online noise (worker)."""
    c, dm, nv, alpha, mu_d2 = a
    level = -c["U"].copy()
    level[-1, -1] += nv
    return margin(dm, with_alpha(c["M0"], alpha, mu_d2, dm.cfg.D), c["F"], c["b"], level)


def t_last(a):
    """Upper bound of U - alpha |xi|^2 + mu d2 on C_i, the box and the ball alpha |xi|^2 <= mu d2."""
    Ci, cfg, DW, alpha, mu_d2 = a
    D = cfg.D
    F, b = row_norm(np.vstack([Ci["F"], cfg.F_box]), np.r_[Ci["b"], cfg.b_box])
    r2 = mu_d2 / alpha
    if max(0.0, -b.min()) > np.sqrt(r2):
        return -np.inf
    U = form(Ci, np.hstack([np.eye(D), np.zeros((D, 1))]), D + 1)
    U[:D, :D] += DW - alpha * np.eye(D)
    U[-1, -1] += mu_d2
    S = np.diag(np.r_[np.full(D, np.sqrt(r2)), 1.0])
    E = np.zeros((D + 1, D + 1))
    E[-1, -1] = 1.0
    Ms = [np.diag(np.r_[-np.ones(D), 1.0])] + [normalize(S @ lin(f, x, D + 1) @ S) for f, x in zip(F, b)]
    Ut = S @ U @ S
    e = np.abs(Ut).max()
    r = sdp(Ut / e, Ms, E, 0.0)
    if r is None:
        return np.inf
    L = Ut / e + r[0] * E + sum(x * M for x, M in zip(r[1], Ms))
    return e * (-r[0] + 2 * max(0.0, float(np.linalg.eigvalsh(L).max())))


class _DomXi:
    Q, qp = [], None

    def __init__(self, cfg):
        self.n = D = cfg.D
        self.prod = [prod(cfg.F_box[i], cfg.b_box[i], cfg.F_box[i + D], cfg.b_box[i + D]) for i in range(D)]

    def mults(self, F, b, pairs):
        """Quadratic forms of the multipliers in xi only."""
        NN = self.n + 1
        return [lin(f, x, NN) for f, x in zip(F, b)] + self.prod + ([prod(F[i], b[i], F[j], b[j]) for i in range(len(F)) for j in range(i, len(F))] if pairs else [])


def domain_margin_c(law, dm, v_on):
    """DeePC law: largest c such that {U <= c} plus the noise stays in X."""
    cfg, c = dm.cfg, np.inf
    D, T, dx = cfg.D, cfg.T, _DomXi(cfg)
    for h, d in zip(law["hk"], law["dk"]):
        hy = float(np.abs(h[T:]).sum())
        if hy < 1e-9 or np.any(np.all(np.abs(cfg.F_box - h / np.linalg.norm(h)) < 1e-6, axis=1)):
            continue
        for g in law["regions"]:
            F, b = row_norm(np.vstack([g["F"], cfg.F_box, -h]), np.r_[g["b"], cfg.b_box, v_on * hy - d])
            _, r, b = cheb_solid(F, b)
            if r <= 0:
                continue
            U = form(g, np.hstack([np.eye(D), np.zeros((D, 1))]), D + 1)
            U[:D, :D] += dm.DW
            c = min(c, next((x for x in (bound_U(dx, U, F, b + q) for q in (0.0, 1e-6, 1e-5, 1e-4)) if x > 0), 0.0))    # 0: the solver found no bound; a slightly larger set gives a valid one
    return c


def certify(pool, cs, law, R, tb, v_on, alphas=(0.1, 0.25, 0.4, 0.55, 0.7, 0.85), w=None):
    """Certificate with online noise for a network R, or for the DeePC law if R is None (if its domain leaves no margin, the measured window is projected to X and dbar is doubled)."""
    t0, cfg, regs = time.time(), cs.cfg, regions_of(R, law)
    kn = [float(np.abs(g["k"][cfg.T:]).sum()) for g in regs]
    fac, dm0, cd = 1.0, Domain(cfg, tb["f"], tb["P"], w, cs=cs), None
    if R is None:
        cd = domain_margin_c(law, dm0, v_on)
        fac = 2.0 if cd < 37.0 else 1.0
    dbar = fac * v_on * max(kn)
    dm = Domain(cfg, tb["f"], tb["P"], w, dbar=dbar, cs=cs)
    cell_list, ex = cells(law, regs, dm, pool)
    a_or = min(origin_margin(dm0, c["M0"]) for c in cells(law, regs, dm0, pool)[0] if c["orig"])
    result = {"W": dm.DW, "v_on": v_on, "dbar": dbar, "K_y_norm1": max(kn), "cells": len(cell_list), "alpha_origin_without_d": a_or, "factor_dbar": fac, "c_by_domain_of_law": cd, **ex}
    if a_or <= 0:
        return {**result, "certified": False, "reason": "origin without d", "time_s": round(time.time() - t0, 1)}
    c = 0.995 * min(ex["c_Y"], ex["c_I"])
    if R is None and fac == 1.0:
        c = min(c, 0.995 * cd)
    cu, best_q, den = np.array(pool.map(t_bound, [(x, dm) for x in cell_list], chunksize=2)), None, []
    for _ in range(12):
        den, best_q = [x for x, q in zip(cell_list, cu) if q <= c], None
        for fr in alphas:
            al = fr * a_or
            mus = pool.map(t_mu, [(x, dm, c, al) for x in den], chunksize=1)
            if not np.all(np.isfinite(mus)):
                continue
            mu_d2 = 1.25 * max(mus) + 1e-8
            ci = max(pool.map(t_last, [(g, cfg, dm.DW, al, mu_d2) for g in law["regions"]], chunksize=2))
            if best_q is None or ci < best_q["c_inv"]:
                best_q = {"alpha": al, "fraction_alpha": fr, "mu_dbar2": mu_d2, "mu": mu_d2 / dbar ** 2, "c_inv": ci, "radius_ball": float(np.sqrt(mu_d2 / al))}
        if best_q is not None and best_q["c_inv"] < 0.9 * c:
            break
        c *= 0.8
    else:
        return {**result, "certified": False, "reason": "c_inv >= 0.9 c", "c": c, "best_q": best_q, "time_s": round(time.time() - t0, 1)}
    mg = np.array(pool.map(t_mar, [(x, dm, c, best_q["alpha"], best_q["mu_dbar2"]) for x in den], chunksize=1))
    cmin = 1.001 * best_q["c_inv"]
    result.update({"certified": bool(mg.min() > MARGIN_MIN and cmin < c), "c": c, "c_min": cmin, "c_min_over_c": cmin / c, **best_q, "cells_inside": len(den),
                "margin_LMI_min": float(mg.min()), "margin_LMI_min_over_tol": float(mg.min() / TOL_SDP), "time_s": round(time.time() - t0, 1)})
    return result


def simulate(law, R, c, cmin, tb, v_on, mode="uniform", n=10000, steps=100, w=None):
    """True plant with noise on every output sample (a measurement keeps its noise while it is in the window); mode 'adverse': +-v_on."""
    cfg, rng, UU, pol = law["cfg"], np.random.default_rng(401), U_fun(law, w), law_of(R, law)
    T, X = cfg.T, samples(law, 60000, np.random.default_rng(301), 0.3)
    X = X[UU(X) <= c][:n]
    noise = (lambda m: rng.uniform(-v_on, v_on, m)) if mode == "uniform" else (lambda m: v_on * rng.choice([-1.0, 1.0], m))
    Ym, x = X[:, T:] + np.column_stack([noise(len(X)) for _ in range(T)]), X @ cfg.S_x.T
    vy, vu, sc, sm, inside = (np.zeros(len(X), bool) for _ in range(5))
    t_in, hist, nodef, outside = np.full(len(X), -1), [], 0, 0
    for p in range(steps):
        u = pol(np.column_stack([X[:, :T], np.clip(Ym, cfg.y_inf, cfg.y_max) if R is None or R["layers"] else Ym]))
        nodef += int(np.isnan(u).sum())
        u = np.nan_to_num(u)
        outside += int(np.sum(np.abs(x @ cfg.C[0] - X @ tb["f"]) > np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", X, tb["P"], X), 0)) + 1e-9))
        x, X, y = step_windows(cfg, x, X, u)
        Ym = np.column_stack([Ym[:, 1:], y + noise(len(X))])
        Un = UU(X)
        vy |= (y > cfg.y_max + 1e-9) | (y < cfg.y_inf - 1e-9)
        vu |= np.abs(u) > cfg.u_max + 1e-9
        sc |= ~(Un <= c + 1e-9)
        sm |= inside & ~(Un <= cmin + 1e-9)
        new = ~inside & (Un <= cmin)
        t_in[new] = p + 1
        inside |= new
        hist.append(np.r_[Un[:3], np.max(Un), np.median(Un)])
    return {"trajectories": len(X), "violates_y": int(vy.sum()), "violates_u": int(vu.sum()), "exits_of_c": int(sc.sum()), "exits_of_c_min_after_enter": int(sm.sum()), "no_enter": int(np.sum(~inside)),
            "step_of_input_max": int(t_in.max()), "U_max_final": float(hist[-1][3]), "law_undefined": nodef, "outside_of_pset": outside}, np.array(hist)
