"""Process disturbance y_k = F_0 xi_k + e_k, |e_k| <= ebar, with bounded output noise in the data and, optionally, in the loop (u_k = pi(xi_k) + d_k, |d_k| <= dbar).

Data: |y~ - F_0 xi~| <= vbar + ebar + ||f_y||_omega, so F_0 stays in the set of Lemma 2 with vbar + ebar instead of vbar.
Loop: xi+ is affine in (F xi, d, e) and U is convex, so the conditions for all F in the polytope, |d| <= dbar and |e| <= ebar hold if and only if they hold
at the vertices F_v and the corners (+-dbar, +-ebar); there each cell is a nominal cell with a shifted next window. Conditions on S_c, with gamma = mu (dbar^2 + ebar^2):
  |F_v xi| <= ybar - ebar,  xi+ in X,  U(xi+) <= U(xi) - alpha |xi|^2 + gamma,
and the ultimate bound c_min = max {U - alpha |xi|^2 + gamma : alpha |xi|^2 <= gamma}.
"""
import itertools
import time

import numpy as np

from .config import EMPTY_RADIUS, MARGIN_MIN
from .data import noise
from .deepc import U_fun, samples
from .laws import law_of
from .online_noise import t_last
from .optim import cell_scale, cheb_solid, join_thin, lp_max, row_norm, sdp, thin, wider
from .plant import simulate_open_loop
from .verification import bound_QP, bound_sdp, form, light
from .vertices import _L, _margin, _piece

ALPHAS = (0.05, 0.1, 0.2, 0.3, 0.45, 0.6, 0.8, 0.9)


def experiments_disturbed(cfg, ebar, rng_seed):
    """The experiments of data.experiments (same inputs and initial states) with a uniform process disturbance |e_k| <= ebar in the equation of the output."""
    rng, dis, U, Y, T = np.random.default_rng(cfg.data_seed), np.random.default_rng(10000 + rng_seed), [], [], cfg.T
    for _ in range(cfg.q_e):
        x0, u = rng.uniform(-cfg.amp_x0, cfg.amp_x0, cfg.A.shape[0]), rng.uniform(-cfg.amp_u, cfg.amp_u, cfg.samples)
        y = simulate_open_loop(cfg, x0, u)
        for t in range(T, cfg.samples):
            y[t] = cfg.f_true @ np.r_[u[t - T:t], y[t - T:t]] + dis.uniform(-ebar, ebar)
        U.append(u)
        Y.append(y)
        rng.uniform(0.0, 0.0, cfg.samples)
    return np.array(U), np.array(Y)


def data(cfg, v, ebar, rng_seed):
    """Inputs and noisy outputs of one realization."""
    U, Y = experiments_disturbed(cfg, ebar, rng_seed)
    return U, noise(Y, v, rng_seed)


def _cells(a, need=None):
    """Cells of one piece (law region x region i of V) at all vertices and corners: yields (key, F, b, M0) with M0 the form of U(xi+) - U(xi); need: indices j to visit."""
    reg, Ci, law, dm, Fv, (dbar, ebar), F1, b1, P, U = a
    cfg, D = dm.cfg, dm.cfg.D
    A0, m0, ey, eu = cfg.SH + np.outer(np.eye(D)[cfg.IU], reg["k"]), np.zeros(D), np.eye(D)[cfg.IY], np.eye(D)[cfg.IU]
    m0[cfg.IU] = reg["c"]
    Yv = P @ Fv.T
    for j, Cj in enumerate(law["regions"]):
        FA, hy, hu = Cj["F"] @ A0, Cj["F"][:, cfg.IY], Cj["F"][:, cfg.IU]
        base = P @ FA.T
        lo, hi = np.empty((len(hy), len(Fv))), np.empty((len(hy), len(Fv)))
        for r in range(len(hy)):
            z = base[:, r][:, None] + hy[r] * Yv
            lo[r], hi[r] = z.min(0), z.max(0)
        for sd in ((-1, 1) if dbar > 0 else (0,)):
            for se in ((-1, 1) if ebar > 0 else (0,)):
                m = m0 + sd * dbar * eu + se * ebar * ey
                r0 = Cj["F"] @ m - Cj["b"]
                for v in np.where(~np.any(lo + r0[:, None] > EMPTY_RADIUS, axis=0))[0]:
                    keep = np.where(hi[:, v] + r0 > -1e-12)[0]
                    F, b = row_norm(np.vstack([F1, FA[keep] + np.outer(hy[keep], Fv[v])]), np.r_[b1, -r0[keep]])
                    W = np.hstack([A0 + np.outer(ey, Fv[v]), m[:, None]])
                    M0 = form(Cj, W, D + 1) + W.T @ dm.DW @ W - U
                    yield (j, tuple(keep)), F, b, 0.5 * (M0 + M0.T)


def _start(a):
    """Common data of a piece, or its inradius if it is discarded."""
    reg, i, law, dm, Fv, bars = a
    q = _piece(reg, law["regions"][i], dm.cfg)
    if isinstance(q, float):
        return q
    F1, b1, P = q
    if P is None:
        P = np.array(list(itertools.product(*[(-lp_max(-e, F1, b1), lp_max(e, F1, b1)) for e in np.eye(dm.cfg.D)])))       # corners of a box that contains the piece
    D, Ci = dm.cfg.D, law["regions"][i]
    U = form(Ci, np.hstack([np.eye(D), np.zeros((D, 1))]), D + 1)
    U[:D, :D] += dm.DW
    return reg, Ci, law, dm, Fv, bars, F1, b1, P, U


def t_levels(a):
    """(Y) and (I) on one piece at all vertices and corners: levels c_Y and c_I, and lower bound of U on the piece."""
    q = _start(a)
    if isinstance(q, float):
        return {"c_Y": np.inf, "c_I": np.inf, "U_min": np.inf, "thin": thin([q])}
    reg, Ci, law, dm, Fv, (dbar, ebar), F1, b1, P, U = q
    cfg, D = dm.cfg, dm.cfg.D

    def low(F, b):
        F, b = row_norm(F, b)
        x = bound_QP(dm, F, b)
        return x if x > 1e-2 else max(x, bound_sdp(dm, U, F, b))
    A0, m, Yv, c_Y, c_I = cfg.SH + np.outer(np.eye(D)[cfg.IU], reg["k"]), np.zeros(D), P @ Fv.T, np.inf, np.inf
    m[cfg.IU] = reg["c"]
    for sg, lim in ((1, cfg.y_max - ebar), (-1, -cfg.y_inf - ebar)):
        for v in np.where((sg * Yv).max(0) > lim + 1e-9)[0]:
            c_Y = min(c_Y, low(np.vstack([F1, -sg * Fv[v]]), np.r_[b1, -lim]))
    for h, d in zip(law["hk"], law["dk"]):
        base, s = P @ (A0.T @ h) + float(h @ m), d - abs(h[cfg.IY]) * ebar - abs(h[cfg.IU]) * dbar
        for v in np.where((base[:, None] + h[cfg.IY] * Yv).max(0) > s + 1e-8)[0]:
            c_I = min(c_I, low(np.vstack([F1, -(A0.T @ h + h[cfg.IY] * Fv[v])]), np.r_[b1, float(h @ m) - s]))
    return {"c_Y": c_Y, "c_I": c_I, "U_min": low(F1, b1), "thin": thin([])}


def _shift(M0, alpha, gamma, D):
    M = M0.copy()
    M[:D, :D] += alpha * np.eye(D)
    M[-1, -1] -= gamma
    return M


def t_gamma(a):
    """Smallest gamma of one piece for the given alpha on {U <= c}: largest over its cells, with multipliers reused between vertices."""
    a, alpha, c, gamma = a
    q = _start(a)
    if isinstance(q, float):
        return 0.0
    dm, U = q[3], q[-1]
    D, Pr, level, memo = dm.cfg.D, np.array(dm.prod), -U.copy(), {}
    level[-1, -1] += c
    E = np.zeros((D + 1, D + 1))
    E[-1, -1] = 1.0
    for key, F, b, M0 in _cells(q):
        M = _shift(M0, alpha, gamma, D)
        E0, done = np.hstack([-F, b[:, None]]), False
        for Tm, mult in memo.get(key, []):
            if np.linalg.eigvalsh(Tm.T @ _L(E0, Pr, mult, M, level) @ Tm).max() <= 0:
                done = True
                break
        if done:
            continue
        _, r, b = cheb_solid(F, b)
        if r <= 0:
            continue
        r = None
        for b2 in [b] + wider(F, b):
            Tm = cell_scale(F, b2)
            if Tm is None:
                continue
            nf, Mt = len(F), Tm.T @ _shift(M0, alpha, 0.0, D) @ Tm
            s0 = max(np.abs(Mt).max(), 1e-300)
            Ms = [Tm.T @ x @ Tm for x in dm.mults(F, b2, True) + [level]]
            es = np.array([max(np.abs(x).max(), 1e-300) for x in Ms])
            r = sdp(0.5 * (Mt + Mt.T) / s0, [x / e for x, e in zip(Ms, es)], E, 0.0)
            if r is not None:
                break
        if r is None:
            return np.inf
        g = -r[0] * s0
        if g > gamma:
            gamma = 1.02 * g + 1e-12
        lam, iu = r[1] / es * s0, np.triu_indices(nf)
        Lam = np.zeros((nf, nf))
        Lam[iu] = lam[nf + D:nf + D + len(iu[0])]
        memo.setdefault(key, []).insert(0, (Tm, (lam[:nf], lam[nf:nf + D], Lam, lam[-1])))
        del memo[key][6:]
    return gamma


def t_verify(a):
    """Validation of one piece with (alpha, gamma) fixed: number of cells, smallest normalized margin and discarded cells."""
    a, alpha, c, gamma = a
    q = _start(a)
    if isinstance(q, float):
        return {"cells": 0, "margin": np.inf, "thin": thin([q])}
    dm, U = q[3], q[-1]
    D, Pr, level, memo, n, mg, out = dm.cfg.D, np.array(dm.prod), -U.copy(), {}, 0, np.inf, []
    level[-1, -1] += c
    for key, F, b, M0 in _cells(q):
        m, r = _margin(_shift(M0, alpha, gamma, D), F, b, dm, level, memo, key, Pr, True)
        if m is None:
            out.append(r)
            continue
        n, mg = n + 1, min(mg, m)
    return {"cells": n, "margin": mg, "thin": thin(out)}


def certify(pool, law, regs, dm, Fv, ebar, dbar=0.0, alphas=ALPHAS):
    """Certificate with process disturbance (and online noise if dbar > 0) at the vertices Fv: level c, alpha, gamma and ultimate level c_min; certified if c_min < c."""
    t0, lg, cfg = time.time(), light(law), dm.cfg
    base = [(g, i, lg, dm, Fv, (dbar, ebar)) for g in regs for i in range(len(lg["regions"]))]
    lv = pool.map(t_levels, base, chunksize=1)
    c_Y, c_I = min(r["c_Y"] for r in lv), min(r["c_I"] for r in lv)
    c = 0.995 * min(c_Y, c_I, 1e4)
    res = {"ebar": ebar, "dbar": dbar, "vertices": len(Fv), "c_Y": c_Y, "c_I": c_I, "limited_by": "Y" if c_Y <= c_I else "I"}
    tasks = [x for x, r in zip(base, lv) if r["U_min"] <= c]
    from .memory_design import origin_region
    H, g0 = origin_region(law)["H"] + dm.DW, regs[int(np.argmin([np.inf if np.any(g["b"] < -1e-9) or abs(g["c"]) > 1e-9 else 0 for g in regs]))]
    As = (cfg.SH + np.outer(np.eye(cfg.D)[cfg.IU], g0["k"]))[None] + np.eye(cfg.D)[cfg.IY][None, :, None] * Fv[:, None, :]
    a0 = -float(np.linalg.eigvalsh(np.einsum("vji,jk,vkl->vil", As, H, As) - H)[:, -1].max())
    if a0 <= 0:
        return {**res, "certified": False, "reason": "origin", "c": 0.0, "time_s": round(time.time() - t0, 1)}
    best = None
    for fr in alphas:
        al = fr * a0
        g = max(pool.map(t_gamma, [(x, al, c, 0.0) for x in tasks], chunksize=1))
        if not np.isfinite(g):
            continue
        g = 1.1 * g + 1e-9
        cm = 1.001 * max(pool.map(t_last, [(q, cfg, dm.DW, al, g) for q in law["regions"]], chunksize=2))
        if best is None or cm < best["c_min"]:
            best = {"alpha": al, "alpha_over_origin": fr, "gamma": g, "mu": g / (ebar ** 2 + dbar ** 2), "c_min": cm, "radius_ball": float(np.sqrt(g / al))}
    if best is None or best["c_min"] >= c:
        return {**res, "certified": False, "reason": "c_min >= c", "c": c, "best": best, "time_s": round(time.time() - t0, 1)}
    vr = pool.map(t_verify, [(x, best["alpha"], c, best["gamma"]) for x in tasks], chunksize=1)
    mg = min(r["margin"] for r in vr)
    return {**res, **best, "certified": bool(mg > MARGIN_MIN), "c": c, "c_min_over_c": best["c_min"] / c, "alpha_origin": a0, "cells": sum(r["cells"] for r in vr), "margin_LMI_min": float(mg), **join_thin(vr + lv), "time_s": round(time.time() - t0, 1)}


def control(law, R, Fv, q, w, n=200000, rng_seed=5):
    """Sampling check of a certificate q: windows of S_c, vertices F_v and disturbances at random corners or inside; counts of violated conditions and largest U(xi+) - U(xi) + alpha |xi|^2 - gamma."""
    cfg, UU, rng, pol = law["cfg"], U_fun(law, w), np.random.default_rng(rng_seed), law_of(R, law)
    T, r = cfg.T, {"pairs": 0, "decrease": 0, "outside_X": 0, "y_outside": 0, "largest": -np.inf}
    while r["pairs"] < n:
        X = samples(law, 50000, rng, 0.5)
        U0 = UU(X)
        X, U0 = X[U0 <= q["c"]], U0[U0 <= q["c"]]
        s = lambda: np.where(rng.uniform(size=len(X)) < 0.7, rng.choice([-1.0, 1.0], len(X)), rng.uniform(-1, 1, len(X)))
        u, y = pol(X) + q["dbar"] * s(), np.einsum("ij,ij->i", X, Fv[rng.integers(0, len(Fv), len(X))]) + q["ebar"] * s()
        U1 = UU(np.column_stack([X[:, 1:T], u, X[:, T + 1:], y]))
        d = U1 - U0 + q["alpha"] * np.sum(X ** 2, 1) - q["gamma"]
        r["pairs"] += len(X)
        r["decrease"] += int(np.sum(~(d <= 1e-10)))
        r["outside_X"] += int(np.sum(~np.isfinite(U1)))
        r["y_outside"] += int(np.sum(np.abs(y) > cfg.y_max + 1e-9))
        r["largest"] = max(r["largest"], float(np.max(d)))
    return r


def simulate(law, R, c, c_min, ebar, v_on=0.0, mode="uniform", n=10000, steps=100, w=None):
    """True plant y_k = F_0 xi_k + e_k from n windows of S_c. mode 'uniform': e_k (and the online noise) uniform; 'adverse': e_k = +-ebar with the sign that gives the larger U(xi+), noise +-v_on."""
    cfg, rng, UU, pol = law["cfg"], np.random.default_rng(401), U_fun(law, w), law_of(R, law)
    T, X = cfg.T, samples(law, 60000, np.random.default_rng(301), 0.3)
    X = X[UU(X) <= c][:n]
    nu = (lambda m: rng.uniform(-v_on, v_on, m)) if mode == "uniform" else (lambda m: v_on * rng.choice([-1.0, 1.0], m))
    N = np.column_stack([nu(len(X)) for _ in range(T)])
    vy, sc, sm, inside, nodef, last = np.zeros(len(X), bool), np.zeros(len(X), bool), np.zeros(len(X), bool), UU(X) <= c_min, 0, []
    step = lambda y, u: np.column_stack([X[:, 1:T], u, X[:, T + 1:], y])
    for _ in range(steps):
        Xm = X.copy()
        Xm[:, T:] = np.clip(X[:, T:] + N, cfg.y_inf, cfg.y_max) if v_on > 0 else X[:, T:]
        u = pol(Xm)
        nodef += int(np.isnan(u).sum())
        u, y = np.nan_to_num(u), X @ cfg.f_true
        if mode == "uniform":
            y = y + rng.uniform(-ebar, ebar, len(X))
            X1 = step(y, u)
            Un = UU(X1)
        else:
            Xa, Xb = step(y + ebar, u), step(y - ebar, u)
            Ua, Ub = UU(Xa), UU(Xb)
            up = Ua >= Ub
            y, X1, Un = np.where(up, y + ebar, y - ebar), np.where(up[:, None], Xa, Xb), np.where(up, Ua, Ub)
        X, N = X1, np.column_stack([N[:, 1:], nu(len(X))])
        vy |= np.abs(y) > cfg.y_max + 1e-9
        sc |= ~(Un <= c + 1e-9)
        sm |= inside & ~(Un <= c_min + 1e-9)
        inside |= Un <= c_min
        last.append(float(Un.max()))
    return {"trajectories": len(X), "violates_y": int(vy.sum()), "exits_of_c": int(sc.sum()), "exits_of_c_min_after_enter": int(sm.sum()), "no_enter": int(np.sum(~inside)), "U_max_final": last[-1], "U_max_last_20": max(last[-20:]), "law_undefined": nodef}
