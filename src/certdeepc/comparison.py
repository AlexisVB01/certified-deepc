"""Comparisons: Theorem 1 of Zhang-Coulson-Xu (own reimplementation), a common piecewise-quadratic V with the predictor set, and MPC with the estimated model.
Also the search for counterexamples and violation counts on the true plant.
"""
import cvxpy as cp
import numpy as np
from scipy.optimize import linprog

from .closure import vertices_volume
from .data import experiments, windows
from .deepc import Case, U_fun, V_law, samples
from .optim import cheb, no_net, row_norm
from .plant import step_windows
from .laws import law_of, regions

EPSD, MARGIN = 1e-6, 1e-6
MARGIN_ZCX = 1e-7


def dynamics(cfg, f):
    """Window dynamics xi+ = A xi + B u with y_k = f xi."""
    A = cfg.SH.copy()
    A[cfg.IY] = f
    return A, np.eye(cfg.D)[:, [cfg.IU]]


def area_ellipse(cfg, P, g=1.0):
    """Area of the projection of {xi'P xi <= g} to the state plane."""
    return float(np.pi * np.sqrt(np.linalg.det(g * cfg.S_x @ np.linalg.inv(P) @ cfg.S_x.T)))


def ellipse_level(P, rows, betas):
    """Largest level of xi'P xi inside the slabs |f xi| <= beta."""
    Pi = np.linalg.inv(P)
    return float(min(b ** 2 / (f @ Pi @ f) for f, b in zip(rows, betas)))


def _solve(pr):
    try:
        pr.solve(solver=cp.CLARABEL)
    except cp.error.SolverError:
        pass


def local_robust(cfg, k, f, Pt):
    """V = xi'P xi: max log det P^-1 with robust decrease over the predictor set inside |k xi| <= cap and the box."""
    D, (A, B) = cfg.D, dynamics(cfg, f)
    Ac, Lt = A + B @ k[None, :], np.linalg.cholesky(Pt + 1e-18 * np.eye(D)).T
    Q, tau, e = cp.Variable((D, D), symmetric=True), cp.Variable(nonneg=True), np.eye(D)[cfg.IY][:, None]
    M = cp.bmat([[(1 - 1e-4) * Q, Q @ Ac.T, Q @ Lt.T], [Ac @ Q, Q - tau * (e @ e.T), np.zeros((D, D))], [Lt @ Q, np.zeros((D, D)), tau * np.eye(D)]])
    rows, betas = np.vstack([k, np.eye(D)]), np.r_[cfg.cap, cfg.box_sup]
    _solve(cp.Problem(cp.Maximize(cp.log_det(Q)), [0.5 * (M + M.T) >> 1e-10 * np.eye(3 * D)] + [cp.quad_form(x / b, Q) <= 1 for x, b in zip(rows, betas)]))
    P = np.linalg.inv(0.5 * (Q.value + Q.value.T))
    return P, ellipse_level(P, rows, betas)


def piecewise_quadratic(cfg, k, f, Pt, P0, g0, it=40):
    """Iterated ellipsoid: decrease by regions (pairwise products) on {xi'Pc xi <= s}, robust to the predictor set."""
    D, (A, B), BOUNDS = cfg.D, dynamics(cfg, f), cfg.box_sup
    Pc, best_q, s = P0 / g0, None, 1.6
    wb, NN = float(np.sqrt(np.linalg.eigvalsh(Pt).max())), D + 2
    Tq = np.zeros((NN, NN))
    Tq[:D, :D], Tq[D, D] = Pt / wb ** 2, -1.0
    ey, I0 = np.eye(D)[cfg.IY][:, None] * wb, np.hstack([np.eye(D), np.zeros((D, 2))])
    R, cF = regions({"layers": [], "a": k}, cfg), np.vstack([np.diag(1 / BOUNDS), -np.diag(1 / BOUNDS)])

    def mat(P, g, l, t, tu, Ec):
        Ac = A + B @ g["k"][None, :]
        if np.linalg.norm(g["k"]) > 1e-9:
            Z, J0 = np.hstack([Ac, ey]), np.hstack([np.eye(D), np.zeros((D, 1))])
            return Z.T @ P @ Z - J0.T @ P @ J0 + EPSD * J0.T @ J0 + tu * Tq[:D + 1, :D + 1]
        Z = np.hstack([Ac, ey, B * g["c"]])
        F, b = np.vstack([g["F"], cF]), np.r_[g["b"], np.ones(2 * D)]
        E = np.vstack([np.hstack([-F, np.zeros((len(F), 1)), b[:, None]]), np.eye(NN)[-1]])
        return Z.T @ P @ Z - I0.T @ P @ I0 + EPSD * I0.T @ I0 + E.T @ l @ E + t * Ec + tu * Tq
    for _ in range(it):
        Ec = np.zeros((NN, NN))
        Ec[:D, :D], Ec[-1, -1] = -Pc, s
        P, rs, mult = cp.Variable((D, D), symmetric=True), [], []
        for g in R:
            l = t = None
            tu = cp.Variable(nonneg=True)
            if np.linalg.norm(g["k"]) < 1e-9:
                q = len(g["F"]) + 2 * D + 1
                l, t = cp.Variable((q, q), symmetric=True), cp.Variable(nonneg=True)
                rs.append(l >= 0)
            L = mat(P, g, l, t, tu, Ec)
            rs.append(-0.5 * (L + L.T) >> MARGIN * np.eye(L.shape[0]))
            mult.append((l, t, tu))
        rs.append(P - Pc / s >> 0)
        for i in range(D):
            e = np.eye(D)[i][:, None]
            rs.append(cp.bmat([[P, e], [e.T, np.array([[BOUNDS[i] ** 2]])]]) >> 0)
        Sg = np.linalg.inv(Pc)
        _solve(cp.Problem(cp.Minimize(cp.trace((Sg / np.trace(Sg)) @ P)), rs))
        q = None
        if P.value is not None:
            Pv, lm = 0.5 * (P.value + P.value.T), []
            for g, (l, t, tu) in zip(R, mult):
                L = mat(Pv, g, None if l is None else np.maximum(0.5 * (l.value + l.value.T), 0), None if t is None else max(float(t.value), 0.0), max(float(tu.value), 0.0), Ec)
                lm.append(float(np.linalg.eigvalsh(0.5 * (L + L.T)).max()))
            Li = np.linalg.cholesky(np.linalg.inv(Pv))
            g_ = min(1.0, 1 / float(np.linalg.eigvalsh(Li.T @ (Pc / s) @ Li).max()), ellipse_level(Pv, np.eye(D), BOUNDS))
            q = {"decrease_eigval_max": max(lm), "valid": bool(max(lm) < 0), "area": area_ellipse(cfg, Pv, g_), "s": s}
        if q is not None and q["valid"] and (best_q is None or q["area"] > best_q["area"] * 1.001):
            best_q, Pc = {**q, "P": Pv / g_}, Pv / g_
        else:
            s = 1 + 0.5 * (s - 1)
            if s < 1.01:
                break
    return best_q




def data_zcx(cfg):
    """T = m + n consecutive samples of the first experiment (exact data): X, U, X+."""
    U, Y = experiments(cfg, 12)
    X, y = windows(cfg, U, Y)
    u, n, T = np.concatenate([x[cfg.T:] for x in U]), cfg.D + 1, cfg.T
    return X[:, :n], u[None, :n], np.vstack([X[1:T, :n], u[None, :n], X[T + 1:, :n], y[None, :n]])


def zcx(cfg, k, data, delta, with_bounds, G=None, margin=MARGIN_ZCX):
    """LMIs (17) and (23)-(24) of [ZCX] with local sectors on |k xi| <= delta; sat(k xi) written as an FNN with the clipping of their Remark 1; min trace(G P).
    Same acceptance rule as our certificates: largest eigenvalue of the normalized LMI (max |entry| = 1) <= -margin; otherwise solved again with
    -Omega >= 2 margin max|Omega| I and checked again.
    """
    D, c, (X, U, Xp), Td, nb = cfg.D, cfg.cap, data, data[0].shape[1], 2
    Nvx, Nvw = np.vstack([k, np.zeros((2, D))]), np.array([[0.0, 0, 0], [-1, 0, 0], [0, -1, 0]])
    a1 = 1.0 if delta <= c else (max(c - delta, 0.0) - c) / (-delta)
    v2lo = -(c + delta) + 2 * c
    al = np.array([a1, 1.0 if v2lo >= 0 else -c / (v2lo - c), 1.0])
    Psi = np.block([[np.eye(3), -np.eye(3)], [-np.diag(al), np.eye(3)]])
    P, lam = cp.Variable((D, D), symmetric=True), cp.Variable(3, nonneg=True)
    M = cp.bmat([[np.zeros((3, 3)), cp.diag(lam)], [cp.diag(lam), np.zeros((3, 3))]])
    Rt = np.block([[Nvx, np.zeros((3, 1)), Nvw[:, :2]], [np.zeros((2, D)), np.zeros((2, 1)), np.eye(2)], [np.zeros((1, D)), np.ones((1, 1)), np.zeros((1, 2))]])
    S = np.block([[X, np.zeros((D, nb))], [U, np.zeros((1, nb))], [np.zeros((nb, Td)), np.eye(nb)]])
    Z0, Zp, Si = np.hstack([X, np.zeros((D, nb))]), np.hstack([Xp, np.zeros((D, nb))]), np.linalg.inv(S)
    W = Psi @ Rt @ S
    Gm = Si.T @ (Zp.T @ P @ Zp - Z0.T @ P @ Z0 + W.T @ M @ W) @ Si
    def solve_eps(eps):
        rs = [-0.5 * (Gm + Gm.T) >> eps * np.eye(Td + nb), P >> 1e-9 * np.eye(D), cp.bmat([[np.array([[delta ** 2]]), k[None, :]], [k[:, None], P]]) >> 0]
        if with_bounds:
            for i in range(D):
                e = np.eye(D)[i][:, None]
                rs.append(cp.bmat([[P, e], [e.T, np.array([[cfg.box_sup[i] ** 2]])]]) >> 0)
        pr = cp.Problem(cp.Minimize(cp.trace((np.eye(D) if G is None else G) @ P)), rs)
        _solve(pr)
        if P.value is None or pr.status not in ("optimal", "optimal_inaccurate"):
            return None
        Pv, lv = 0.5 * (P.value + P.value.T), np.maximum(lam.value, 0)
        Mv = np.block([[np.zeros((3, 3)), np.diag(lv)], [np.diag(lv), np.zeros((3, 3))]])
        Gv = Si.T @ (Zp.T @ Pv @ Zp - Z0.T @ Pv @ Z0 + W.T @ Mv @ W) @ Si
        Gv = 0.5 * (Gv + Gv.T)
        esc = max(np.abs(Gv).max(), 1e-300)
        return Pv, float(np.linalg.eigvalsh(Gv).max()), float(np.linalg.eigvalsh(Gv / esc).max()), esc
    r = solve_eps(1e-8)
    if r is not None and margin is not None and r[2] > -margin:
        r2 = solve_eps(2 * margin * r[3])
        r = r2 if r2 is not None else r
    if r is None:
        return None
    Pv, ev, evn, _ = r
    g = min(1.0, delta ** 2 / float(k @ np.linalg.solve(Pv, k)))
    ok = bool(ev < 0) if margin is None else bool(evn <= -margin)
    return {"delta": delta, "P": Pv / g, "eigval_Omega": ev, "eigval_Omega_normalized": evn, "valid": ok, "area": area_ellipse(cfg, Pv, g)}


def zcx_min_trace(cfg, k, data, with_bounds, margin=MARGIN_ZCX):
    """ZCX ellipsoid of minimum trace, best over a grid of sector widths delta."""
    rs = [r for r in (zcx(cfg, k, data, d, with_bounds, margin=margin) for d in np.r_[np.linspace(0.3, 0.95, 8), np.linspace(1.0, 3.0, 21), 4.0, 6.0]) if r is not None and r["valid"]]
    return max(rs, key=lambda r: r["area"]) if rs else None


def zcx_area(cfg, k, data, with_bounds, margin=MARGIN_ZCX):
    """Same LMIs with the projected area as objective (successive linearizations of log det)."""
    S, best = cfg.S_x, None
    for d in np.r_[np.linspace(0.3, 0.95, 5), np.linspace(1.0, 3.0, 11), 4.0, 6.0]:
        G, ult = np.eye(cfg.D), None
        for it in range(25):
            r = zcx(cfg, k, data, d, with_bounds, G, margin)
            if r is None or not r["valid"]:
                break
            if best is None or r["area"] > best["area"]:
                best = r
            Pi = np.linalg.inv(r["P"])
            G = Pi @ S.T @ np.linalg.solve(S @ Pi @ S.T, S) @ Pi
            G = G / np.trace(G)
            if it > 3 and abs(r["area"] - ult) < 1e-3 * ult:
                break
            ult = r["area"]
    return best


def ellipse_samples(P, n, rng_seed=4):
    """n uniform samples in the ellipsoid {xi'P xi <= 1}."""
    rng = np.random.default_rng(rng_seed)
    z = rng.standard_normal((n, len(P)))
    z *= (rng.uniform(size=n) ** (1 / len(P)) / np.linalg.norm(z, axis=1))[:, None]
    return np.linalg.solve(np.linalg.cholesky(P).T, z.T).T


def level_samples(law, c, n, w=None, rng_seed=11):
    """n nearly uniform windows in {U <= c} (convex) by hit and run."""
    cfg, rng, UU = law["cfg"], np.random.default_rng(rng_seed), U_fun(law, w)
    X, out, M = np.zeros((200, cfg.D)), [], 2.5 * float(cfg.box_sup.max())
    while sum(len(o) for o in out) < n:
        for _ in range(8):
            u = rng.standard_normal(X.shape)
            u /= np.linalg.norm(u, axis=1, keepdims=True)
            hi, lo = np.full(len(X), M), np.full(len(X), -M)
            t = lo + rng.uniform(size=len(X)) * (hi - lo)
            for _ in range(40):
                bad = ~(UU(X + t[:, None] * u) <= c)
                if not bad.any():
                    break
                hi, lo = np.where(bad & (t > 0), t, hi), np.where(bad & (t < 0), t, lo)
                t = np.where(bad, lo + rng.uniform(size=len(X)) * (hi - lo), t)
            X = X + np.where(UU(X + t[:, None] * u) <= c, t, 0.0)[:, None] * u
        out.append(X.copy())
    return np.vstack(out)[:n]


def violations(cfg, X, pol, y_lim, u_lim=1.0, steps=200, Uf=None):
    """True plant: percentage of trajectories from windows X that violate |y| <= y_lim or |u| <= u_lim."""
    x, yv, uv, increases = X @ cfg.S_x.T, np.zeros(len(X), bool), np.zeros(len(X), bool), np.zeros(len(X), bool)
    U0 = None if Uf is None else Uf(X)
    for _ in range(steps):
        u = np.nan_to_num(pol(X))
        x, X, y = step_windows(cfg, x, X, u)
        yv |= np.abs(y) > y_lim + 1e-9
        uv |= np.abs(u) > u_lim + 1e-9
        if Uf is not None:
            U1 = Uf(X)
            increases |= ~(U1 <= U0 + 1e-9)
            U0 = U1
    return {"n": len(X), "violates_y_pct": 100 * float(yv.mean()), "violates_u_pct": 100 * float(uv.mean()), "violates_y_o_u_pct": 100 * float((yv | uv).mean()), "no_converge_1e-4": int(np.sum(~(np.linalg.norm(X, axis=1) <= 1e-4))), "U_increases": int(increases.sum()) if Uf is not None else None}




def model_case(cfg, f):
    """MPC with the model f: same matrices, with exact trajectories of y_t = f (u_{t-T..t-1}, y_{t-T..t-1})."""
    rng, T, U, Y = np.random.default_rng(77), cfg.T, [], []
    for _ in range(24):
        u, y = rng.uniform(-1, 1, cfg.samples), np.zeros(cfg.samples)
        y[:T] = rng.uniform(-0.5, 0.5, T)
        for t in range(T, cfg.samples):
            y[t] = f @ np.r_[u[t - T:t], y[t - T:t]]
        U.append(u)
        Y.append(y)
    return Case(cfg, np.array(U), np.array(Y))


def complete_domain(cs, law, n=20000):
    """Law with all the facets of its domain X, and the relative error of the sum of the volumes of its regions against the volume of X.
    With exact trajectories some rows of A_z are linear combinations of others, several constraints meet in one facet and the closure by adjacency leaves some facets open.
    A window without region gives, by Farkas' lemma, y >= 0 with y'A_z = 0 and the row (y'A_x, y'b) of X that excludes it. If the volumes of the regions add up to that of X, no region is missing."""
    m, k = cs.Az.shape
    A, cost = np.hstack([cs.Az, -np.ones((m, 1))]), np.r_[np.zeros(k), 1.0]
    X = samples(law, n, np.random.default_rng(7))
    hk, dk = law["hk"], law["dk"]
    for x in X[~np.isfinite(V_law(X, law))]:
        if np.any(hk @ x > dk):                                    # excluded by a row already found
            continue
        r = linprog(cost, A_ub=A, b_ub=cs.b - cs.Ax @ x, bounds=[(None, None)] * (k + 1), method="highs")
        if r.status or r.fun <= 0:
            raise RuntimeError("feasible window without region")
        y = np.maximum(-r.ineqlin.marginals, 0.0)
        h, d = y @ cs.Ax, y @ cs.b
        hk, dk = np.vstack([hk, h / np.linalg.norm(h)]), np.r_[dk, d / np.linalg.norm(h)]
    F, b, own = no_net(np.vstack([hk, cs.cfg.F_box]), np.r_[dk, cs.cfg.b_box], len(hk))
    law = {**law, "hk": F[own], "dk": b[own]}
    return law, volume_error(law)


def volume_error(law):
    """Relative error of the sum of the volumes of the regions against the volume of the domain."""
    cfg = law["cfg"]
    F, b = no_net(*row_norm(np.vstack([law["hk"], cfg.F_box]), np.r_[law["dk"], cfg.b_box]))
    v = [vertices_volume(*row_norm(g["Fall"], g["ball"]), g["center"])[1] for g in law["regions"]]
    return float(sum(v) / vertices_volume(F, b, cheb(F, b)[0])[1] - 1)




def counterexamples(law, R, tb, f0, n=100000, w=None):
    """Search with the true plant (f0) and with the predictor set: U+ > U, y+ out of bounds or exit from X."""
    cfg, T = law["cfg"], law["cfg"].T
    X = np.vstack([samples(law, n, np.random.default_rng(17), 0.3)] + [samples(law, 40000, np.random.default_rng(18), 0.3) * s for s in (0.1, 0.02)])
    UU = U_fun(law, w)
    U0, u, result, pts = UU(X), law_of(R, law)(X), {"samples": len(X)}, {}
    for label, fs in (("true_plant", [X @ f0]), ("predictor_set", [X @ tb["f"] + s * np.sqrt(np.einsum("ij,jk,ik->i", X, tb["P"], X)) for s in (-1, 1)])):
        dU, outside, violates = np.full(len(X), -np.inf), np.zeros(len(X), bool), np.zeros(len(X), bool)
        for y in fs:
            Us = UU(np.column_stack([X[:, 1:T], u, X[:, T + 1:], y]))
            outside |= ~np.isfinite(Us)
            dU = np.maximum(dU, np.where(np.isfinite(Us), Us - U0, -np.inf))
            violates |= (y > cfg.y_max) | (y < cfg.y_inf)
        ok = np.isfinite(U0) & np.isfinite(u)
        badU, outside, violates = ok & (dU > 1e-9), ok & outside, ok & violates
        mn = lambda m: float(U0[m].min()) if m.any() else None
        result[label] = {"U_increases": int(badU.sum()), "U_min_where_increases": mn(badU), "exits_of_X": int(outside.sum()), "U_min_where_exits_of_X": mn(outside), "y_outside": int(violates.sum()), "U_min_where_y_outside": mn(violates)}
        if badU.any():
            i = int(np.argmin(np.where(badU, U0, np.inf)))
            result[label].update({"counterexample_U_min": X[i], "dU_U_min": float(dU[i])})
            pts[label] = X[badU][:2000]
    return result, pts


def simulate_from(law, R, X, steps=200, w=None):
    """True plant from windows X: convergence, bounds and increases of U."""
    cfg, UU, pol = law["cfg"], U_fun(law, w), law_of(R, law)
    x, ym, U0, increases = X @ cfg.S_x.T, np.zeros(len(X)), UU(X), np.zeros(len(X), bool)
    violates = np.zeros(len(X), bool)
    for _ in range(steps):
        x, X, y = step_windows(cfg, x, X, np.nan_to_num(pol(X)))
        ym = np.maximum(ym, np.abs(y))
        violates |= (y > cfg.y_max + 1e-9) | (y < cfg.y_inf - 1e-9)
        with np.errstate(invalid="ignore"):
            Un = UU(X)
            increases |= Un > U0 + 1e-9
        U0 = Un
    nf = np.linalg.norm(X, axis=1)
    return {"n": len(X), "no_converge_1e-4": int(np.sum(~(nf <= 1e-4))), "norm_final_max": float(np.max(nf)), "y_outside": int(violates.sum()), "y_max": float(ym.max()), "U_increases_o_exits_of_X": int(increases.sum())}
