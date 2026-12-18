"""DeePC from data (eq. (1)): consistent layer g = M xi + N z, QP in z, explicit piecewise-affine law, value function V (eq. (2)) and sets in the state plane."""
import time

import clarabel
import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog
from scipy.spatial import ConvexHull, HalfspaceIntersection, QhullError

from .data import Hankel, experiments, noise
from .optim import AJQ, SOLVED, cheb, hit_and_run, no_net


class Case:
    """DeePC problem from one data set: g = M xi + N z with A_c M = [I; 0] and A_c N = 0; min g'C g subject to A_x xi + A_z z <= b."""

    def __init__(self, cfg, U, Y, v=0.0, rng_seed=None, rel=0.0):
        self.cfg, self.U, self.v = cfg, U, v
        self.Y = Y if rng_seed is None else noise(Y, v, rng_seed)
        self.H_ = d = Hankel(cfg, U, self.Y, v)
        self.rank, D, T, N, nl = d.rank, cfg.D, cfg.T, cfg.N, cfg.n_free
        A_c = np.vstack([d.Up, d.Yp, d.Uf[nl:], d.Yf[nl:]])
        sel = np.zeros((A_c.shape[0], D))
        sel[:D] = np.eye(D)
        self.A_c, self.M = A_c, np.linalg.pinv(A_c, rcond=1e-9) @ sel
        _, s, Vt = np.linalg.svd(A_c)
        self.N = Vt[int(np.sum(s > 1e-9 * s[0])):].T
        self.B, self.U0 = d.base_xi, d.Uf[:1]
        self.Cg = cfg.Q * d.Yf.T @ d.Yf + cfg.R * d.Uf.T @ d.Uf
        self.lam_g = rel * float(np.trace(self.Cg)) / len(self.Cg)
        self.Cg = self.Cg + self.lam_g * np.eye(len(self.Cg))
        Ag = np.vstack([d.Uf[:nl], -d.Uf[:nl], d.Yf[:nl], -d.Yf[:nl]])
        self.Ax, self.Az = Ag @ self.M, Ag @ self.N
        nz = np.linalg.norm(self.Az, axis=1)
        self.null = nz < 0.05 * np.median(nz)
        self.Az = np.where(self.null[:, None], 0.0, self.Az)
        self.b = self.box_bounds()
        if cfg.without_y_bounds:
            self.Ax, self.Az, self.b, self.null = self.Ax[:2 * nl], self.Az[:2 * nl], self.b[:2 * nl], np.zeros(2 * nl, bool)
        H = self.N.T @ (2 * self.Cg) @ self.N
        self.H = 0.5 * (H + H.T)
        self.Hi, self.F = np.linalg.inv(self.H), self.N.T @ (2 * self.Cg) @ self.M
        self.Hc, self.Ac = sp.csc_matrix(np.triu(self.H)), sp.csc_matrix(self.Az)

    @property
    def f(self):
        """First row of the predictor: y_k = f xi_k, shape (D,)."""
        return self.H_.F[0]

    def box_bounds(self):
        """Constraints with margin eps: how a disturbance |d_u| <= eps moves u and the prediction, compensated with Gamma."""
        c, d, nl = self.cfg, self.H_, self.cfg.n_free
        E = np.zeros((c.D, 1))
        E[c.T - 1, 0] = 1.0
        FE, Gam = d.F @ E, np.zeros((c.N, 1))
        Gam[:nl] = -np.linalg.pinv(d.G[nl:, :nl], rcond=1e-9) @ FE[nl:]
        Psi = FE + d.G @ Gam
        self.Gam, self.Psi = Gam, Psi
        d_u = c.eps * (1 + np.r_[0.0, np.cumsum(np.abs(Gam[:, 0]))[:-1]])[:nl]
        d_y = c.eps * np.r_[0.0, np.cumsum(np.abs(Psi[:, 0]))[:-1]][:nl]
        return np.r_[c.u_max - d_u, c.u_max - d_u, c.y_max - d_y, -c.y_inf - d_y]

    def qp(self, xi):
        """Solve the QP at window xi (D,); returns (active set, V, u) or None if infeasible."""
        s = clarabel.DefaultSolver(self.Hc, self.F @ xi, self.Ac, self.b - self.Ax @ xi, [clarabel.NonnegativeConeT(len(self.b))], AJQ).solve()
        if str(s.status) not in SOLVED:
            return None
        z, lam = np.array(s.x), np.array(s.z)
        g = self.M @ xi + self.N @ z
        return tuple(np.where((lam > 1e-7) & ~self.null)[0].tolist()), float(g @ self.Cg @ g), float((self.U0 @ g)[0])

    def region(self, act, vertices=True):
        """Critical region of an active set: polytope (F, b; Fall, ball with the box), u = Ku xi + ku, V = xi'H xi + h'xi + c."""
        c, a = self.cfg, list(act)
        if a:
            G = self.Az[a]
            if np.linalg.matrix_rank(G, tol=1e-8) < len(a):
                return None
            Si = np.linalg.inv(G @ self.Hi @ G.T)
            Lx, l0 = Si @ (self.Ax[a] - G @ self.Hi @ self.F), -Si @ self.b[a]
            Kz, kz, F_l, b_l = -self.Hi @ (self.F + G.T @ Lx), -self.Hi @ (G.T @ l0), -Lx, l0
        else:
            Kz, kz, F_l, b_l = -self.Hi @ self.F, np.zeros(len(self.H)), np.zeros((0, c.D)), np.zeros(0)
        no = [i for i in range(len(self.Az)) if i not in a]
        F, b = np.vstack([self.Az[no] @ Kz + self.Ax[no], F_l]), np.r_[self.b[no] - self.Az[no] @ kz, b_l]
        nf = np.linalg.norm(F, axis=1)
        ok = nf > 1e-10
        if np.any(b[~ok] < -1e-9):
            return None
        F, b = F[ok] / nf[ok, None], b[ok] / nf[ok]
        Fb, bb = np.vstack([F, c.F_box]), np.r_[b, c.b_box]
        c0, r = cheb(Fb, bb, fine=False)
        if c0 is None or r <= 1e-8:
            return None
        F2, b2, es = no_net(Fb, bb, n_own=len(F))
        Gx, g0 = self.M + self.N @ Kz, self.N @ kz
        reg = {"active": tuple(a), "F": F2[es], "b": b2[es], "Fall": F2, "ball": b2, "Ku": (self.U0 @ Gx).ravel(), "ku": float((self.U0 @ g0)[0]),
               "H": Gx.T @ self.Cg @ Gx, "h": 2 * Gx.T @ self.Cg @ g0, "c": float(g0 @ self.Cg @ g0), "center": c0}
        if vertices:
            try:
                v = np.unique(np.round(HalfspaceIntersection(np.hstack([F2, -b2[:, None]]), cheb(F2, b2, fine=False)[0]).intersections, 10), axis=0)
                reg["vertices"], reg["volume"] = v, float(ConvexHull(v, qhull_options="QJ").volume)
            except QhullError:
                return None
        return reg


def prepare(cfg, v=0.0, rng_seed=None, rel=None, q_e=None):
    """Data and DeePC problem of one realization (v = 0: exact data, no regularization)."""
    U, Y = experiments(cfg, q_e)
    return Case(cfg, U, Y, v, rng_seed, (cfg.lambda_rel if v > 0 else 0.0) if rel is None else rel)


def explicit_law(cs, n_seed=6000, limit=1200, use_hull=True):
    """Explicit law by neighbour enumeration of critical regions. use_hull: domain X as the convex hull of vertices; otherwise from boundary facets and Farkas certificates."""
    cfg, t0, rng = cs.cfg, time.time(), np.random.default_rng(111)
    D, nz = cfg.D, cs.Az.shape[1]
    Fl = np.vstack([np.hstack([cs.Ax, cs.Az]), np.hstack([cfg.F_box, np.zeros((2 * D, nz))])])
    bl = np.r_[cs.b, cfg.b_box]
    nf = np.linalg.norm(Fl, axis=1)
    ok = nf > 1e-10
    Fl, bl = Fl[ok] / nf[ok, None], bl[ok] / nf[ok]
    Xs = hit_and_run(Fl, bl, n_seed, rng, cheb(Fl, bl, fine=False)[0])[:, :D]
    Xs = np.vstack([Xs, Xs[: n_seed // 2] * 10 ** rng.uniform(-3, 0, (n_seed // 2, 1))])
    regs, queue, seen, without, complete, fr = {}, [], set(), 0, True, []
    for x in Xs:
        r = cs.qp(x)
        if r is not None and r[0] not in seen:
            seen.add(r[0])
            queue.append(r[0])
    while queue:
        if time.time() - t0 > limit:
            complete = False
            break
        a = queue.pop()
        g = cs.region(a, use_hull)
        if g is None:
            without += 1
            continue
        regs[a] = g
        for j in range(len(g["ball"])):
            o = [i for i in range(len(g["ball"])) if i != j]
            s = linprog(np.r_[np.zeros(D), -1.0], A_ub=np.hstack([g["Fall"][o], np.ones((len(o), 1))]), b_ub=g["ball"][o], A_eq=np.hstack([g["Fall"][j:j + 1], np.zeros((1, 1))]), b_eq=g["ball"][j:j + 1], bounds=[(None, None)] * D + [(None, 1.0)], method="highs")
            if s.status != 0 or s.x[-1] <= 1e-9:
                continue
            edge = found = False
            for p in (1e-6, 1e-5, 1e-4):
                x = s.x[:D] + p * g["Fall"][j]
                if np.any(cfg.F_box @ x > cfg.b_box):
                    edge = True
                    break
                r = cs.qp(x)
                if r is None:
                    if use_hull:
                        break
                    continue
                if r[0] != a:
                    found = True
                    if r[0] not in seen:
                        seen.add(r[0])
                        queue.append(r[0])
                    break
            if not use_hull:
                if not edge and not found:
                    edge = linprog(np.zeros(nz), A_ub=cs.Az, b_ub=cs.b - cs.Ax @ (s.x[:D] + 1e-3 * g["Fall"][j]), bounds=[(None, None)] * nz, method="highs").status == 2
                if edge:
                    fr.append(np.r_[g["Fall"][j], g["ball"][j]])
    law = {"cfg": cfg, "complete": complete, "without_region": without, "active_tried": len(seen)}
    if use_hull:
        items_list = list(regs.values())
        V = np.vstack([g["vertices"] for g in items_list])
        hull = ConvexHull(V) if cfg.T == 2 else ConvexHull(V, qhull_options="Q12 Qt Qx")
        e = np.unique(np.round(hull.equations, 9), axis=0)
        law.update({"regions": items_list, "hk": e[:, :D], "dk": -e[:, D], "volume": float(hull.volume), "volume_sum": float(sum(g["volume"] for g in items_list)), "V_min_gaps": np.inf})
    else:
        R = np.array(fr)
        R = R[np.unique(np.round(R, 7), axis=0, return_index=True)[1]]
        cen = np.array([g["center"] for g in regs.values()])
        R = R[np.all(cen @ R[:, :D].T <= R[:, D] + 1e-7, axis=0)]
        law.update(_complete(cs, regs, seen, R[:, :D], R[:, D]))
    law["time_s"] = round(time.time() - t0, 1)
    return law


def farkas_facet(cs, x):
    """Facet of X separating an infeasible window x: max l'(A_x x - b) subject to l'A_z = 0, l >= 0, sum l = 1."""
    m, nz = cs.Az.shape
    r = linprog(-(cs.Ax @ x - cs.b), A_eq=np.vstack([cs.Az.T, np.ones(m)]), b_eq=np.r_[np.zeros(nz), 1.0], bounds=[(0, None)] * m, method="highs")
    if r.status != 0 or r.fun >= -1e-9:
        return None
    h = r.x @ cs.Ax
    n = np.linalg.norm(h)
    return (h / n, float(r.x @ cs.b) / n) if n > 1e-9 else None


def _complete(cs, regs, seen, hk, dk, iterations=6, n=15000):
    cfg, V_h, gaps = cs.cfg, np.inf, []
    for q in range(iterations):
        law = {"regions": list(regs.values())}
        X = hit_and_run(np.vstack([hk, cfg.F_box]), np.r_[dk, cfg.b_box], n, np.random.default_rng(50 + q), np.zeros(cfg.D))
        V_h, new, gaps = np.inf, 0, []
        for x in X[np.isinf(V_law(X, law))]:
            r = cs.qp(x)
            if r is None:
                fa = farkas_facet(cs, x)
                if fa is not None:
                    hk, dk, new = np.vstack([hk, fa[0]]), np.r_[dk, fa[1]], new + 1
                    continue
            elif r[0] not in seen:
                seen.add(r[0])
                g = cs.region(r[0], False)
                if g is not None:
                    regs[r[0]] = g
                    new += 1
                    continue
            gaps.append(x)
        for x in gaps:
            r = cs.qp(x)
            if r is not None:
                V_h = min(V_h, r[1])
        if new == 0:
            break
    return {"regions": list(regs.values()), "hk": hk, "dk": dk, "gaps": len(gaps), "V_min_gaps": V_h}


def V_law(X, law):
    """Value function V at windows X (n, D) from the explicit law; inf outside the domain."""
    v = np.full(len(X), np.inf)
    for g in law["regions"]:
        d = np.isinf(v) & np.all(X @ g["Fall"].T <= g["ball"] + 1e-8, axis=1)
        v[d] = np.einsum("ij,jk,ik->i", X[d], g["H"], X[d]) + X[d] @ g["h"] + g["c"]
    return v


def u_law(X, law):
    """Input u at windows X (n, D) from the explicit law; nan outside the domain."""
    u = np.full(len(X), np.nan)
    for g in law["regions"]:
        d = np.isnan(u) & np.all(X @ g["Fall"].T <= g["ball"] + 1e-8, axis=1)
        u[d] = X[d] @ g["Ku"] + g["ku"]
    return u


def weight(cfg, w=None):
    """Memory matrix W (D, D) of U = V + xi'W xi. w: None (kappa (1..T)), T weights (same for u and y), D weights or a (D, D) matrix."""
    w = cfg.weights_W if w is None else np.asarray(w, float)
    if w.ndim == 2:
        return 0.5 * (w + w.T)
    return np.diag(w if len(w) == cfg.D else np.tile(w, 2))


def U_fun(law, w=None):
    """Function X (n, D) -> U(X) = V(X) + diag(X W X') (n,)."""
    DW = weight(law["cfg"], w)
    return lambda Z: V_law(Z, law) + np.einsum("ij,jk,ik->i", Z, DW, Z)


def samples(law, n, rng, scale=0.0):
    """n windows of the domain; a fraction 'scale' is drawn closer to the origin."""
    cfg = law["cfg"]
    X = hit_and_run(np.vstack([law["hk"], cfg.F_box]), np.r_[law["dk"], cfg.b_box], n, rng, np.zeros(cfg.D))
    return X * np.where(rng.uniform(size=n) < scale, 10 ** rng.uniform(-3, 0, n), 1.0)[:, None] if scale else X


def targets(law, rng_seed=91, n=5500):
    """Imitation windows (half of them rescaled) and the optimal input at them."""
    X = samples(law, n, np.random.default_rng(rng_seed), 0.5)
    return X, u_law(X, law)


def diagnosis(cs, law, n=3000):
    """Check of the explicit law against the QP: error of V and feasible windows without region."""
    X = samples(law, n, np.random.default_rng(5))
    V, err, without, no_qp = V_law(X, law), 0.0, 0, 0
    for x, v in zip(X, V):
        q = cs.qp(x)
        if q is None:
            no_qp += 1
        elif not np.isfinite(v):
            without += 1
        else:
            err = max(err, abs(q[1] - v))
    return {"regions": len(law["regions"]), "complete": law["complete"], "volume": law.get("volume"), "volume_sum": law.get("volume_sum"), "error_V_max": err, "without_region": without, "qp_without_solve": no_qp, "rank_hankel": cs.rank, "n_z": cs.N.shape[1], "lambda_g": cs.lam_g}




def state_area(cs, c, w=None, n=180):
    """Area and vertices of {S_x xi : U(xi) <= c, xi in X and in the box}, by support functions (exact SOCP)."""
    cfg, nz = cs.cfg, cs.Az.shape[1]
    D, nv = cfg.D, cfg.D + nz
    A, b = np.vstack([np.hstack([cs.Ax, cs.Az]), np.hstack([cfg.F_box, np.zeros((2 * D, nz))])]), np.r_[cs.b, cfg.b_box]
    cone = [clarabel.NonnegativeConeT(len(b))]
    if c < (1e9 if cfg.without_y_bounds else 1e3):
        e, Q = np.linalg.eigh(cs.Cg)
        L = np.linalg.cholesky(cs.Cg + 1e-14 * np.eye(len(cs.Cg))).T if e.min() > 0 else np.sqrt(np.maximum(e, 0))[:, None] * Q.T
        G = np.vstack([np.hstack([L @ cs.M, L @ cs.N]), np.hstack([np.linalg.cholesky(weight(cfg, w)).T, np.zeros((D, nz))])])
        A, b = np.vstack([A, np.zeros((1, nv)), -G]), np.r_[b, np.sqrt(c), np.zeros(len(G))]
        cone.append(clarabel.SecondOrderConeT(1 + len(G)))
    A, pts, aj = sp.csc_matrix(A), [], clarabel.DefaultSettings()
    aj.verbose = False
    for a in np.linspace(0, 2 * np.pi, n, endpoint=False):
        q = -np.r_[np.array([np.cos(a), np.sin(a)]) @ cfg.S_x, np.zeros(nz)]
        s = clarabel.DefaultSolver(sp.csc_matrix((nv, nv)), q, A, b, cone, aj).solve()
        if str(s.status) in SOLVED:
            pts.append(cfg.S_x @ np.array(s.x)[:D])
    return float(ConvexHull(np.array(pts), qhull_options="QJ").volume), np.array(pts)


def area_X0(cfg):
    """X_0: feasible set of DeePC without margins (exact data, free window), in the state plane; returns (area, vertices)."""
    U, Y = experiments(cfg, 12)
    cs = Case(cfg, U, Y)
    nl, nz, D = cfg.n_free, cs.Az.shape[1], cfg.D
    b = np.r_[np.full(2 * nl, cfg.u_max), np.full(nl, cfg.y_max), np.full(nl, -cfg.y_inf), np.full(2 * D, 1e3)]
    I = np.hstack([np.eye(D), np.zeros((D, nz))])
    A, pts = np.vstack([np.hstack([cs.Ax, cs.Az]), I, -I]), []
    for a in np.linspace(0, 2 * np.pi, 720, endpoint=False):
        s = linprog(-np.r_[np.array([np.cos(a), np.sin(a)]) @ cfg.S_x, np.zeros(nz)], A_ub=A, b_ub=b, bounds=[(None, None)] * A.shape[1], method="highs")
        pts.append(cfg.S_x @ s.x[:D])
    return float(ConvexHull(np.array(pts)).volume), np.array(pts)


def mesh(law, n=200000):
    """Domain samples for the area fraction, by occupancy of a 0.1 grid of the state plane."""
    X = samples(law, n, np.random.default_rng(7))
    return X, np.floor(X @ law["cfg"].S_x.T / 0.1).astype(int), V_law(X, law)


def area_fraction(c, DW, M):
    """Fraction of the area of X_0 covered by {U <= c}, from a mesh M."""
    X, b, V = M
    ok = np.isfinite(V)
    tot = {tuple(r) for r in b[ok]}
    return len({tuple(r) for r in b[ok & (V + np.einsum("ij,jk,ik->i", X, DW, X) <= c)]}) / max(len(tot), 1)


def window_fraction(law, c, w=None, n=60000):
    """Fraction of the domain volume (windows) with U <= c."""
    return float(np.mean(U_fun(law, w)(samples(law, n, np.random.default_rng(7))) <= c))
