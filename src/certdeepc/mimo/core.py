"""Multi-output chain (m inputs, p outputs) with the same pieces as the single-output package: configuration, plant, block Hankel matrix, DeePC and
predictor sets per output (one LP per orthant, vertices, ellipsoid). Window xi = [u_{k-T}; ...; u_{k-1}; y_{k-T}; ...; y_{k-1}] in R^{(m+p)T}.
"""
import itertools
import os
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog
from scipy.spatial import HalfspaceIntersection, QhullError

from certdeepc import config as _C
from certdeepc.closure import scaled_vertices
from certdeepc.config import Config
from certdeepc.deepc import Case
from certdeepc.optim import LPO
from certdeepc.predictor_set import mvee_centered



A4 = np.array([[1.1, 1.0, 0.3, 0.0], [0.0, 0.7, 0.0, 0.0], [0.2, 0.0, 0.6, 1.0], [0.0, 0.0, 0.0, 0.3]])
CACHE = os.path.join(_C.CACHE, "two_outputs")
LAWS = tuple(os.path.join(_C.ROOT, d, "laws", "two_outputs") for d in ("results", "zenodo"))
RECOMPUTE = os.environ.get("CERTDEEPC_RECOMPUTE", "0") == "1"
RES = os.environ.get("CERTDEEPC_RESULTS_MIMO", os.path.join(_C.ROOT, "results", "two_outputs"))
B4 = np.array([[0.0], [1.0], [0.0], [1.0]])
C4 = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]])


@dataclass(frozen=True, eq=False)
class ConfigM(Config):
    """Configuration of the coupled two-output plant (n = 4, p = 2, m = 1 by default), per-channel bounds ub, yb and noise vb."""
    A: np.ndarray = field(default_factory=lambda: A4)
    B: np.ndarray = field(default_factory=lambda: B4)
    C: np.ndarray = field(default_factory=lambda: C4)
    T: int = 2
    N_t: int = 2
    ub: tuple = (1.0,)
    yb: tuple = (4.0, 4.0)
    vb: tuple = (0.004, 0.004)

    @property
    def m(self):
        """Number of inputs."""
        return len(self.ub)

    @property
    def p(self):
        """Number of outputs."""
        return len(self.yb)

    @property
    def D(self):
        """Window dimension (m + p) T."""
        return (self.m + self.p) * self.T

    @property
    def nu(self):
        """First position of the outputs in the window."""
        return self.m * self.T

    @cached_property
    def box_sup(self):
        """Upper bounds of the window box, shape (D,)."""
        return np.r_[np.tile(self.ub, self.T), np.tile(self.yb, self.T)]

    @cached_property
    def box_inf(self):
        """Lower bounds of the window box, shape (D,)."""
        return -self.box_sup

    @cached_property
    def SH(self):
        """Window shift matrix (D, D); the new samples are left at zero."""
        S, m, p, nu = np.zeros((self.D, self.D)), self.m, self.p, self.nu
        S[:nu - m, m:nu], S[nu:self.D - p, nu + p:] = np.eye(nu - m), np.eye(self.D - nu - p)
        return S

    @cached_property
    def EU(self):
        """Columns of the new inputs u_k in the shifted window, shape (D, m)."""
        return np.eye(self.D)[:, self.nu - self.m:self.nu]

    @cached_property
    def EY(self):
        """Columns of the new outputs y_k in the shifted window, shape (D, p)."""
        return np.eye(self.D)[:, self.D - self.p:]

    @cached_property
    def S_x(self):
        """Map x_k = S_x xi_k from the model; used only for a posteriori checks."""
        A, B, C, T = self.A, self.B, self.C, self.T
        O = np.vstack([C @ np.linalg.matrix_power(A, i) for i in range(T)])
        Tt = np.block([[C @ np.linalg.matrix_power(A, i - j - 1) @ B if i > j else np.zeros((self.p, self.m)) for j in range(T)] for i in range(T)])
        Oi, AT = np.linalg.pinv(O), np.linalg.matrix_power(A, T)
        return np.hstack([np.hstack([np.linalg.matrix_power(A, T - 1 - j) @ B for j in range(T)]) - AT @ Oi @ Tt, AT @ Oi])

    @cached_property
    def F_true(self):
        """True predictor F_0, shape (p, D); used only in a posteriori checks."""
        return self.C @ self.S_x




def experiments(cfg, q_e=None):
    """q_e open-loop experiments from unknown random states: U (q_e, samples, m), Y (q_e, samples, p), noise-free."""
    rng, U, Y = np.random.default_rng(cfg.data_seed), [], []
    for _ in range(q_e or cfg.q_e):
        x = rng.uniform(-cfg.amp_x0, cfg.amp_x0, len(cfg.A))
        u, y = rng.uniform(-cfg.amp_u, cfg.amp_u, (cfg.samples, cfg.m)) * np.array(cfg.ub), []
        for uk in u:
            y.append(cfg.C @ x)
            x = cfg.A @ x + cfg.B @ uk
        U.append(u)
        Y.append(np.array(y))
    return np.array(U), np.array(Y)


def noise(cfg, Y, rng_seed):
    """Y plus uniform noise of half-width vb per channel."""
    return Y + np.array(cfg.vb) * np.random.default_rng(rng_seed).uniform(-1, 1, Y.shape)


def windows(U, Y, T):
    """Data windows (D, M) and next outputs (p, M)."""
    X, y = [], []
    for u, w in zip(U, Y):
        for t in range(T, len(u)):
            X.append(np.r_[u[t - T:t].ravel(), w[t - T:t].ravel()])
            y.append(w[t])
    return np.array(X).T, np.array(y).T


def hankel(U, Y, L):
    """[U_L; Y_L], rows in time order."""
    return np.array([np.r_[u[j:j + L].ravel(), w[j:j + L].ravel()] for u, w in zip(U, Y) for j in range(len(u) - L + 1)]).T


def rank_test(cfg, U, Y, T_max=4):
    """Rank test for each T: smallest singular value of the window matrix against the floor sqrt(n_c T) |vb|; the estimate is the largest T above it."""
    result = {}
    for T in range(1, T_max + 1):
        H = hankel(U, Y, T)
        result[T] = {"sigma_min": float(np.linalg.svd(H, compute_uv=False)[-1]), "floor": float(np.sqrt(T * H.shape[1]) * np.linalg.norm(cfg.vb))}
    return max([T for T, d in result.items() if d["sigma_min"] > d["floor"]], default=0), result


class HankelM:
    """Block Hankel basis and predictor y_f = F xi + G u_f for m inputs and p outputs."""
    def __init__(self, cfg, U, Y):
        T, N, m, p, L = cfg.T, cfg.N, cfg.m, cfg.p, cfg.T + cfg.N
        H = hankel(U, Y, L)
        a, b, c = m * T, m * L, m * L + p * T
        H = np.vstack([H[:a], H[b:c], H[a:b], H[c:]])
        W, s, _ = np.linalg.svd(H, full_matrices=False)
        floor = np.sqrt(L * H.shape[1]) * np.linalg.norm(cfg.vb)
        self.s, self.floor, self.rank = s, floor, int(np.sum(s > max(floor, cfg.tol_rank * s[0])))
        Hr, q = W[:, :self.rank], np.cumsum([m * T, p * T, m * N])
        self.Up, self.Yp, self.Uf, self.Yf = np.split(Hr, q)
        P = self.Yf @ np.linalg.pinv(np.vstack([self.Up, self.Yp, self.Uf]), rcond=cfg.tol_rank)
        self.F, self.G = P[:, :cfg.D], P[:, cfg.D:]
        Wp, sp_, _ = np.linalg.svd(np.vstack([self.Up, self.Yp]), full_matrices=False)
        self.base_xi = Wp[:, :int(np.sum(sp_ > cfg.tol_rank * sp_[0]))]


class CaseM(Case):
    """DeePC with p outputs, with the same attributes as Case, so that explicit_law and the verifier accept it (regions: m = 1 only)."""

    def __init__(self, cfg, U, Y):
        self.cfg, self.U, self.Y = cfg, U, Y
        self.H_ = d = HankelM(cfg, U, Y)
        self.rank, D, m, p, nl = d.rank, cfg.D, cfg.m, cfg.p, cfg.n_free
        A_c = np.vstack([d.Up, d.Yp, d.Uf[m * nl:], d.Yf[p * nl:]])
        sel = np.zeros((len(A_c), D))
        sel[:D] = np.eye(D)
        self.A_c, self.M = A_c, np.linalg.pinv(A_c, rcond=1e-9) @ sel
        _, s, Vt = np.linalg.svd(A_c)
        self.N = Vt[int(np.sum(s > 1e-9 * s[0])):].T
        self.B, self.U0 = d.base_xi, d.Uf[:m]
        self.Cg = cfg.Q * d.Yf.T @ d.Yf + cfg.R * d.Uf.T @ d.Uf
        self.lam_g = (cfg.lambda_rel if max(cfg.vb) > 0 else 0.0) * float(np.trace(self.Cg)) / len(self.Cg)
        self.Cg = self.Cg + self.lam_g * np.eye(len(self.Cg))
        Ag = np.vstack([d.Uf[:m * nl], -d.Uf[:m * nl], d.Yf[:p * nl], -d.Yf[:p * nl]])
        self.Ax, self.Az = Ag @ self.M, Ag @ self.N
        nz = np.linalg.norm(self.Az, axis=1)
        self.norm_z = nz
        self.null = nz < 0.05 * np.median(nz)
        self.Az = np.where(self.null[:, None], 0.0, self.Az)
        self.b = self.box_bounds()
        H = self.N.T @ (2 * self.Cg) @ self.N
        self.H = 0.5 * (H + H.T)
        self.Hi, self.F = np.linalg.inv(self.H), self.N.T @ (2 * self.Cg) @ self.M
        self.Hc, self.Ac = sp.csc_matrix(np.triu(self.H)), sp.csc_matrix(self.Az)

    def box_bounds(self):
        """Constraints with margin: |d_u| <= eps per channel and its compensation Gamma, accumulated over the horizon."""
        c, d, m, p, nl = self.cfg, self.H_, self.cfg.m, self.cfg.p, self.cfg.n_free
        FE, Gam = d.F @ c.EU, np.zeros((m * c.N, m))
        Gam[:m * nl] = -np.linalg.pinv(d.G[p * nl:, :m * nl], rcond=1e-9) @ FE[p * nl:]
        Psi = FE + d.G @ Gam
        self.Gam, self.Psi = Gam, Psi
        ac = lambda Z, q: np.vstack([np.zeros((1, q)), np.cumsum(np.abs(Z).sum(1).reshape(-1, q), 0)[:-1]])[:nl]
        bu, by = np.array(c.ub) - c.eps * (1 + ac(Gam, m)), np.array(c.yb) - c.eps * ac(Psi, p)
        return np.r_[bu.ravel(), bu.ravel(), by.ravel(), by.ravel()]




def t_lp(a):
    """L*_{i,s}: max f_y diag(omega) s on orthant s (vb_i apart)."""
    X, y, vi, om, nu, s = a
    D = len(X)
    sv = np.r_[np.zeros(nu), om * np.array(s)]
    r = linprog(-sv, A_ub=np.vstack([-X.T - sv, X.T - sv]), b_ub=np.r_[vi - y, vi + y], bounds=[(None, None)] * nu + [(0, None) if q > 0 else (None, 0) for q in s], method="highs", options={**LPO, "time_limit": 600.0})
    return {0: "optimal", 2: "empty", 3: "unbounded"}.get(r.status, f"other {r.status}"), float(-r.fun) if r.status == 0 else None, D


def predictor_set(cfg, U, Yn, pool, T=None, only_lp=False):
    """Per output: orthants, L*_i (weighted norm), F_i = {|y - f X| <= vb_i + L*_i}, vertices of F_i and an ellipsoid centered at f_i."""
    T = T or cfg.T
    X, y = windows(U, Yn, T)
    nu, om, result = cfg.m * T, np.tile(cfg.vb, T), []
    orth = list(itertools.product((1, -1), repeat=cfg.p * T))
    r = pool.map(t_lp, [(X, y[i], cfg.vb[i], om, nu, s) for i in range(cfg.p) for s in orth], chunksize=1)
    for i in range(cfg.p):
        ri = r[i * len(orth):(i + 1) * len(orth)]
        sat = [e for e, _, _ in ri]
        d = {"status": {e: sat.count(e) for e in set(sat)}, "L": max((L for e, L, _ in ri if e == "optimal"), default=None), "bounded": all(e in ("optimal", "empty") for e in sat)}
        result.append(d)
        if only_lp or not d["bounded"]:
            continue
        f = y[i] @ np.linalg.pinv(X, rcond=1e-12)
        wb = (cfg.vb[i] + d["L"]) * (1 + 1e-9) + 1e-9
        s = np.linalg.norm(X, axis=1)
        A, b = np.vstack([X.T, -X.T]) / s, np.r_[y[i] - f @ X + wb, f @ X - y[i] + wb]
        try:
            hs = HalfspaceIntersection(np.hstack([A, -b[:, None]]), np.zeros(len(X))).intersections
        except QhullError:                                          # badly scaled polytope: vertices in the coordinates of its analytic ellipsoid
            hs = scaled_vertices(A, b, np.zeros(len(X)))[0]
        V = np.unique(np.round(hs[np.all(np.isfinite(hs), axis=1)] / s, 12), axis=0)
        P = mvee_centered(V)
        d.update({"f": f, "wb": wb, "V": V, "P": P, "vertices": len(V), "norm_f": float(np.abs(f[nu:]) @ om), "halfwidth": float(np.sqrt(np.linalg.eigvalsh(P).max())), "vertices_in_E": float(np.einsum("ij,jk,ik->i", V, np.linalg.inv(P), V).max())})
        f0 = cfg.F_true[i]
        d.update({"f0_inside": bool(np.all(A @ ((f0 - f) * s) <= b)), "f0_in_ellipsoid": float((f0 - f) @ np.linalg.solve(P, f0 - f))})
    return result
