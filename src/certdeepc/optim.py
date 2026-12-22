"""Optimization and geometry utilities: LPs, Chebyshev center, redundancy removal, analytic center, SDP and sampling in polytopes."""
import numpy as np
import scipy.sparse as sp
import clarabel
from scipy.optimize import linprog

from .config import EMPTY_RADIUS, NORM_FROB, TOL_LP, TOL_SDP

LPO = {"primal_feasibility_tolerance": max(TOL_LP, 1e-10), "dual_feasibility_tolerance": max(TOL_LP, 1e-10), "time_limit": 3.0}   # HiGHS can cycle: after the limit another method is tried
AJ = clarabel.DefaultSettings()
AJ.verbose = False
AJ.tol_gap_abs = AJ.tol_gap_rel = AJ.tol_feas = TOL_SDP
AJQ = clarabel.DefaultSettings()
AJQ.verbose = False
AJQ.tol_gap_abs = AJQ.tol_gap_rel = AJQ.tol_feas = 1e-9
SOLVED = ("Solved", "AlmostSolved")


def lp_max(f, F, b):
    """max f'x subject to F x <= b; returns the optimal value or None."""
    n = F.shape[1]
    s = linprog(-f, A_ub=F, b_ub=b, bounds=[(None, None)] * n, method="highs", options=LPO)
    for met in ("highs", "highs-ds", "highs-ipm"):
        if s.status == 0:
            break
        s = linprog(-f, A_ub=F, b_ub=b, bounds=[(-1e3, 1e3)] * n, method=met, options=LPO)
    return -s.fun if s.status == 0 else np.inf


def cheb(F, b, fine=True):
    """Chebyshev center and radius of {F x <= b} (normalized rows)."""
    n = F.shape[1]
    for met in ("highs", "highs-ds", "highs-ipm"):                  # always feasible and bounded: a set is never taken as empty because an LP was not solved
        s = linprog(np.r_[np.zeros(n), -1.0], A_ub=np.hstack([F, np.ones((len(b), 1))]), b_ub=b, bounds=[(None, None)] * n + [(None, 1.0)], method=met, options=LPO if fine else {"time_limit": 3.0})
        if s.status == 0:
            return s.x[:n], float(s.x[-1])
    raise RuntimeError(f"Chebyshev LP not solved: {s.message}")


def cheb_solid(F, b):
    """Center, radius and right-hand side of a piece or cell. A set without interior (radius <= 0) is left out; one with a positive radius below EMPTY_RADIUS is widened by 10 EMPTY_RADIUS, so that its conditions are verified on a larger set."""
    x, r = cheb(F, b)
    if 0 < r <= EMPTY_RADIUS:
        b = b + 10 * EMPTY_RADIUS
        x, r = cheb(F, b)
    return x, r, b


def wider(F, b):
    """Right-hand sides of slightly larger cells that contain {F z <= b}, used if the SDP fails and the cell is thin (inradius below 1e-5), where its scaling is poor; none otherwise."""
    return [b + q for q in (1e-7, 1e-6, 1e-5)] if cheb(F, b)[1] < 1e-5 else []


def thin(rs):
    """Pieces and cells left out: (sum, largest) of their positive inradii (zero: the verified cells cover the certified set)."""
    p = [r for r in rs if r > 0]
    return float(sum(p)), max(p, default=0.0)


def join_thin(rs):
    """Counts of thin() for a list of task results."""
    t = [r.get("thin", (0.0, 0.0)) for r in rs]
    return {"discarded_radius_sum": float(sum(x[0] for x in t)), "discarded_radius_max": float(max((x[1] for x in t), default=0.0))}


def no_net(F, b, n_own=None):
    """Rows of {F x <= b} without redundant ones; with n_own, also the mask of rows that are not box rows."""
    k = list(range(len(F)))
    for j in range(len(F)):
        o = [i for i in k if i != j]
        if lp_max(F[j], F[o], b[o]) <= b[j] + 1e-10:
            k = o
    return (F[k], b[k]) if n_own is None else (F[k], b[k], np.array([i < n_own for i in k]))


def row_norm(F, b):
    """Normalize the rows of (F, b); zero rows are dropped (or flagged infeasible)."""
    n = np.linalg.norm(F, axis=1)
    ok = n > 1e-10
    if np.any(b[~ok] < -1e-9):
        e = np.zeros((2, F.shape[1]))
        e[0, 0], e[1, 0] = 1, -1
        return e, np.array([-1.0, -1.0])
    return F[ok] / n[ok, None], b[ok] / n[ok]


def hit_and_run(Fl, bl, n, rng, x0, step=10, chains=64):
    """n hit-and-run samples in {Fl x <= bl} from x0, using parallel chains."""
    X, out = np.tile(x0, (chains, 1)), []
    while sum(len(o) for o in out) < n:
        for _ in range(step):
            u = rng.standard_normal(X.shape)
            u /= np.linalg.norm(u, axis=1, keepdims=True)
            a, r = u @ Fl.T, bl - X @ Fl.T
            with np.errstate(divide="ignore", invalid="ignore"):
                t = r / a
            hi, lo = np.where(a > 1e-12, t, np.inf).min(1), np.where(a < -1e-12, t, -np.inf).max(1)
            X = X + (lo + rng.uniform(size=len(X)) * (hi - lo))[:, None] * u
        out.append(X.copy())
    return np.vstack(out)[:n]


def cell_scale(F, b, steps=60):
    """Analytic center and Dikin ellipsoid of {F z <= b}: z = S y + x0 with |y| bounded by the number of rows; returns [[S, x0], [0, 1]] or None."""
    x, r = cheb(F, b)
    if x is None or r <= 0 or np.any(b - F @ x <= 0):
        return None
    for _ in range(steps):
        A = F / (b - F @ x)[:, None]
        H = A.T @ A
        d = -np.linalg.lstsq(H, A.sum(0), rcond=None)[0]
        m = np.max(A @ d)
        x1 = x + (min(1.0, 0.9 / m) if m > 0 else 1.0) * d
        if np.any(b - F @ x1 <= 0):
            break
        x = x1
        if d @ H @ d < 1e-10:
            break
    A = F / (b - F @ x)[:, None]
    e, Q = np.linalg.eigh(A.T @ A)
    n = F.shape[1]
    return np.block([[Q / np.sqrt(np.maximum(e, 1e-30)), x[:, None]], [np.zeros((1, n)), np.ones((1, 1))]])


_IX = {n: tuple(np.array(a) for a in zip(*[(i, j) for j in range(n) for i in range(j + 1)])) for n in range(2, 14)}
_SCALE = {n: np.where(_IX[n][0] == _IX[n][1], 1.0, np.sqrt(2.0)) for n in _IX}


def svec(M):
    """Scaled upper-triangular vectorization of a symmetric matrix."""
    n = M.shape[0]
    return M[_IX[n]] * _SCALE[n]


def sdp(M0, Ms, Id, cap):
    """max t subject to M0 + sum l_i M_i + t Id <= 0, l >= 0, t <= cap (Clarabel); returns (t, l) or None."""
    n, nv = M0.shape[0], 1 + len(Ms)
    A = sp.vstack([sp.csc_matrix(np.column_stack([svec(Id)] + [svec(M) for M in Ms])), sp.hstack([sp.csc_matrix((nv - 1, 1)), -sp.identity(nv - 1, format="csc")], format="csc") if nv > 1 else sp.csc_matrix((0, 1)),
                   sp.csc_matrix(np.r_[1.0, np.zeros(nv - 1)][None, :])], format="csc")
    c = np.zeros(nv)
    c[0] = -1.0
    s = clarabel.DefaultSolver(sp.csc_matrix((nv, nv)), c, A, np.r_[-svec(M0), np.zeros(nv - 1), cap], [clarabel.PSDTriangleConeT(n), clarabel.NonnegativeConeT(nv)], AJ).solve()
    return None if str(s.status) not in SOLVED else (float(s.x[0]), np.maximum(np.array(s.x[1:]), 0.0))


def normalize(M):
    """Matrix divided by its largest absolute entry (normalized margin of Sec. IV-D)."""
    return M / max(np.linalg.norm(M) if NORM_FROB else np.abs(M).max(), 1e-300)


def max_eigval(M):
    """Largest eigenvalue of the symmetric part."""
    return float(np.linalg.eigvalsh(0.5 * (M + M.T)).max())


def lin(f, b, n):
    """Quadratic form of b - f z >= 0 in [z; 1]."""
    w, e = np.r_[-f, b], np.eye(n)[-1]
    return 0.5 * (np.outer(w, e) + np.outer(e, w))


def prod(f, b, g, d):
    """Quadratic form of the product (b - f z)(d - g z) >= 0 in [z; 1]."""
    u, v = np.r_[-f, b], np.r_[-g, d]
    return 0.5 * (np.outer(u, v) + np.outer(v, u))
