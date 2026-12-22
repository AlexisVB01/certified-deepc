"""Set of predictors compatible with the noisy data (Lemma 2, eqs. (3)-(5)): L*, polytope F(L*), its vertices and a centered covering ellipsoid."""
import itertools

import numpy as np
from scipy.optimize import linprog
from scipy.spatial import HalfspaceIntersection

from .data import windows
from .optim import LPO


def L_star(cfg, X, y, v, e=0.0):
    """L* of eq. (4): max ||f_y||_1 over S = {f : |y - f x| <= v (1 + ||f_y||_1) + e on every sample}, one LP per orthant of f_y; e bounds the process disturbance."""
    T, D, det = cfg.T, cfg.D, {}
    for s in itertools.product((1, -1), repeat=T):
        sv = np.r_[np.zeros(T), s]
        A = np.vstack([-X.T - v * sv, X.T - v * sv, np.diag(np.r_[np.zeros(T), -np.array(s)])[T:]])
        r = linprog(-sv, A_ub=A, b_ub=np.r_[v + e - y, v + e + y, np.zeros(T)], bounds=[(None, None)] * D, method="highs", options={**LPO, "time_limit": 600.0})
        det[str(s)] = {"state": {0: "optimal", 2: "empty", 3: "unbounded"}.get(r.status, f"other {r.status}"), "L": float(-r.fun) if r.status == 0 else None}
    if any(d["state"] not in ("optimal", "empty") for d in det.values()):
        return np.inf, det
    return max(d["L"] for d in det.values() if d["L"] is not None), det


def predictor_set(cfg, U, Yn, v, f0=None, e=0.0):
    """Predictor set: f (least squares), L*, wb = v (1 + L*) + e, vertices V (in d = f' - f) and ellipsoid P (|d xi| <= sqrt(xi'P xi))."""
    X, y = windows(cfg, U, Yn)
    L, det = L_star(cfg, X, y, v, e)
    f = y @ np.linalg.pinv(X, rcond=1e-12)
    result = {"f": f, "L": L, "orthants": det, "norm1_fy": float(np.abs(f[cfg.T:]).sum()), "X": X, "y": y, "v": v, "e": e}
    if not np.isfinite(L):
        return {**result, "informative": False}
    wb = (v * (1 + L) + e) * (1 + 1e-9) + 1e-9
    s = np.linalg.norm(X, axis=1)
    A, b = np.vstack([X.T, -X.T]) / s[None, :], np.r_[y - f @ X + wb, f @ X - y + wb]
    if np.any(b <= 0):
        return {**result, "informative": True, "empty": True}
    hs = HalfspaceIntersection(np.hstack([A, -b[:, None]]), np.zeros(cfg.D))
    V = np.unique(np.round(hs.intersections[np.all(np.isfinite(hs.intersections), axis=1)] / s[None, :], 12), axis=0)
    P = mvee_centered(V)
    result.update({"informative": True, "empty": False, "wb": wb, "wb_over_v": wb / v, "V": V, "P": P, "halfwidth": float(np.sqrt(np.linalg.eigvalsh(P).max())), "A_des": A, "b_des": b, "scale": s})
    if f0 is not None:
        result["f0_inside"] = bool(np.all(A @ ((f0 - f) * s) <= b + 1e-12))
        result["f0_in_ellipsoid"] = float((f0 - f) @ np.linalg.solve(P, f0 - f))
    return result


def mvee_centered(V, tol=1e-6, it=20000):
    """Minimum-volume ellipsoid centered at 0 containing +-V (rows): P with V'P^-1 V <= 1."""
    V = np.vstack([V, -V])
    n, m = V.shape
    u = np.full(n, 1 / n)
    for _ in range(it):
        X = V.T @ (V * u[:, None])
        M = np.einsum("ij,jk,ik->i", V, np.linalg.inv(X), V)
        j = int(np.argmax(M))
        if M[j] <= m * (1 + tol):
            break
        st = (M[j] - m) / (m * (M[j] - 1))
        u = (1 - st) * u
        u[j] += st
    return m * X * float(np.max(np.einsum("ij,jk,ik->i", V, np.linalg.inv(m * X), V)))


def summary(tb):
    """Scalar summary of a predictor set (L*, ||f_y||_1, half-width, f_0 inside, number of vertices)."""
    return {k: tb[k] for k in ("L", "norm1_fy", "wb_over_v", "halfwidth", "f0_inside", "f0_in_ellipsoid") if k in tb} | {"vertices": len(tb["V"]) if "V" in tb else None}
