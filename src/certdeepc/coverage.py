"""Coverage of a polytope by a list of polytopic regions, checked by LPs (no sampling).

If the union K of finitely many closed full-dimensional polytopes is not the whole convex domain X, the boundary of K inside X contains a relatively
open piece of a facet of some region with no region on the other side. Hence it suffices to check that every facet, moved outwards by DELTA and
intersected with X, is covered by the regions. The part of a moved facet that is not covered is computed by polytope difference in dimension D - 1;
what remains is reported when it contains a ball of radius RHO.

A gap does not affect a certificate whose level c is below the minimum of V on the exposed facet pieces: S_c is convex and contains the origin, so a
segment of S_c, or its image under the closed loop, can only reach the gap through an exposed piece, where U >= V > c; this contradicts U <= c in S_c
and U(xi+) <= U(xi) <= c, which is verified on the regions.
"""
import clarabel
import numpy as np
import scipy.sparse as sp
from scipy.linalg import null_space

from .optim import AJQ, LPO, SOLVED, linprog, row_norm

DELTA, RHO, IN_TOL = 1e-6, 1e-6, 1e-9


def cheb_strict(F, b):
    """Chebyshev center and radius; an LP that no method solves raises instead of being read as an empty set."""
    n = F.shape[1]
    for met in ("highs", "highs-ds", "highs-ipm"):
        s = linprog(np.r_[np.zeros(n), -1.0], A_ub=np.hstack([F, np.ones((len(b), 1))]), b_ub=b, bounds=[(None, None)] * n + [(None, 1.0)], method=met, options={k: x for k, x in LPO.items() if k != "time_limit"})
        if s.status == 0:
            return s.x[:n], float(s.x[-1])
    raise RuntimeError(f"Chebyshev LP not solved: {s.message}")


def uncovered(F, b, regs, rho=RHO, limit=20000):
    """Pieces of {F x <= b} outside the union of regs = [(F_k, b_k)] (normalized rows) that contain a ball of radius rho: list of (radius, center, F, b)."""
    todo, gaps, n = [(F, b)], [], 0
    while todo:
        F, b = todo.pop()
        n += 1
        if n > limit:
            raise RuntimeError("polytope difference: too many pieces")
        x, r = cheb_strict(F, b)
        if r <= rho:
            continue
        sl = np.array([np.min(bk - Fk @ x) for Fk, bk in regs])
        k = int(np.argmax(sl)) if len(sl) else -1
        if k < 0 or sl[k] < -IN_TOL:
            k = next((j for j in np.argsort(-sl) if cheb_strict(np.vstack([F, regs[j][0]]), np.r_[b, regs[j][1]])[1] > rho), None)
            if k is None:
                gaps.append((r, x, F, b))
                continue
        Fk, bk = regs[k]
        for j in range(len(Fk)):
            Fn, bn = np.vstack([F, Fk[:j], -Fk[j:j + 1]]), np.r_[b, bk[:j], -bk[j]]
            todo.append((Fn, bn))
    return gaps


def _slice(F, b, x0, N, R=100.0):
    """{t : F (x0 + N t) <= b}, or None if empty. Rows that are constant up to rounding on |t| <= R (X is much smaller) are decided directly."""
    G, q = F @ N, b - F @ x0
    n = np.linalg.norm(G, axis=1)
    if np.any(q < -R * n - 1e-12):
        return None
    ok = q < R * n
    return G[ok] / n[ok, None], q[ok] / n[ok]


def min_quadratic(q, x0, N, F, b):
    """Minimum of V = x'H x + h'x + c over x = x0 + N t, F t <= b (H >= 0): the smaller of the primal and dual values, or -inf if not solved."""
    H, h, c = q
    P = 2 * N.T @ H @ N
    s = clarabel.DefaultSolver(sp.csc_matrix(np.triu(0.5 * (P + P.T))), N.T @ (2 * H @ x0 + h), sp.csc_matrix(F), b, [clarabel.NonnegativeConeT(len(b))], AJQ).solve()
    return min(s.obj_val, s.obj_val_dual) + float(x0 @ H @ x0 + h @ x0 + c) if str(s.status) in SOLVED else -np.inf


def facet_gaps(a):
    """Facets of region i without full coverage on the other side. a = (i, regs, Fx, bx, V[, True]) with X = {Fx x <= bx} and V = (H, h, c) of region i or None; with True the piece itself is kept; returns (i, interior facets, gaps)."""
    i, regs, Fx, bx, V = a[:5]
    F, b = regs[i]
    inner, gaps = 0, []
    for j in range(len(F)):
        N = null_space(F[j:j + 1])
        x0 = F[j] * (b[j] + DELTA)
        o = np.arange(len(F)) != j
        q = _slice(np.vstack([F[o], Fx]), np.r_[b[o], bx], x0, N)
        if q is None or cheb_strict(*q)[1] <= RHO:
            continue
        inner += 1
        s = [_slice(Fk, bk, x0, N) for k, (Fk, bk) in enumerate(regs) if k != i]
        s = [x for x in s if x is not None]
        if any(len(x[0]) == 0 for x in s):
            continue
        for r, t, G, d in uncovered(*q, s):
            gaps.append({"region": i, "facet": j, "radius": r, "x": (x0 + N @ t).tolist(), "V_min": None if V is None else min_quadratic(V, x0, N, G, d)})
            if len(a) > 5:
                gaps[-1]["piece"] = (V, x0, N, G, d)
    return i, inner, gaps


def check(regs, Fx, bx, pool, V=None):
    """Coverage of X = {Fx x <= bx} by the regions: number of interior facets, list of gaps and, with V = [(H, h, c)] of every region, the minimum of V on the exposed pieces."""
    Fx, bx = row_norm(Fx, bx)
    regs = [row_norm(np.asarray(F), np.asarray(b)) for F, b in regs]
    rs = pool.map(facet_gaps, [(i, regs, Fx, bx, None if V is None else V[i]) for i in range(len(regs))], chunksize=1)
    gaps = [g for r in rs for g in r[2]]
    return {"regions": len(regs), "interior_facets": sum(r[1] for r in rs), "gaps": gaps, "V_min_exposed": None if V is None else min((g["V_min"] for g in gaps), default=np.inf)}
