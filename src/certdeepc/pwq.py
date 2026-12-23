"""Baseline: piecewise-quadratic Lyapunov function synthesized over the regions of the law (Johansson and Rantzer, 1998; discrete time, no continuity imposed), with the same predictor
ellipsoid, the same tests (Y) and (I) and the same acceptance of the LMIs as the certificate with U = V + xi'W xi. The DeePC value function is not used.

On part i the function is w_i(xi) = [xi; 1]'P_i [xi; 1] (homogeneous on the part that contains the origin). One SDP in all P_i and all multipliers imposes
  w_i >= eps |xi|^2 on part i;  w_i >= 1 where (Y) or (I) can fail;  w_j(xi+) <= w_i(xi) - eps |xi|^2 on every cell {xi in part i, (Y), (I), xi+ in part j},
so {w <= 1} is invariant and satisfies the constraints. The cost is the sum of max(0, w - 1) over windows sampled in the domain, reweighted to enlarge {w <= 1}.
"""
import time

import clarabel
import numpy as np
import scipy.sparse as sp

from .config import MARGIN_MIN
from .optim import SOLVED, cell_scale, cheb, lin, lp_max, no_net, normalize, prod, row_norm, svec
from .verification import margin, next_regions, origin_margin

EPS, DELTA = 1e-3, 1e-6


def refine(parts, dm):
    """Parts split by the part that contains the nominal next window."""
    out = []
    for g in parts:
        A = dm.cfg.SH + np.outer(np.eye(dm.cfg.D)[dm.cfg.IU], g["k"]) + np.outer(np.eye(dm.cfg.D)[dm.cfg.IY], dm.f)
        m = np.eye(dm.cfg.D)[dm.cfg.IU] * g["c"]
        for q in parts:
            F, b = row_norm(np.vstack([g["F"], q["F"] @ A]), np.r_[g["b"], q["b"] - q["F"] @ m])
            Fb, bb = np.vstack([F, dm.cfg.F_box]), np.r_[b, dm.cfg.b_box]
            if cheb(Fb, bb)[1] > 0:
                F, b = no_net(Fb, bb)
                out.append({"F": F, "b": b, "k": g["k"], "c": g["c"]})
    return out


def _sym(D, homogeneous):
    """Basis of the symmetric matrices P_i: homogeneous quadratic, or full with affine terms."""
    n, B = D if homogeneous else D + 1, []
    for i in range(n):
        for j in range(i, n):
            E = np.zeros((D + 1, D + 1))
            E[i, j] = E[j, i] = 1.0
            B.append(E)
    return np.array(B)


def solid(F, b):
    """Irredundant rows of a set, widened by at most 1e-5 if it is too thin to be scaled (the condition is then imposed on a larger set, so it stays valid)."""
    F, b = no_net(F, b)
    for q in (0.0, 1e-8, 1e-7, 1e-6, 1e-5):
        if cell_scale(F, b + q) is not None:
            return F, b + q
    raise RuntimeError("set without interior")


def next_tests(dm, g, hk, dk):
    """(A, m, S, s): next window A z + m of a part g and the constraints S z <= s of (Y) and (I). A domain with several outputs provides its own."""
    if hasattr(dm, "next_tests"):
        return dm.next_tests(g, hk, dk)
    cfg, (A, m) = dm.cfg, next_regions(dm, g)
    return A, m, np.vstack([A[cfg.IY], -A[cfg.IY], hk @ A]), np.r_[cfg.y_max - m[cfg.IY], -cfg.y_inf + m[cfg.IY], dk - hk @ m]


class Synthesis:
    """Cells and constraints of the synthesis for one law, partition and predictor set."""

    def __init__(self, parts, dm, hk, dk, common=False, limit=np.inf, max_nonzeros=np.inf):
        """parts: regions {F, b, k, c} of the law; hk, dk: facets of X; common: one quadratic function for all the parts;
        limit: seconds for the whole synthesis (TimeoutError); max_nonzeros: largest SDP that is built (MemoryError)."""
        self.deadline, self.max_nonzeros = time.time() + limit, max_nonzeros
        rad = [cheb(*row_norm(np.vstack([g["F"], hk, dm.cfg.F_box]), np.r_[g["b"], dk, dm.cfg.b_box]))[1] for g in parts]
        parts = [g for g, r in zip(parts, rad) if r > 0]          # parts that meet X
        self.parts, self.dm, self.common = parts, dm, common
        cfg, D, n = dm.cfg, dm.cfg.D, dm.n
        self.J = np.zeros((D + 1, n + 1))
        self.J[:D, :D], self.J[D, n] = np.eye(D), 1.0
        self.home = [bool(np.all(g["b"] > 1e-9)) and bool(np.all(np.abs(g["c"]) < 1e-9)) for g in parts]
        self.basis = [_sym(D, h or common) for h in self.home]
        self.first = np.zeros(len(parts) + 1, int) if common else np.r_[0, np.cumsum([len(b) for b in self.basis])]
        self.n_P = len(self.basis[0]) if common else int(self.first[-1])
        Fe, be = dm.extra()
        pad = lambda F: np.hstack([F, np.zeros((len(F), n - D))])
        self.cells, self.fails, self.pos, self.dropped = [], [], [], max([0.0] + [r for r in rad if r <= 0])
        for i, g in enumerate(parts):
            self._clock()
            F0, b0 = solid(*row_norm(np.vstack([g["F"], hk, cfg.F_box]), np.r_[g["b"], dk, cfg.b_box]))
            self.pos.append((i, F0, b0))
            F1, b1 = row_norm(np.vstack([pad(F0), Fe.reshape(-1, n)]), np.r_[b0, be])
            A, m, S, s = next_tests(dm, g, hk, dk)
            act = [r for r in range(len(s)) if lp_max(S[r], F1, b1) > s[r] + 1e-9]
            for r in act:
                F, b = row_norm(np.vstack([F1, -S[r]]), np.r_[b1, -s[r]])
                if cheb(F, b)[1] > 0:
                    self.fails.append((i, *solid(F, b)))
            F2, b2 = row_norm(np.vstack([F1, S[act]]), np.r_[b1, s[act]])
            for j, q in enumerate(parts):
                F, b = row_norm(np.vstack([F2, q["F"] @ A]), np.r_[b2, q["b"] - q["F"] @ m])
                r = cheb(F, b)[1]
                if r <= 0:
                    self.dropped = max(self.dropped, r)
                    continue
                F, b = solid(F, b)
                Z = np.vstack([np.hstack([A, m[:, None]]), np.eye(n + 1)[-1]])
                self.cells.append((i, j, F, b, Z, self.home[i] and i == j and bool(np.all(b > -1e-10))))

    def _clock(self):
        """TimeoutError after the time limit."""
        if time.time() > self.deadline:
            raise TimeoutError(f"time limit: {len(self.cells)} cells and {len(self.fails)} sets of (Y) and (I) so far")

    def forms(self):
        """All matrix inequalities: (list of (variable block, basis forms), constant form, F, b, forms of z?, homogeneous)."""
        D, J = self.dm.cfg.D, self.J
        I = np.diag(np.r_[np.ones(D), 0.0])
        one = np.diag(np.r_[np.zeros(D), 1.0])
        q = []
        for i, j, F, b, Z, o in self.cells:
            q.append(([(j, np.einsum("ap,kab,bq->kpq", Z, self.basis[j], Z)), (i, -np.einsum("ap,kab,bq->kpq", J, self.basis[i], J))], EPS * J.T @ I @ J, F, b, True, o))
        for i, F, b in self.fails:
            q.append(([(i, -np.einsum("ap,kab,bq->kpq", J, self.basis[i], J))], J.T @ one @ J, F, b, True, False))
        for i, F, b in self.pos:
            q.append(([(i, -self.basis[i])], EPS * I, F, b, False, self.home[i]))
        return q

    def _mults(self, F, b, z):
        if z:
            return self.dm.mults(F, b, True)
        n = self.dm.cfg.D + 1
        return [lin(f, x, n) for f, x in zip(F, b)] + [prod(F[i], b[i], F[j], b[j]) for i in range(len(F)) for j in range(i, len(F))]

    def solve(self, X, rounds=6):
        """Synthesis with the windows X (n, D) in the cost; returns the matrices P_i and the fraction of X inside, or None if the SDP is not solved."""
        nP, first = self.n_P, self.first
        part = self.where(X)
        Z = np.column_stack([X, np.ones(len(X))])
        G = np.zeros((len(X), nP))
        for i, B in enumerate(self.basis):
            s = part == i
            G[np.ix_(s, np.arange(first[i], first[i] + len(B)))] = np.einsum("na,kab,nb->nk", Z[s], B, Z[s])
        blocks, forms = [], self.forms()
        rows = lambda M0: len(M0) * (len(M0) + 1) // 2
        nz = sum(rows(M0) * (len(self.dm.Q) if home and z else 0 if home else len(F) + (len(self.dm.prod) + len(self.dm.Q) if z else 0) + len(F) * (len(F) + 1) // 2) for _, M0, F, _, z, home in forms)
        self.size = {"unknowns": nP, "matrix_inequalities": len(forms), "nonzeros_multipliers": int(nz)}
        if nz > self.max_nonzeros:
            raise MemoryError(f"SDP not built: {nz:.2g} nonzeros")
        for vs, M0, F, b, z, home in forms:
            n = len(M0)
            self._clock()
            if home:
                k = n - 1
                T, Ms = np.eye(n)[:, :k], ([m for m in self.dm.Q] if z else [])
            else:
                T = cell_scale(F, b)
                if T is None:
                    raise RuntimeError("cell without scaling")
                Ms = self._mults(F, b, z)
            t = lambda M: svec(0.5 * (T.T @ (M + M.T) @ T))
            size = len(t(M0))
            A = [sp.csc_matrix((size, nP))]
            P = np.zeros((size, nP))
            for i, B in vs:
                P[:, first[i]:first[i] + len(B)] += np.column_stack([t(x) for x in B])
            N = np.column_stack([svec(normalize(0.5 * T.T @ (M + M.T) @ T)) for M in Ms]) if Ms else np.zeros((size, 0))
            blocks.append((sp.csc_matrix(P), sp.csc_matrix(N), t(M0) + DELTA * svec(np.eye(T.shape[1])), T.shape[1]))
        nm = sum(b[1].shape[1] for b in blocks)
        nv, c0 = nP + len(X) + nm, nP + len(X)
        A, rhs, cones, at = [], [], [], 0
        for P, N, m0, k in blocks:
            A.append(sp.hstack([P, sp.csc_matrix((P.shape[0], c0 - nP + at)), N, sp.csc_matrix((P.shape[0], nm - at - N.shape[1]))], format="csc"))
            at += N.shape[1]
            rhs.append(-m0)
            cones.append(clarabel.PSDTriangleConeT(k))
        A.append(sp.hstack([sp.csc_matrix((nm, c0)), -sp.identity(nm, format="csc")], format="csc"))
        rhs.append(np.zeros(nm))
        A.append(sp.hstack([sp.csc_matrix(G), -sp.identity(len(X), format="csc"), sp.csc_matrix((len(X), nm))], format="csc"))
        rhs.append(np.ones(len(X)))
        A.append(sp.hstack([sp.csc_matrix((len(X), nP)), -sp.identity(len(X), format="csc"), sp.csc_matrix((len(X), nm))], format="csc"))
        rhs.append(np.zeros(len(X)))
        cones.append(clarabel.NonnegativeConeT(nm + 2 * len(X)))
        A, rhs = sp.vstack(A, format="csc"), np.concatenate(rhs)
        w, best, aj = np.ones(len(X)) / len(X), None, clarabel.DefaultSettings()
        aj.verbose = False
        self.size.update({"multipliers": nm, "nonzeros": int(A.nnz)})
        for _ in range(rounds):
            if np.isfinite(self.deadline):
                aj.time_limit = max(self.deadline - time.time(), 1.0)
            c = np.zeros(nv)
            c[nP:c0] = w
            s = clarabel.DefaultSolver(sp.csc_matrix((nv, nv)), c, A, rhs, cones, aj).solve()
            if str(s.status) not in SOLVED:
                self.status = str(s.status)
                break
            x = np.array(s.x)
            Ps = [np.tensordot(x[first[i]:first[i] + len(B)], B, axes=1) for i, B in enumerate(self.basis)]
            v = G @ x[:nP]
            q = {"P": Ps, "inside": float(np.mean(v <= 1)), "status": str(s.status)}
            if best is None or q["inside"] > best["inside"]:
                best = q
            w = 1 / (0.05 + np.maximum(v - 1, 0))
            w = w / w.sum()
        return best

    def where(self, X):
        """Index of the part of every window (first match; -1 outside)."""
        q = np.full(len(X), -1)
        for i, g in enumerate(self.parts):
            q[(q < 0) & np.all(X @ g["F"].T <= g["b"] + 1e-9, axis=1)] = i
        return q

    def value(self, X, Ps):
        """w at the windows X."""
        q, Z, out = self.where(X), np.column_stack([X, np.ones(len(X))]), np.full(len(X), np.inf)
        for i, P in enumerate(Ps):
            out[q == i] = np.einsum("na,ab,nb->n", Z[q == i], P, Z[q == i])
        return out

    def tasks(self, Ps):
        """Inequalities with P fixed, to validate each one with the acceptance rule of the other certificates."""
        return [(self.dm, M0 + sum(np.tensordot(self._x(Ps[i], i), B, axes=1) for i, B in vs), F, b, z, home) for vs, M0, F, b, z, home in self.forms()]

    def _x(self, P, i):
        """Coordinates of P in the basis of part i."""
        return np.array([P[np.nonzero(B)[0][0], np.nonzero(B)[1][0]] for B in self.basis[i]])


class _Only:
    """Multipliers of a set in xi alone."""

    def __init__(self, n):
        self.n, self.Q = n, []

    def mults(self, F, b, pairs):
        """Linear forms of the faces and, with pairs, their products."""
        n = self.n + 1
        return [lin(f, x, n) for f, x in zip(F, b)] + ([prod(F[i], b[i], F[j], b[j]) for i in range(len(F)) for j in range(i, len(F))] if pairs else [])


def t_validate(a):
    """Normalized margin of one inequality (worker); accepted above MARGIN_MIN."""
    dm, M0, F, b, z, home = a
    d = dm if z else _Only(len(M0) - 1)
    M0 = 0.5 * (M0 + M0.T)
    return origin_margin(d, M0) if home else margin(d, M0, F, b)


def accepted(margins):
    """True if every margin is above the common threshold."""
    return bool(min(margins) > MARGIN_MIN)
