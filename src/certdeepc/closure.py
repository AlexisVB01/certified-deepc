"""Closure by adjacency of an explicit law, with an exact criterion of coverage.

A facet of the closed critical region of active set A comes from one constraint i, and this decides what is on the other side (G: rows of A_z):
  (l) the multiplier of i reaches zero: every point of the facet belongs to the closed region of A minus i;
  (c) constraint i becomes active and G_i is independent of the active rows: every point of the facet belongs to the closed region of A plus i;
  (s) constraint i becomes active and G_i = sum_k alpha_k G_k over the active rows: every point of the facet belongs to the closed region of
      A plus i minus k for some k with alpha_k > 0 (ratio test of the multipliers);
  (x) as (s) with every alpha_k <= 0: no feasible point beyond; the facet is a facet of the domain X, with Farkas certificate (1, -alpha);
  (b) the facet is a facet of the window box.
Hence, if for every facet the region(s) named above are full-dimensional and belong to the law, every facet has a region on its other side or is a facet
of X, and the regions cover X: a union of finitely many closed full-dimensional polytopes different from X has a facet with an open piece without region
on its other side. The check is combinatorial. As a second, independent check, the volumes of the regions must add up to the volume of X. The affine maps and the LPs of the closure use 60 digits, with the double-precision data of the QP taken
as exact: the regions that a numerical step misses are thin (down to 1e-10) and have nearly dependent active rows.
"""
import time
from decimal import Decimal, localcontext
from math import factorial

import numpy as np
from scipy.spatial import ConvexHull, HalfspaceIntersection, QhullError

from .coverage import facet_gaps
from .optim import cheb, no_net, row_norm

PREC, PIVOT, ZERO, FLAT, RADIUS, ALPHA = 60, Decimal("1e-20"), Decimal("1e-40"), Decimal("1e-12"), Decimal("1e-14"), Decimal("1e-9")   # ALPHA: smaller coefficients of dependent rows are rounding of the data
ONE = Decimal(1)
_dec = np.vectorize(lambda x: Decimal(float(x)), otypes=[object])
_flo = np.vectorize(float, otypes=[float])


def solve(A, B):
    """X with A X = B by Gauss-Jordan elimination with pivoting; None if a pivot is below PIVOT (A scaled to unit diagonal)."""
    A, B, n = A.copy(), B.copy(), len(A)
    for j in range(n):
        p = j + max(range(n - j), key=lambda i: abs(A[j + i, j]))
        if abs(A[p, j]) <= PIVOT:
            return None
        if p != j:
            A[[j, p]], B[[j, p]] = A[[p, j]], B[[p, j]]
        q = A[j, j]
        A[j], B[j] = A[j] / q, B[j] / q
        for i in range(n):
            if i != j and A[i, j] != 0:
                q = A[i, j]
                A[i], B[i] = A[i] - q * A[j], B[i] - q * B[j]
    return B


def _simplex(c, A, b, W, Bi, r, limit=2000):
    """max c'x subject to A x <= b from the vertex with basis W, inverse Bi and slacks r. Returns (basis, inverse, slacks); None if unbounded."""
    W, Bi, r = list(W), Bi.copy(), r.copy()
    for it in range(limit):
        y = c.dot(Bi)
        k = min(range(len(W)), key=lambda q: y[q]) if it < 200 else next((q for q in sorted(range(len(W)), key=lambda q: W[q]) if y[q] < -ZERO), 0)
        if y[k] >= -ZERO:
            return W, Bi, r
        s = -A.dot(Bi[:, k])
        t, e = None, -1
        for i in range(len(r)):
            if s[i] > ZERO and i not in W:
                q = (r[i] if r[i] > 0 else Decimal(0)) / s[i]
                if t is None or q < t or (q == t and i < e):
                    t, e = q, i
        if t is None:
            return None
        r = r - t * s
        w = A[e].dot(Bi)
        col = Bi[:, k] / w[k]
        Bi = Bi - np.outer(col, w)
        Bi[:, k] = col
        r[e] = Decimal(0)
        W[k] = e
    raise RuntimeError("simplex: iteration limit")


def chebyshev(F, b, cap=ONE, big=Decimal(10), rows=None):
    """Largest r <= cap with F x + r <= b on the rows (all by default; the others keep F x <= b) and |x_i| <= big; returns (x, r)."""
    m, n = F.shape
    e = np.array([ONE if rows is None or i in rows else Decimal(0) for i in range(m)], dtype=object)
    I = _dec(np.eye(n))
    z = np.array([Decimal(0)] * n, dtype=object)
    A = np.vstack([np.column_stack([F, e]), np.column_stack([-I, z]), np.column_stack([I, z]), np.r_[z, ONE][None, :]])
    d = np.r_[b, np.array([big] * (2 * n), dtype=object), cap]
    x0 = np.array([-big] * n, dtype=object)
    if rows is not None:
        raise ValueError
    s0 = np.r_[b - F.dot(x0), cap]
    k = min(range(m + 1), key=lambda i: s0[i])
    r0 = s0[k]
    row = k if k < m else m + 2 * n
    W = [m + i for i in range(n)] + [row]
    Bi = _dec(np.zeros((n + 1, n + 1)))
    for i in range(n):
        Bi[i, i] = -ONE
        Bi[n, i] = A[row, i]
    Bi[n, n] = ONE
    W, Bi, _ = _simplex(np.r_[z, ONE], A, d, W, Bi, d - A.dot(np.r_[x0, r0]))
    x = Bi.dot(d[W])
    return x[:-1], x[-1], (W, m, n)


def facets(F, b):
    """Indices of the irredundant rows of the full-dimensional polytope {F x <= b} (bounded, rows normalized)."""
    m, n = F.shape
    x, r, (W, _, _) = chebyshev(F, b, Decimal(0))
    keep = np.arange(m)
    W = [i for i in W if i < m]
    if r != 0 or len(W) != n:                                       # vertex on the auxiliary box or empty
        raise RuntimeError("facets: no vertex")
    Bi = solve(F[W], _dec(np.eye(n)))
    s = b - F.dot(x)
    s[W] = Decimal(0)
    A, d, j = F, b, 0
    while j < len(keep):
        W1, B1, s1 = W, Bi, s.copy()
        s1[j] = s1[j] + ONE
        d1 = d.copy()
        d1[j] = d1[j] + ONE
        if j in W1:                                                 # row j is relaxed: leave the vertex along the edge on which it increases
            k = W1.index(j)
            t, e, q = None, -1, A.dot(B1[:, k])
            for i in range(len(s1)):
                if q[i] > ZERO and (i not in W1 or i == j):
                    u = (s1[i] if s1[i] > 0 else Decimal(0)) / q[i]
                    if t is None or u < t:
                        t, e = u, i
            s1 = s1 - t * q
            w = A[e].dot(B1)
            col = B1[:, k] / w[k]
            B1 = B1 - np.outer(col, w)
            B1[:, k] = col
            s1[e] = Decimal(0)
            W1 = W1[:k] + [e] + W1[k + 1:]
        W1, B1, s1 = _simplex(A[j], A, d1, W1, B1, s1)
        if ONE - s1[j] > FLAT:                                      # max f_j x = b_j + 1 - slack
            j += 1
            continue
        o = np.arange(len(keep)) != j
        W, Bi = [i - (i > j) for i in W1], B1
        A, d, keep = A[o], d[o], keep[o]
        s = d - A.dot(Bi.dot(d[W]))
        s[W] = Decimal(0)
    return keep


class Regions:
    """Critical regions of a DeePC case in 60-digit arithmetic."""

    def __init__(self, cs):
        self.cs, m, cfg = cs, len(cs.Az), cs.cfg
        G, Ax, b, H, F = (_dec(q) for q in (cs.Az, cs.Ax, cs.b, cs.H, cs.F))
        d = np.array([h.sqrt() for h in np.diag(H)], dtype=object)
        X = solve(H / d[:, None] / d[None, :], np.hstack([G.T, F]) / d[:, None]) / d[:, None]
        self.HG, self.HF, self.Ax, self.b = X[:, :m], X[:, m:], Ax, b
        self.S, self.T = G.dot(self.HG), Ax - G.dot(self.HF)       # G H^{-1} G' and A_x - G H^{-1} F
        self.scale = [ONE / self.S[i, i].sqrt() if self.S[i, i] > PIVOT else ONE for i in range(m)]
        self.M, self.N, self.C, self.U0 = _dec(cs.M), _dec(cs.N), _dec(cs.Cg), _dec(cs.U0)
        self.Fb, self.bb = _dec(cfg.F_box), _dec(cfg.b_box)
        self.discarded = 0.0

    def _inv(self, a, B):
        """S_aa^{-1} B, or None if the active rows are dependent."""
        d = np.array([self.scale[i] for i in a], dtype=object)
        X = solve(self.S[np.ix_(a, a)] * d[:, None] * d[None, :], B * d[:, None])
        return None if X is None else X * d[:, None]

    def combination(self, a, i):
        """alpha with G_i = sum_k alpha_k G_k if row i depends on the independent rows a, else None."""
        if self.S[i, i] <= PIVOT:
            return np.array([Decimal(0)] * len(a), dtype=object)
        if not a:
            return None
        al = self._inv(a, self.S[np.ix_(a, [i])])[:, 0]
        return al if self.S[i, i] - self.S[i, a].dot(al) <= PIVOT * self.S[i, i] else None

    def polytope(self, a):
        """Rows (F, b) of the closed critical region with the box, labels of the rows and maps (Kz, kz), or None if the active rows are dependent or a constant row fails."""
        s = set(a)
        no = [i for i in range(len(self.b)) if i not in s]
        if a:
            X = self._inv(a, np.hstack([self.T[a], -self.b[a][:, None]]))
            if X is None:
                return None
            Lx, l0 = X[:, :-1], X[:, -1]
            Kz, kz = -self.HF - self.HG[:, a].dot(Lx), -self.HG[:, a].dot(l0)
            F, b = np.vstack([self.T[no] - self.S[np.ix_(no, a)].dot(Lx), -Lx]), np.r_[self.b[no] + self.S[np.ix_(no, a)].dot(l0), l0]
        else:
            Kz, kz, F, b = -self.HF, np.array([Decimal(0)] * len(self.HF), dtype=object), self.T[no], self.b[no]
        n = [sum(x * x for x in r).sqrt() for r in F]
        ok = [k for k in range(len(F)) if n[k] > FLAT]
        if any(b[k] < -FLAT for k in range(len(F)) if n[k] <= FLAT):
            return None
        lab = [("c", i) for i in no] + [("l", i) for i in a]
        return np.vstack([[F[k] / n[k] for k in ok], self.Fb]), np.r_[np.array([b[k] / n[k] for k in ok], dtype=object), self.bb], [lab[k] for k in ok] + [("b", j) for j in range(len(self.bb))], Kz, kz

    def forms(self, Kz, kz):
        """V = xi'H xi + h'xi + c on the region with maps (Kz, kz), 60 digits: (H, h, c)."""
        Gx, g0 = self.M + self.N.dot(Kz), self.N.dot(kz)
        Cg = self.C.dot(g0)
        return Gx.T.dot(self.C.dot(Gx)), 2 * Gx.T.dot(Cg), g0.dot(Cg)

    def region(self, a, vertices=False):
        """Critical region of an active set, with the fields of Case.region plus the labels of its facets and its inradius; None if not full-dimensional."""
        a = list(a)
        P = self.polytope(a)
        if P is None:
            return None
        F, b, lab, Kz, kz = P
        x, r, _ = chebyshev(F, b)
        if r <= RADIUS:
            self.discarded = max(self.discarded, float(r))
            return None
        k = facets(F, b)
        Gx, g0 = self.M + self.N.dot(Kz), self.N.dot(kz)
        H, h, c = self.forms(Kz, kz)
        Ku, ku, H = _flo(self.U0.dot(Gx)), _flo(self.U0.dot(g0)), _flo(H)
        one, F2, b2, own = len(ku) == 1, _flo(F[k]), _flo(b[k]), np.array([lab[i][0] != "b" for i in k])
        reg = {"active": tuple(a), "F": F2[own], "b": b2[own], "Fall": F2, "ball": b2, "Ku": Ku.ravel() if one else Ku, "ku": float(ku[0]) if one else ku, "H": 0.5 * (H + H.T), "h": _flo(h), "c": float(c), "center": _flo(x),
               "_labels": [lab[i] for i in k], "_radius": float(r), "_exact": (F[k], b[k])}
        if vertices:
            reg["vertices"], reg["volume"] = vertices_volume(F2, b2, reg["center"])
        return reg

    def neighbours(self, a, label):
        """Candidate active sets on the other side of a facet, or its Farkas row (h, d) if it is a facet of X, or None on the box."""
        kind, i = label
        if kind == "b":
            return None
        if kind == "l":
            return [tuple(k for k in a if k != i)]
        al = self.combination(list(a), i)
        if al is None:
            return [tuple(sorted((*a, i)))]
        up = [k for k, x in zip(a, al) if x > ALPHA]
        if up:
            return [tuple(sorted({*a, i} - {k})) for k in up]
        q = [ONE] + [-x if x < 0 else Decimal(0) for x in al]
        h, d = sum(w * self.Ax[k] for w, k in zip(q, [i, *a])), sum(w * self.b[k] for w, k in zip(q, [i, *a]))
        n = sum(x * x for x in h).sqrt()
        return h / n, d / n


def meets(g, B):
    """True if a facet row (F, b, j) of a region has a common (D-1)-dimensional part with the closed polytope B = (F, b)."""
    F, b, j = g
    o = np.arange(len(b)) != j
    f, d = F[j], b[j]
    k = max(range(len(f)), key=lambda i: abs(f[i]))                # eliminate x_k = (d - f_rest x_rest) / f_k
    rest = [i for i in range(len(f)) if i != k]
    A, q = np.vstack([F[o], B[0]]), np.r_[b[o], B[1]]
    A1, q1 = A[:, rest] - np.outer(A[:, k] / f[k], f[rest]), q - A[:, k] * d / f[k]
    n = [sum(x * x for x in r).sqrt() for r in A1]
    if any(q1[i] < -FLAT for i in range(len(n)) if n[i] <= FLAT):
        return False
    ok = [i for i in range(len(n)) if n[i] > FLAT]
    return chebyshev(np.array([A1[i] / n[i] for i in ok]), np.array([q1[i] / n[i] for i in ok], dtype=object))[1] > RADIUS


def volume(F, b):
    """Volume of the bounded polytope {F x <= b} by Lawrence's formula, sum over the vertices v of (c'v)^D / (D! |det F_v| prod gamma_i) with c = F_v' gamma.
    The vertices are visited by pivots, in the current decimal context; b is perturbed by less than 1e-30 so that every vertex is simple. Returns (volume, number of vertices)."""
    m, D = F.shape
    r = np.random.default_rng(0)
    b = b + np.array([Decimal(int(k)) * Decimal("1e-39") for k in r.integers(1, 10 ** 9, m)], dtype=object)
    c = np.array([Decimal(int(k)) / 10 ** 9 for k in r.integers(10 ** 8, 10 ** 9, D)], dtype=object)
    x, _, (W, _, _) = chebyshev(F, b, Decimal(0))
    W = [i for i in W if i < m]
    A, det = F[W].copy(), ONE                                       # determinant by elimination
    for j in range(D):
        p = j + max(range(D - j), key=lambda i: abs(A[j + i, j]))
        A[[j, p]] = A[[p, j]]
        det *= abs(A[j, j])
        for i in range(j + 1, D):
            A[i] = A[i] - (A[i, j] / A[j, j]) * A[j]
    Bi = solve(F[W], _dec(np.eye(D)))
    s = b - F.dot(Bi.dot(b[W]))
    s[W] = Decimal(0)
    # state: basis, T = F B^{-1}, slacks, gamma = c'B^{-1}, value c'v, |det|
    todo, seen, total = [(W, F.dot(Bi), s, c.dot(Bi), c.dot(Bi.dot(b[W])), det)], {frozenset(W)}, Decimal(0)
    while todo:
        W, T, s, g, val, det = todo.pop()
        q = det
        for y in g:
            q *= y
        total += val ** D / q
        for k in range(D):
            t, e = None, -1
            for i in range(m):
                if T[i, k] < -ZERO and s[i] != 0:
                    u = s[i] / -T[i, k]
                    if t is None or u < t:
                        t, e = u, i
            V = W[:k] + [e] + W[k + 1:]
            f = frozenset(V)
            if f in seen:
                continue
            seen.add(f)
            w, col = T[e], T[:, k] / T[e, k]
            T1 = T - np.outer(col, w)
            T1[:, k] = col
            s1 = s + t * T[:, k]
            s1[e] = Decimal(0)
            g1 = g - (g[k] / w[k]) * w
            g1[k] = g[k] / w[k]
            todo.append((V, T1, s1, g1, val - t * g[k], det * abs(w[k])))
    return abs(total) / factorial(D), len(seen)


def scaled_vertices(F, b, x):
    """Vertices of a polytope with interior point x, computed in the coordinates t of its analytic ellipsoid (thin polytopes become round): (vertices, t, semi-axes)."""
    y, q, n = np.zeros(len(x)), b - F @ x, len(x)
    for _ in range(80):
        A = F / (q - F @ y)[:, None]
        d = -np.linalg.lstsq(A, np.ones(len(A)), rcond=1e-15)[0]
        m = np.max(A @ d)
        y1 = y + (min(1.0, 0.9 / m) if m > 0 else 1.0) * d
        if np.any(q - F @ y1 <= 0):
            break
        y = y1
        if np.linalg.norm(A @ d) < 1e-6:
            break
    s = q - F @ y
    V, e = np.linalg.svd(F / s[:, None], full_matrices=False)[2], np.linalg.svd(F / s[:, None], compute_uv=False)
    G = (F / s[:, None]) @ V.T / e                                  # G t <= 1 with x = x_0 + y + V' (t / e)
    v = HalfspaceIntersection(np.hstack([G, -np.ones((len(G), 1))]), np.zeros(n)).intersections
    v = np.unique(np.round(v[np.all(np.isfinite(v), axis=1)], 10), axis=0)
    return (v / e) @ V + y + x, v, e


def vertices_volume(F, b, x):
    """Vertices and volume of a polytope with interior point x."""
    P, v, e = scaled_vertices(F, b, x)
    try:
        vol = ConvexHull(v).volume
    except QhullError:
        vol = ConvexHull(v, qhull_options="QJ").volume
    return P, float(vol / np.prod(e))


def close(cs, law, vertices=None, limit=7200):
    """Law with every region reachable by adjacency, the exact facets of X and the counts of the criterion (law["closure"]); regions already present keep their position."""
    with localcontext() as ctx:
        ctx.prec = PREC
        return _close(cs, law, vertices, limit)


def _close(cs, law, vertices, limit):
    t0, R, regs, dead, rows = time.time(), Regions(cs), {}, set(), []
    old = list(dict.fromkeys(tuple(sorted(int(i) for i in g["active"])) for g in law["regions"]))
    vertices = "vertices" in law["regions"][0] if vertices is None else vertices
    count = {"facets": 0, "paired": 0, "boundary": 0, "open": 0}
    queue = list(old)

    def exists(a):
        if a in regs:
            return True
        if a in dead:
            return False
        g = R.region(a, vertices)
        if g is None:
            dead.add(a)
            return False
        regs[a] = g
        queue.append(a)
        return True

    old_in = [a for a in old if exists(a)]
    queue, open_ = list(old_in), []
    while queue:
        if time.time() - t0 > limit:
            raise RuntimeError("closure: time limit")
        a = queue.pop(0)
        g = regs[a]
        for j, lab in enumerate(g["_labels"]):
            q = R.neighbours(a, lab)
            count["facets"] += 1
            if q is None:
                count["boundary"] += 1
            elif isinstance(q, tuple):
                count["boundary"] += 1
                rows.append(q)
            elif len(q) == 1 and exists(q[0]):
                count["paired"] += 1
            else:                                                  # swap: every candidate that shares a (D-1)-dimensional part must be a region
                need = [c for c in q if (P := R.polytope(list(c))) is not None and meets((*g["_exact"], j), P[:2])]
                if need and all([exists(c) for c in need]):
                    count["paired"] += 1
                else:
                    count["open"] += 1
                    open_.append((a, lab, need))
    hk, dk, X = domain(cs, rows, law)
    vol = sum(volume(*g["_exact"])[0] for g in regs.values())
    vX = volume(*X)[0]
    new = sorted((a for a in regs if a not in set(old)), key=lambda a: -regs[a]["_radius"])
    out = {k: x for k, x in law.items() if k not in ("volume", "volume_sum", "gaps", "V_min_gaps", "without_region", "active_tried", "complete")}
    out["case"] = cs
    out.update({"regions": [{k: x for k, x in regs[a].items() if k[0] != "_"} for a in old_in + new], "hk": hk, "dk": dk, "complete": count["open"] == 0,
                "closure": {**count, "regions_before": len(old), "regions": len(regs), "added": len(new), "dropped": len(old) - len(old_in), "smallest_radius": min(g["_radius"] for g in regs.values()), "largest_discarded_radius": R.discarded, "facets_X": len(hk), "facets_X_before": len(law["hk"]), "volume_error_rel": float(vol / vX - 1), "time_s": round(time.time() - t0, 1)},
                "volume": float(vX), "volume_sum": float(vol)})
    if open_:
        out["closure"]["open_list"] = [[list(a), list(lab), [list(c) for c in need]] for a, lab, need in open_]
    return out


def domain(cs, rows, law=None):
    """Irredundant facets (h, d) of X inside the window box, and X with 60 digits; facets already listed in the law keep their position."""
    cfg = cs.cfg
    Fb, bb = _dec(cfg.F_box), _dec(cfg.b_box)
    if not rows:
        return np.zeros((0, cfg.D)), np.zeros(0), (Fb, bb)
    F, b = np.array([h for h, _ in rows]), np.array([d for _, d in rows], dtype=object)
    _, i = np.unique(np.round(np.column_stack([_flo(F), _flo(b)]), 9), axis=0, return_index=True)
    F, b = np.vstack([F[i], Fb]), np.r_[b[i], bb]
    all_ = facets(F, b)
    k = [j for j in all_ if j < len(i)]
    H, d, X = _flo(F[k]), _flo(b[k]), (F[all_], b[all_])
    if law is not None and len(law["hk"]):
        pos = [min((q for q in range(len(law["hk"])) if np.abs(law["hk"][q] - h).max() < 1e-6 and abs(law["dk"][q] - e) < 1e-6), default=10 ** 6 + n) for n, (h, e) in enumerate(zip(H, d))]
        o = np.argsort(pos, kind="stable")
        H, d = H[o], d[o]
    return H, d, X


def certify(law, pool, volume=True, geometric=True):
    """Check in double precision, independent of the active sets: facets without region on the other side (polytope difference) and sum of the volumes of the regions against the volume of X."""
    cfg, out = law["cfg"], {}
    Fx, bx = row_norm(np.vstack([law["hk"], cfg.F_box]), np.r_[law["dk"], cfg.b_box])
    regs = [row_norm(g["Fall"], g["ball"]) for g in law["regions"]]
    if geometric:
        r = pool.map(facet_gaps, [(i, regs, Fx, bx, None) for i in range(len(regs))], chunksize=1)
        out.update({"interior_facets": sum(q[1] for q in r), "facets_uncovered": sum(len(q[2]) for q in r), "largest_gap_radius": max((g["radius"] for q in r for g in q[2]), default=0.0)})
    if volume:
        X = pool.map(_volume, [(F, b, g["center"]) for (F, b), g in zip(regs, law["regions"])] + [(*no_net(Fx, bx), None)], chunksize=1)
        out.update({"volume_sum": float(sum(X[:-1])), "volume_X": X[-1], "volume_error_rel": float(sum(X[:-1]) / X[-1] - 1)})
    return out


def _volume(a):
    F, b, x = a
    return vertices_volume(F, b, cheb(F, b)[0] if x is None else x)[1]
