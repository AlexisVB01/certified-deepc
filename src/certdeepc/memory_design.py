"""Memory term xi'W xi of U = V + xi'W xi (Sec. IV-B): design of W (diagonal or full) from data, and the lower bound kappa' of U / |xi|^2.
Uses only the explicit law from noisy data (V, u, domain), the replacement law and the predictor set (vertices or ellipsoid); not the plant.
"""
import cvxpy as cp
import numpy as np

from .deepc import V_law, samples, weight
from .optim import max_eigval, cheb, cell_scale, lin, normalize, row_norm, prod, sdp
from .laws import law_of, origin_gain
from .verification import form


def origin_region(law):
    """Critical region of the explicit law that contains the origin."""
    return law["regions"][int(np.argmin([np.linalg.norm(g["center"]) if np.allclose(g["h"], 0, atol=1e-7) else 1e9 for g in law["regions"]]))]


def design_W(law, f, R, Fv=None, P=None, full=False, n=100000, c_min=3.0, trace_max=50.0, floor=1e-3, c_max=np.inf):
    """Design of eq. (8): max t with U(xi+) - U(xi) <= -t |xi|^2 on domain samples with y at both ends of the predictor set, and on the origin cell for the whole set
    (vertices Fv: one LMI per vertex, with cuts; ellipsoid P centered at f: S-lemma). Variables W (diagonal or symmetric) and t; W >= floor I, trace(W) <= trace_max.
    The samples are those with V <= c_v, for the first c_v of a decreasing list (from c_max, all the domain by default) with a solution.
    Linear in W because xi+ does not depend on W. Returns (W, t, level of V covered) or (None, -1, 0).
    """
    cfg, D, T = law["cfg"], law["cfg"].D, law["cfg"].T
    X = samples(law, n, np.random.default_rng(3), 0.3)
    V0, u = V_law(X, law), law_of(R, law)(X)
    ok = np.isfinite(V0) & np.isfinite(u)
    X, V0, u = X[ok], V0[ok], u[ok]
    if Fv is not None:
        ys = [np.empty(len(X)), np.empty(len(X))]
        for i in range(0, len(X), 5000):
            q = X[i:i + 5000] @ Fv.T
            ys[0][i:i + 5000], ys[1][i:i + 5000] = q.min(1), q.max(1)
    else:
        s = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", X, P, X), 0))
        ys = [X @ f - s, X @ f + s]
    G, dV, n2, lv, iu = [], [], [], [], np.triu_indices(D)
    q = (lambda Z: Z[:, iu[0]] * Z[:, iu[1]] * np.where(iu[0] == iu[1], 1.0, 2.0)) if full else np.square
    for y in ys:
        Xs = np.column_stack([X[:, 1:T], u, X[:, T + 1:], y])
        Vs = V_law(Xs, law)
        g = np.isfinite(Vs)
        G.append(q(Xs[g]) - q(X[g]))
        dV.append(Vs[g] - V0[g])
        n2.append(np.sum(X[g] ** 2, 1))
        lv.append(V0[g])
    G, dV, n2, lv = np.vstack(G), np.concatenate(dV), np.concatenate(n2), np.concatenate(lv)
    g0 = origin_region(law)
    A0 = cfg.SH + np.outer(np.eye(D)[cfg.IU], g0["Ku"] if R is None else origin_gain(R))
    ey = np.eye(D)[cfg.IY]
    if Fv is not None:
        As = A0[None] + ey[None, :, None] * Fv[:, None, :]
    else:
        wb = float(np.sqrt(np.linalg.eigvalsh(P).max()))
        Z = np.hstack([A0 + np.outer(ey, f), (ey * wb)[:, None]])
        Qe, Ie = np.zeros((D + 1, D + 1)), np.zeros((D + 1, D + 1))
        Qe[:D, :D], Qe[D, D], Ie[:D, :D] = P / wb ** 2, -1.0, np.eye(D)
    rng = np.random.default_rng(0)
    for c_v in (np.inf, 60, 40, 25, 15, 10, 6, 3):
        if c_v > c_max:
            continue
        if c_v < c_min:
            break
        idx = np.where(lv <= c_v)[0]
        act, w, tv = rng.choice(idx, min(3000, len(idx)), replace=False), None, -1.0
        av = [int(np.argmax(np.abs(Fv - f).max(1)))] if Fv is not None else []
        W, t, lam = (cp.Variable((D, D), symmetric=True) if full else cp.Variable(D, nonneg=True)), cp.Variable(), cp.Variable(nonneg=True)
        for _ in range(40):
            HW = g0["H"] + (W if full else cp.diag(W))
            wv = cp.hstack([W[i, j] for i, j in zip(*iu)]) if full else W
            rs = [W >> floor * np.eye(D), cp.trace(W) <= trace_max] if full else [W >= floor, cp.sum(W) <= trace_max]
            rs += [t <= 1, dV[act] + G[act] @ wv <= -t * n2[act]]
            if Fv is not None:
                rs += [HW - As[v].T @ HW @ As[v] - t * np.eye(D) >> 0 for v in av]
            else:
                M = Z.T @ HW @ Z - cp.bmat([[HW, np.zeros((D, 1))], [np.zeros((1, D)), np.zeros((1, 1))]]) + lam * Qe + t * Ie
                rs += [-(M + M.T) / 2 >> 0]
            pr = cp.Problem(cp.Maximize(t), rs)
            try:
                pr.solve(solver=cp.CLARABEL)
            except cp.error.SolverError:
                break
            if W.value is None:
                w = None
                break
            w, tv = np.asarray(W.value), float(t.value)
            if full:
                w = 0.5 * (w + w.T)
            if tv < 1e-5:
                break
            viol = dV[idx] + G[idx] @ (w[iu] if full else w) + tv * n2[idx]
            new = []
            if Fv is not None:
                H = g0["H"] + (w if full else np.diag(w))
                ev = np.linalg.eigvalsh(np.einsum("vji,jk,vkl->vil", As, H, As) - H)[:, -1] + tv
                new = [int(x) for x in np.argsort(-ev)[:8] if ev[x] > 1e-6 and int(x) not in av]
            if viol.max() <= 1e-6 and not new:
                break
            act = np.unique(np.r_[act, idx[np.argsort(-viol)[:400]]])
            av += new
        if w is not None and tv > 1e-4:
            return w, tv, c_v
    return None, -1.0, 0.0


def _kappa_set(g, F, b, U, D, floor):
    """Lower bound of U / |xi|^2 on {F xi <= b} by the S-procedure (at least floor)."""
    I0 = np.zeros((D + 1, D + 1))
    I0[:D, :D] = np.eye(D)
    Tm = cell_scale(F, b)
    if Tm is None:
        return floor
    M0 = -Tm.T @ U @ Tm
    s = max(np.abs(M0).max(), 1e-300)
    Ms = [normalize(Tm.T @ M @ Tm) for M in [lin(f, x, D + 1) for f, x in zip(F, b)] + [prod(F[i], b[i], F[j], b[j]) for i in range(len(F)) for j in range(i, len(F))]]
    Id = Tm.T @ I0 @ Tm / s
    r = sdp(M0 / s, Ms, Id, 1e3)
    if r is None:
        return floor
    L = M0 / s + sum(x * M for x, M in zip(r[1], Ms))
    t = r[0]
    for _ in range(40):
        if t <= floor:
            return floor
        if max_eigval(L + t * Id) <= 0:
            return float(t)
        t = t - max(1e-9, 1e-3 * abs(t))
    return floor


def _kappa_region(a):
    """Lower bound of U / |xi|^2 on one region of V; thin regions are widened, which keeps the bound valid."""
    g, cfg, DW, floor = a
    D = cfg.D
    F, b = row_norm(np.vstack([g["F"], cfg.F_box]), np.r_[g["b"], cfg.b_box])
    rad = cheb(F, b)[1]
    U = form(g, np.hstack([np.eye(D), np.zeros((D, 1))]), D + 1)
    U[:D, :D] += DW
    if np.all(b >= -1e-10) and np.abs(U[-1]).max() < 1e-9:
        return float(np.linalg.eigvalsh(U[:D, :D]).min())
    return max(_kappa_set(g, F, b + q, U, D, floor) for q in ((0.0,) if rad > 1e-5 else (1e-6, 1e-5, 1e-4, 1e-3)))


def kappa_prime(law, w, pool=None):
    """{smallest eigenvalue of W, certified kappa' = min U / |xi|^2 over the regions (>= smallest eigenvalue, since V >= 0)}."""
    DW = weight(law["cfg"], w)
    lm = float(np.linalg.eigvalsh(DW).min())
    tasks = [(g, law["cfg"], DW, lm) for g in law["regions"]]
    k = list((pool.map if pool is not None else map)(_kappa_region, tasks))
    return {"eigval_min_W": lm, "eigval_max_W": float(np.linalg.eigvalsh(DW).max()), "kappa_prime": float(max(lm, min(k))), "eigval_min_U_origin": float(np.linalg.eigvalsh(origin_region(law)["H"] + DW).min())}
