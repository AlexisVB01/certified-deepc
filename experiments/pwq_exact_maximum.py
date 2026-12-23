"""Independent check of the piecewise-quadratic functions synthesized with two outputs (candidate_costs.py two_outputs_1 | two_outputs_2 pwq): for sampled windows with w <= 1,
the exact maximum of w(xi+) over the rectangle of outputs [f_i xi - rho_i, f_i xi + rho_i], i = 1, 2, must be below w(xi).

For a fixed window, xi+ is affine in y and, on the outputs for which xi+ lies in part j, w(xi+) is a quadratic function of y on a polygon; its maximum is a corner of the polygon, a stationary point
of an edge or a stationary point of the interior. All of them are enumerated. Usage: python pwq_exact_maximum.py [windows per certificate]
"""
import itertools
import sys

from candidate_costs import SEEDS, LEVELS, merged, problem
from common import np, pool, read, save
from certdeepc import pwq
from certdeepc.deepc import samples
from certdeepc.mimo.pwq_domain import DomainS
from certdeepc.mimo.two_inputs import pi_of
from certdeepc.optim import cheb, row_norm

TOL = 1e-9


def polygon_max(P, F, b, x0, EY, lo, hi):
    """Largest w = [x; 1]'P[x; 1] at x = x0 + EY y over {lo <= y <= hi, F x <= b} for every row of x0; -inf if the set is empty."""
    G = np.vstack([F @ EY, np.eye(2), -np.eye(2)])                      # G y <= h
    h = np.hstack([b - x0 @ F.T, hi, -lo])
    A = EY.T @ P[:-1, :-1] @ EY
    Z = np.column_stack([x0, np.ones(len(x0))])
    q, c = Z @ P[:, :-1] @ EY, np.einsum("ij,jk,ik->i", Z, P, Z)
    best = np.full(len(x0), -np.inf)

    def test(y):
        ok = np.all(y @ G.T <= h + TOL, axis=1)
        w = np.einsum("ij,jk,ik->i", y, A, y) + 2 * np.sum(q * y, axis=1) + c
        best[ok] = np.maximum(best[ok], w[ok])

    n = np.linalg.norm(G, axis=1)
    edges = np.flatnonzero(n > 1e-10)
    for k, l in itertools.combinations(edges, 2):
        M = G[[k, l]]
        if abs(np.linalg.det(M)) > 1e-9 * n[k] * n[l]:
            test(np.linalg.solve(M, h[:, [k, l]].T).T)
    for k in edges:
        d, y0 = np.array([-G[k, 1], G[k, 0]]) / n[k], h[:, [k]] * G[k] / n[k] ** 2
        a = d @ A @ d
        if a < 0:
            test(y0 - ((y0 @ A + q) @ d / a)[:, None] * d)
    if np.linalg.eigvalsh(A).max() < 0:
        test(-np.linalg.solve(A, q.T).T)
    return best


def maximum(a):
    """Worker: check of one certificate."""
    ex, pct, s, nb, Ps, n = a
    cfg, cs, law, R, regs, tb = problem(ex, pct, s, nb)
    dm, parts = DomainS(cfg, tb, cs), merged(law) if R is None else regs
    q = object.__new__(pwq.Synthesis)
    q.parts = [g for g in parts if cheb(*row_norm(np.vstack([g["F"], law["hk"], cfg.F_box]), np.r_[g["b"], law["dk"], cfg.b_box]))[1] > 0]
    Ps = [np.array(P) for P in Ps]
    assert len(q.parts) == len(Ps)
    X = samples(law, 6 * n, np.random.default_rng(11))
    w0 = q.value(X, Ps)
    X, w0 = X[w0 <= 1][:n], w0[w0 <= 1][:n]
    mid, rad = X @ dm.f.T, dm.radii(X)
    x0 = X @ cfg.SH.T + pi_of(R, law)(X) @ cfg.EU.T
    best = np.max([polygon_max(P, g["F"], g["b"], x0, cfg.EY, mid - rad, mid + rad) for g, P in zip(q.parts, Ps)], axis=0)
    corners = np.max([q.value(x0 + (mid + np.array(g) * rad) @ cfg.EY.T, Ps) for g in itertools.product((-1.0, 1.0), repeat=2)], axis=0)
    inner = best > corners + 1e-6 * np.maximum(corners, 1e-6)
    return a[:4], {"windows": len(X), "parts": len(Ps), "increases": int(np.sum(best > w0)), "max_dw_over_xi2": float(np.max((best - w0) / np.sum(X ** 2, axis=1))),
                   "below_corners": int(np.sum(best < corners - 1e-7 * np.maximum(1, np.abs(corners)))), "maximum_not_at_a_corner": int(inner.sum()), "excess_over_corners": float(np.max(best - corners))}


if __name__ == "__main__":
    n, tasks = int(sys.argv[1]) if len(sys.argv) > 1 else 5000, []
    for ex in ("two_outputs_1", "two_outputs_2"):
        d = read(f"candidate_costs_{ex}_pwq")
        tasks += [(ex, pct, s, nb, d[f"{pct:.2f}|{s}|{nb}"]["P"], n) for pct in LEVELS[ex] for s in SEEDS[ex] for nb in ("sat", "DeePC") if d.get(f"{pct:.2f}|{s}|{nb}", {}).get("certified")]
    result = {}
    with pool() as p:
        for (ex, pct, s, nb), e in p.imap_unordered(maximum, tasks, chunksize=1):
            result[f"{ex}|{pct:g}|{s}|{nb}"] = e
            print(ex, pct, s, nb, e, flush=True)
    print("certificates", len(result), "windows", sum(e["windows"] for e in result.values()), "increases", sum(e["increases"] for e in result.values()))
    save("pwq_exact_maximum_two_outputs", result)
