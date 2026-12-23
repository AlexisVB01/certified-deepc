"""Independent check of the piecewise-quadratic functions synthesized with two outputs (candidate_costs.py two_outputs_1 | two_outputs_2 pwq, four_tanks.py pwq): for sampled windows with
w <= 1, the exact maximum of w(xi+) over the rectangle of outputs [f_i xi - rho_i, f_i xi + rho_i], i = 1, 2, must be below w(xi). To look between the samples, the windows with the largest
(w(xi+) - w(xi)) / |xi|^2 start a random local search of that maximum. (Y) and (I) are linear in y, so they are checked at the corners of the rectangle.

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
TANKS = "tanks_minus_Ts30_N10_0.1_pwq"
STEPS = 400                                                             # steps of the local search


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
    if ex == "tanks":
        import four_tanks
        cfg, cs, law, R, regs, tb = four_tanks.problem("P-", pct, s, nb)
    else:
        cfg, cs, law, R, regs, tb = problem(ex, pct, s, nb)
    dm, parts = DomainS(cfg, tb, cs), merged(law) if R is None else regs
    q = object.__new__(pwq.Synthesis)
    q.parts = [g for g in parts if cheb(*row_norm(np.vstack([g["F"], law["hk"], cfg.F_box]), np.r_[g["b"], law["dk"], cfg.b_box]))[1] > 0]
    Ps = [np.array(P) for P in Ps]
    assert len(q.parts) == len(Ps)
    X = samples(law, 6 * n, np.random.default_rng(11))
    w0 = q.value(X, Ps)
    X, w0 = X[w0 <= 1][:n], w0[w0 <= 1][:n]
    pi, yb = pi_of(R, law), np.array(cfg.yb)
    F_in, b_in = np.vstack([cfg.F_box, law["hk"]]), np.r_[cfg.b_box, law["dk"]]

    def step(X):
        """(xi+ without outputs, center and radii of the rectangle, exact maximum of w(xi+))."""
        mid, rad, x0 = X @ dm.f.T, dm.radii(X), X @ cfg.SH.T + pi(X) @ cfg.EU.T
        return x0, mid, rad, np.max([polygon_max(P, g["F"], g["b"], x0, cfg.EY, mid - rad, mid + rad) for g, P in zip(q.parts, Ps)], axis=0)
    x0, mid, rad, best = step(X)
    Z = [x0 + (mid + np.array(g) * rad) @ cfg.EY.T for g in itertools.product((-1.0, 1.0), repeat=2)]
    corners = np.max([q.value(z, Ps) for z in Z], axis=0)
    inner, rate = best > corners + 1e-6 * np.maximum(corners, 1e-6), (best - w0) / np.sum(X ** 2, axis=1)
    rng, Xs, rs, sd = np.random.default_rng(12), *(lambda i: (X[i], rate[i]))(np.argsort(-rate)[:200]), X.std(axis=0)
    tried = 0
    for k in range(STEPS):                                              # accepted if the rate grows and the window stays in the domain with w <= 1
        Xn = Xs + 0.3 * 10 ** (-3 * k / STEPS) * sd * rng.standard_normal(Xs.shape)
        ok = np.all(Xn @ F_in.T <= b_in, axis=1)
        wn = np.full(len(Xn), np.inf)
        wn[ok] = q.value(Xn[ok], Ps)
        ok = wn <= 1
        rn = np.full(len(Xn), -np.inf)
        if ok.any():
            rn[ok] = (step(Xn[ok])[3] - wn[ok]) / np.sum(Xn[ok] ** 2, axis=1)
        tried += int(ok.sum())
        up = rn > rs
        Xs[up], rs[up] = Xn[up], rn[up]
    return a[:4], {"windows": len(X), "parts": len(Ps), "increases": int(np.sum(best > w0)), "max_dw_over_xi2": float(np.max(rate)), "search_windows": tried, "search_max_dw_over_xi2": float(np.max(rs)),
                   "y_outside": int(np.sum(np.any(np.abs(mid) + rad > yb + TOL, axis=1))), "outside_X": int(np.sum(np.any([np.any(z @ law["hk"].T > law["dk"] + 1e-7, axis=1) for z in Z], axis=0))),
                   "below_corners": int(np.sum(best < corners - 1e-7 * np.maximum(1, np.abs(corners)))), "maximum_not_at_a_corner": int(inner.sum()), "excess_over_corners": float(np.max(best - corners))}


if __name__ == "__main__":
    n, tasks = int(sys.argv[1]) if len(sys.argv) > 1 else 5000, []
    for ex in ("two_outputs_1", "two_outputs_2"):
        d = read(f"candidate_costs_{ex}_pwq")
        tasks += [(ex, pct, s, nb, d[f"{pct:.2f}|{s}|{nb}"]["P"], n) for pct in LEVELS[ex] for s in SEEDS[ex] for nb in ("sat", "DeePC") if d.get(f"{pct:.2f}|{s}|{nb}", {}).get("certified")]
    try:
        import four_tanks
        d = four_tanks.m3_read(TANKS)
        tasks += [("tanks", 0.1, int(k.split("|")[0]), k.split("|")[1], e["P"], n) for k, e in d.items() if e["certified"]]
    except FileNotFoundError:
        print("no results of the quadruple tank")
    result = {}
    with pool() as p:
        for (ex, pct, s, nb), e in p.imap_unordered(maximum, tasks, chunksize=1):
            result[f"{ex}|{pct:g}|{s}|{nb}"] = e
            print(ex, pct, s, nb, e, flush=True)
    print("certificates", len(result), "windows", sum(e["windows"] for e in result.values()), "increases", sum(e["increases"] for e in result.values()))
    save("pwq_exact_maximum_two_outputs", result)
