"""Choice of the window length T from an upper bound of the lag (Assumption 1): the LPs of eq. (4) are solved for T = ell_bar, ell_bar - 1, ... and the first T is returned
for which all of them are bounded and every S_i is nonempty. For T > ell the noise-free windows span a proper subspace, so S is unbounded (Lemma 2) and T is never returned;
at T = ell the LPs are bounded if the data are informative enough for the noise level. The rank test is printed next to it as an additional check.
Usage: python lag_selection.py            (0.1 %, the noise ceiling of the three examples with a ceiling, and larger levels)
       python lag_selection.py <example>  (only that example, printed)
"""
import itertools
import os
import sys
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from common import C, ORDER2, ORDER3, np, pool, save
from certdeepc import data as siso
from certdeepc.mimo import core
from certdeepc.mimo.two_inputs import config2
from certdeepc.optim import LPO, linprog

# name: (upper bound of the lag, true lag, noise levels in % of each output bound (the second one is the ceiling of the certificate), realizations)
CASES = {"order 2": (4, 2, (0.1, 3.52, 9.0, 12.0, 20.0), C.REALIZATIONS), "order 3": (5, 3, (0.1, 0.30, 2.6, 5.0, 10.0), C.REALIZATIONS[:3]),
         "two outputs, m = 1": (4, 2, (0.1, 0.9, 2.2, 5.0, 10.0), C.REALIZATIONS[:3]), "two outputs, m = 2": (4, 2, (0.1, 1.1, 5.0, 10.0), C.REALIZATIONS[:3]),
         "quadruple tank": (4, 2, (0.1, 1.0, 5.0, 10.0), C.REALIZATIONS[:3])}


def orthant(a):
    """State of the LP on one orthant: empty, optimal or unbounded. If the solver does not decide, by feasibility and by a ray d with |d X| <= ||d_y||_omega in the orthant."""
    st, L, _ = core.t_lp(a)
    if not st.startswith("other"):
        return st, L
    X, y, vi, om, nu, s = a
    sv, bd = np.r_[np.zeros(nu), om * np.array(s)], [(None, None)] * nu + [(0, None) if q > 0 else (None, 0) for q in s]
    A, o = np.vstack([-X.T - sv, X.T - sv]), {**LPO, "time_limit": 600.0}
    if linprog(np.zeros(len(X)), A_ub=A, b_ub=np.r_[vi - y, vi + y], bounds=bd, method="highs", options=o).status == 2:
        return "empty", None
    r = linprog(-sv, A_ub=np.vstack([A, sv]), b_ub=np.r_[np.zeros(len(A)), 1.0], bounds=bd, method="highs", options=o)
    return ("unbounded", None) if r.status == 0 and -r.fun > 0.5 else (st, None)


def data(name, pct, s):
    """(U (q_e, samples, m), noisy Y (q_e, samples, p), noise bounds, rank test) of one example."""
    if name.startswith("order"):
        cfg = ORDER2() if name == "order 2" else ORDER3()
        v = pct / 100 * cfg.y_max
        U, Y = siso.experiments(cfg)
        Yn = siso.noise(Y, v, s)
        return U[..., None], Yn[..., None], np.array([v]), siso.lag(U, Yn, v)
    if name == "quadruple tank":
        import four_tanks
        cfg = four_tanks.config("P-", pct)
    else:
        b = core.ConfigM() if name.endswith("1") else config2()
        cfg = b.updated(vb=tuple(pct / 100 * y for y in b.yb))
    U, Y = core.experiments(cfg)
    Yn = core.noise(cfg, Y, s)
    return U, Yn, np.array(cfg.vb), core.rank_test(cfg, U, Yn)[0]


def select(U, Y, vb, ell_bar, p, first=20):
    """(T, states per T): T = 0 if no window length passes. The orthants are solved in blocks and a T is rejected at the first unbounded LP."""
    trace, m, q = {}, U.shape[2], Y.shape[2]
    for T in range(ell_bar, 0, -1):
        X, y = core.windows(U, Y, T)
        assert np.linalg.matrix_rank(X[:m * T]) == m * T             # exact inputs of full rank: an unbounded direction of S has f_y != 0, so an LP detects it
        orth, om = list(itertools.product((1, -1), repeat=q * T)), np.tile(vb, T)
        states, L = [[] for _ in range(q)], [None] * q
        for i in range(q):
            for k in range(0, len(orth), first):
                r = p.map(orthant, [(X, y[i], vb[i], om, m * T, s) for s in orth[k:k + first]], chunksize=1)
                states[i] += [e for e, _ in r]
                L[i] = max([x for _, x in r if x is not None] + ([L[i]] if L[i] is not None else []), default=None)
                if "unbounded" in states[i]:
                    break
            if "unbounded" in states[i] or set(states[i]) == {"empty"}:
                break
        S = ["not solved" if not x else "unbounded" if "unbounded" in x else "empty" if set(x) == {"empty"} else "bounded" if set(x) <= {"optimal", "empty"} else "undecided" for x in states]
        trace[T] = {"S": S, "orthants": 2 ** (q * T), "solved": [len(x) for x in states], "nonempty": [x.count("optimal") for x in states], "L": L}
        if all(x == "bounded" for x in S):
            return T, trace
    return 0, trace


if __name__ == "__main__":
    R = {}
    if len(sys.argv) > 1:
        CASES = {sys.argv[1]: CASES[sys.argv[1]]}
    with pool() as p:
        for name, (ell_bar, ell, levels, seeds) in CASES.items():
            for pct in levels:
                for s in seeds:
                    t0 = time.time()
                    U, Y, vb, rank = data(name, pct, s)
                    T, trace = select(U, Y, vb, ell_bar, p)
                    R[f"{name}|{pct:g}|{s}"] = {"ell_bar": ell_bar, "ell": ell, "T": T, "rank_test": rank, "trace": trace, "time_s": round(time.time() - t0, 1)}
                    print(name, f"{pct:g} %", s, "T =", T, "| lag", ell, "| rank test", rank, "|", {t: x["S"] for t, x in trace.items()}, round(time.time() - t0, 1), "s", flush=True)
    for name, (_, ell, levels, _) in CASES.items():
        for pct in levels:
            q = [x for k, x in R.items() if k.startswith(f"{name}|{pct:g}|")]
            print(f"{name:20s} {pct:5.2f} %  correct T: {sum(x['T'] == ell for x in q)}/{len(q)}   rank test correct: {sum(x['rank_test'] == ell for x in q)}/{len(q)}")
    if len(sys.argv) == 1:
        save("lag_selection", R)
