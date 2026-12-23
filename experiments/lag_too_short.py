"""Lemma 1 with a window shorter than the lag (Assumption 1 violated): LPs of eq. (4) with T = 1 (order 2) and T = 2 (order 3), next to the lag given by the rank test.
S empty: the data contradict the model order. S nonempty: the wrong order goes undetected by the LPs.
Usage: python lag_too_short.py                orders 2 and 3
       python lag_too_short.py two_outputs    two outputs (m = 1, 2), lag 2, with T = 1 and T = 2; S is empty if one of the S_i is empty
"""
import multiprocessing as mp
import os
import sys
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from common import C, ORDER2, ORDER3, experiments, noise, np, save
from certdeepc.data import lag, windows
from certdeepc.optim import LPO
from certdeepc.predictor_set import linprog

PCT = {2: (0.1, 0.5, 1.0, 3.52, 6.0, 9.0, 9.4, 9.8, 11.0, 13.0, 16.0, 20.0), 3: (0.1, 0.5, 1.0, 2.0, 2.6, 2.8, 3.52, 5.0, 7.5, 10.0, 15.0)}


def orthants(X, y, v, T):
    """State of the LP of eq. (4) in every orthant of f_y and the largest ||f_y||_1 found."""
    import itertools
    D, st, L = 2 * T, [], None
    for s in itertools.product((1, -1), repeat=T):
        sv = np.r_[np.zeros(T), s]
        A = np.vstack([-X.T - v * sv, X.T - v * sv, np.diag(np.r_[np.zeros(T), -np.array(s)])[T:]])
        r = linprog(-sv, A_ub=A, b_ub=np.r_[v - y, v + y, np.zeros(T)], bounds=[(None, None)] * D, method="highs", options={**LPO, "time_limit": 600.0})
        st.append({0: "optimal", 2: "empty", 3: "unbounded"}.get(r.status, f"other {r.status}"))
        L = max(L or 0.0, float(-r.fun)) if r.status == 0 else L
    return st, L


def one(a):
    """One order, window length, noise level (percent of y_max) and realization."""
    o, T, pct, s = a
    cfg = ORDER2() if o == 2 else ORDER3()
    v = pct / 100 * cfg.y_max
    U, Y = experiments(cfg)
    Yn = noise(Y, v, s)
    st, L = orthants(*windows(cfg, U, Yn, T), v, T)
    S = "empty" if set(st) == {"empty"} else "unbounded" if "unbounded" in st else "bounded" if set(st) <= {"optimal", "empty"} else "unsolved"
    return {"order": o, "T": T, "v_pct": pct, "seed": s, "S": S, "states": st, "L": L, "lag_by_rank_test": lag(U, Yn, v)}


def one_mimo(a):
    """Two outputs: state of S_i for every output with the window length T."""
    import itertools
    from lag_selection import data, orthant
    from certdeepc.mimo import core
    m, T, pct, s = a
    U, Y, vb, rank = data(f"two outputs, m = {m}", pct, s)
    X, y = core.windows(U, Y, T)
    om, out = np.tile(vb, T), []
    for i in range(len(vb)):
        r = [orthant((X, y[i], vb[i], om, m * T, q)) for q in itertools.product((1, -1), repeat=len(vb) * T)]
        st = [x for x, _ in r]
        S = "empty" if set(st) == {"empty"} else "unbounded" if "unbounded" in st else "bounded" if set(st) <= {"optimal", "empty"} else "unsolved"
        out.append({"S": S, "states": st, "L": max((x for _, x in r if x is not None), default=None)})
    S = [x["S"] for x in out]
    return {"example": f"two outputs, m = {m}", "T": T, "v_pct": pct, "seed": s, "S": "empty" if "empty" in S else S[0] if len(set(S)) == 1 else "unbounded" if "unbounded" in S else "unsolved", "outputs": out, "lag_by_rank_test": rank}


def two_outputs():
    """T = 1 (below the lag) and T = 2 with two outputs."""
    pct = {1: (0.1, 0.5, 0.9, 2.2, 3.52, 5.0, 10.0), 2: (0.1, 0.5, 1.1, 2.2, 3.52, 5.0, 10.0)}
    J = [(m, T, q, s) for m in (1, 2) for T in (1, 2) for q in pct[m] for s in C.REALIZATIONS[:3]]
    with mp.Pool(6) as p:
        R = p.map(one_mimo, J, chunksize=1)
    for m in (1, 2):
        for T in (1, 2):
            for q in pct[m]:
                r = [x for x in R if (x["example"][-1], x["T"], x["v_pct"]) == (str(m), T, q)]
                print(f"m {m} T {T} noise {q:5.2f} %", "S:", *(x["S"] for x in r), "| by output", *("/".join(y["S"] for y in x["outputs"]) for x in r), "| lag by rank test", *(x["lag_by_rank_test"] for x in r), flush=True)
    save("lag_too_short_two_outputs", R)


if __name__ == "__main__":
    if sys.argv[1:] == ["two_outputs"]:
        two_outputs()
        sys.exit()
    cases = [(o, T) for o in (2, 3) for T in (o - 1, o)]
    J = [(o, T, q, s) for o, T in cases for q in PCT[o] for s in (C.REALIZATIONS if o == 2 else C.REALIZATIONS[:3])]
    with mp.Pool(6) as p:
        R = p.map(one, J, chunksize=1)
    for o, T in cases:
        for q in PCT[o]:
            r = [x for x in R if (x["order"], x["T"], x["v_pct"]) == (o, T, q)]
            print(f"order {o} T {T} noise {q:5.2f} %", "S:", *(x["S"] for x in r), "| lag by rank test", *(x["lag_by_rank_test"] for x in r), "| L*", *(None if x["L"] is None else round(x["L"], 3) for x in r), flush=True)
    save("lag_too_short", R)
