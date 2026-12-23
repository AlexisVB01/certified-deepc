"""Two outputs, m = 2 (window in R^8) at 0.1 % and noise ceiling.
W is only a proposal, verified afterwards: the one stored in results/two_outputs/m6_W.json is used if there is one for the case; otherwise, or with CERTDEEPC_RECOMPUTE set, it is designed by eq. (8).
Usage: python mimo_two_inputs.py base [seeds] | ceiling <pct ...> | one <pct> <seed> <law> <net_seed> | design <pct[:seed] ...>
"""
import json
import os
import sys
import time

from certdeepc.mimo import two_inputs as mimo2
from certdeepc.mimo.two_inputs import case2, np, pi_of, net2, regs_of
import mimo_laws as m3
from certdeepc.mimo.ellipsoids import DomainE, design_W, evaluate, fraction, pieces
from mimo_laws import control, save, true_plant
import multiprocessing as mp

m3.law_of = pi_of
DESIGN = sys.argv[1:2] == ["design"]                                  # W proposed again instead of the stored one
LAWS = [("DeePC", None, 0), ("linear", (), 1), ("4x4", (4, 4), 1)]
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "two_outputs", "m6_W.json"), encoding="utf-8") as _f:
    STORED = json.load(_f)


def where_idx(Z, law):
    """Index of the region of V that contains each window."""
    q = np.full(len(Z), -1)
    for k, g in enumerate(law["regions"]):
        q[(q < 0) & np.all(Z @ g["Fall"].T <= g["ball"] - 1e-7, axis=1)] = k
    return q


def coverage(law, set_kind, R, rs, n=200000):
    """Sampled transitions (region of V, next region) that are not in the list of cells."""
    cfg, has = law["cfg"], {(c["i"], c["j"]) for r in rs for c in r["cell_list"]}
    X, rng = m3.samples(law, n, np.random.default_rng(21), 0.1), np.random.default_rng(22)
    f, r = np.array([q["f"] for q in set_kind]), np.column_stack([np.sqrt(np.einsum("ij,jk,ik->i", X, q["P"], X)) for q in set_kind])
    Xs = X @ cfg.SH.T + pi_of(R, law)(X) @ cfg.EU.T + (X @ f.T + rng.uniform(-1, 1, (n, cfg.p)) * r) @ cfg.EY.T
    a, b = where_idx(X, law), where_idx(Xs, law)
    ok = (a >= 0) & (b >= 0)
    vis = set(zip(a[ok].tolist(), b[ok].tolist()))
    return {"transitions_seen": len(vis), "pairs_in_cells": len(has), "no_covered": len(vis - has)}


def certified(pct, s, nb, r, pool, check=True):
    """Certificate of one law at noise pct, with optional checks."""
    cs, law, set_kind = case2(pct, s, pool)
    R, t0 = None if r == 0 else net2((s, nb, dict((a, b) for a, b, _ in LAWS)[nb], r)), time.time()
    q = None if mimo2.RECOMPUTE or DESIGN else STORED.get(f"{pct:g}|{s}|{nb}|{r}")
    W, t = (np.array(q["W"]), q["t"]) if q else design_W(law, set_kind, R, n=60000)[:2]
    tw = time.time() - t0
    if W is None:
        return {"c": 0.0, "limited_by": "without W", "fraction": 0.0}
    regs, dm = regs_of(R, law), DomainE(cs.cfg, set_kind, W, cs)
    rs = pieces(law, regs, dm, diagonal=R is None)
    e = evaluate(law, regs, dm, pool, rs=rs)
    e.update({"W": W, "t": t, "time_W_s": round(tw, 1), "time_total_s": round(time.time() - t0, 1), "eigval_min_W": float(np.linalg.eigvalsh(W).min())})
    e["fraction"] = fraction(law, e["c_cert"], W)[0] if e["c"] > 0 else 0.0
    if e["c"] > 0:
        e["true_plant"] = true_plant(cs.cfg, law, R, W, e["c_cert"])
        if check:
            e["coverage"], e["control"] = coverage(law, set_kind, R, rs), control(cs, law, set_kind, R, W, e["c_cert"], n_qp=3000)
    return e


def run(name, cases, check):
    """Certify a list of cases and save the results."""
    result = {}
    with mp.Pool(8) as p:
        for pct, s, nb, r in cases:
            cs, law, set_kind = case2(pct, s, p)
            k = f"data|{pct:g}|{s}"
            if k not in result:
                U, Y = mimo2.experiments(cs.cfg)
                result[k] = {"T_estimated": mimo2.mimo.rank_test(cs.cfg, U, mimo2.noise(cs.cfg, Y, s))[0], "rank": cs.rank, "regions_V": len(law["regions"]), "facets": len(law["hk"]), "time_law_s": law["time_s"], "s_floor": [float(cs.H_.s[cs.rank - 1]), cs.H_.floor],
                          "outputs": [{a: b for a, b in q.items() if a != "V"} for q in set_kind]}
                print(k, {a: result[k][a] for a in ("T_estimated", "rank", "regions_V", "facets", "time_law_s", "s_floor")}, [(q["vertices"], q["L"], q["f0_inside"]) for q in set_kind], flush=True)
            e = mimo2.saved(f"m6_{pct:g}_{s}_{nb}_{r}_{int(check)}" + "_design" * DESIGN, certified, pct, s, nb, r, p, check)
            result[f"{pct:g}|{s}|{nb}|{r}"] = e
            print(pct, s, nb, r, {a: e.get(a) for a in ("law_regions", "pieces", "cells", "cells_with_products", "fail_without_level", "fail_saturated", "c", "c_Y", "c_I", "limited_by", "fraction", "with_level", "margin_min", "eigval_min_W", "time_W_s", "time_total_s", "true_plant", "coverage", "control")}, flush=True)
            if e.get("time_total_s", 0) > 3600:
                print("critical check: a law takes more than 1 h")
                break
    save(name, result)


if __name__ == "__main__":
    if sys.argv[1] == "one":
        run("m6_one", [(float(sys.argv[2]), int(sys.argv[3]), sys.argv[4], int(sys.argv[5]))], False)
    elif DESIGN:
        run("m6_design", [(float(v.split(":")[0]), s, nb, r) for v in sys.argv[2:] for s in ([int(v.split(":")[1])] if ":" in v else [401, 402, 403]) for nb, _, r in LAWS], False)
    elif sys.argv[1] == "base":
        ss = [int(x) for x in sys.argv[2:]] or [401, 402, 403]
        with mp.Pool(8) as p:
            for s in ss:
                case2(0.1, s, p)
        with mp.Pool(6) as p:
            p.map(net2, [(s, nb, a, r) for s in ss for nb, a, r in LAWS[1:]], chunksize=1)
        run("m6_base", [(0.1, s, nb, r) for s in ss for nb, _, r in LAWS], True)
    else:
        run("m6_ceiling_" + "_".join(sys.argv[2:]), [(float(v), s, nb, r) for v in sys.argv[2:] for s in (401, 402, 403) for nb, _, r in LAWS], False)
