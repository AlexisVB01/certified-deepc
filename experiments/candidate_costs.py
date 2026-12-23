"""Cost of the two Lyapunov candidates of the certificate: U = V + xi'W xi (only W is designed; cells of the regions of V) and the piecewise-quadratic function synthesized over the parts
of the law (certdeepc.pwq; one coupled SDP). Same laws, predictor sets and tests (Y), (I); order 2, order 3 and two outputs (m = 1, 2), at 0.1 % and at the noise ceiling of U.
Every case runs in one process with one BLAS thread, and the times are CPU seconds of that process. A synthesis that exceeds the time limit, or whose SDP has more than MAX_NONZEROS nonzeros, counts as not finished.
Usage: python candidate_costs.py order2 | order3 | two_outputs_1 | two_outputs_2  <U | pwq> [time limit in s, default 3600]
       python candidate_costs.py large      (order 3 at 1.5 % noise, pwq only)
"""
import os
import sys
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import itertools
import time

from common import C, ORDER2, ORDER3, np, pool, read, save
from certdeepc import pwq, vertices as ve
from certdeepc.deepc import U_fun, area_X0, samples, state_area
from certdeepc.laws import law_of, regions_of
from certdeepc.memory_design import design_W
from certdeepc.storage import published_W
from certdeepc.verification import Domain, evaluate

LEVELS = {"order2": (0.1, 3.5231620408712916), "order3": (0.1, 0.30), "two_outputs_1": (0.1, 0.9), "two_outputs_2": (0.1, 1.1)}
SEEDS = {"order2": C.REALIZATIONS, "order3": (401, 402, 403), "two_outputs_1": (401, 402, 403), "two_outputs_2": (401, 402, 403)}
PROCESSES = {"order2": 10, "order3": 10, "two_outputs_1": 8, "two_outputs_2": 6}
MAX_NONZEROS = 6e7                                                # larger SDPs do not fit in the memory of a 16 GB computer


class Serial:
    """Pool interface in the same process."""

    def map(self, f, x, chunksize=1):
        """[f(a) for a in x]."""
        return [f(a) for a in x]


def problem(ex, pct, s, nb):
    """(cfg, case, law, network or None, regions of the law, merged parts of the law, predictor set)."""
    from pwq_baseline import data
    from common import net
    if ex in ("order2", "order3"):
        o = 2 if ex == "order2" else 3
        v = 0.004 if pct == 0.1 and o == 2 else pct / 100 * (4 if o == 2 else 5)
        cfg, cs, law, dm = data(o, v, s)
        R = None if nb == "DeePC" else net(cfg, cfg.v if o == 2 else v, s, (), 1, **({} if o == 2 else {"use_hull": False}))
        return cfg, cs, law, R, regions_of(R, law), dm
    from certdeepc.mimo import two_inputs as t2
    if ex == "two_outputs_2":
        cs, law, tb = t2.case2(pct, s)
        R = None if nb == "DeePC" else t2.net2((s, "linear", (), 1))
    else:
        import mimo_laws as m3
        b = m3.ConfigM()
        cs, law, tb = m3.case(b if pct == 0.1 else b.updated(vb=tuple(pct / 100 * y for y in b.yb)), s, None)
        R = None if nb == "DeePC" else m3.net((s, "linear", (), 1))
    return cs.cfg, cs, law, R, t2.regs_of(R, law), tb


def merged(law):
    """Parts of the DeePC law: leaves of the search tree, with one affine law each (any number of inputs)."""
    from certdeepc import search_tree
    from certdeepc.optim import cheb
    T, cfg, out = search_tree.build(law), law["cfg"], []

    def leaf(i, F, b):
        if i < 0:
            F, b = np.array(F).reshape(-1, cfg.D), np.array(b)
            if cheb(np.vstack([F, cfg.F_box, law["hk"]]), np.r_[b, cfg.b_box, law["dk"]])[1] > 0:
                out.append({"F": F, "b": b, "k": T["K"][-1 - i], "c": T["k"][-1 - i]})
            return
        h, d = T["h"][i], T["d"][i]
        leaf(T["child"][i][0], F + [h], b + [d])
        leaf(T["child"][i][1], F + [-h], b + [-d])
    leaf(T["root"], [], [])
    return out


def size(ex, cs, law, inside, w=None, c=None):
    """Fraction of the windows of the domain inside the certified set; in order 2 also its area relative to X_0."""
    Z = samples(law, 60000 if ex.startswith("two") else 200000, np.random.default_rng(7))
    q = inside(Z)
    r = {"window_fraction": float(np.mean(q))}
    if ex == "order2":
        b = np.floor(Z @ cs.cfg.S_x.T / 0.1).astype(int)
        r["over_X0"] = len(np.unique(b[q], axis=0)) / len(np.unique(b, axis=0)) * state_area(cs, 1e9)[0] / area_X0(cs.cfg)[0]
    return r


def cost_U(ex, pct, s, nb):
    """Times of the design of W and of the verification of U, with vertices (one output) and with ellipsoids. The W verified is the published one, if there is one for the case
    (rule of certdeepc.storage.proposals); the design is timed in any case."""
    from memory_matrix import vertices_cert
    from common import predictor_set_of
    cfg, cs, law, R, regs, dm = problem(ex, pct, s, nb)
    out, clock = {"law_regions": len(regs), "regions_V": len(law["regions"])}, time.process_time
    if ex.startswith("two"):
        from certdeepc.mimo import ellipsoids as E
        t0 = clock()
        W = E.design_W(law, dm, R, n=60000)[0]
        t1 = clock()
        q = published_W(f"{'m6' if ex.endswith('2') else 'm3'}|{pct:g}|{s}|" + ("DeePC|0" if R is None else "linear|1"))
        W = np.array(q["W"]) if q else W
        d = E.DomainE(cfg, dm, W, cs)
        E._init(regs, law_light(law), d)
        J = [(k, k) for k in range(len(regs))] if R is None else [x for k in range(len(regs)) for x in E._touches(k)]
        e = E.evaluate(law, regs, d, Serial(), rs=[E._par(x) for x in J])
        sets = {"ellipsoid": (t1 - t0, clock() - t1, W, e)}
    else:
        v = pct / 100 * cfg.y_max if ex == "order3" or pct != 0.1 else 0.004
        tb, sets = predictor_set_of(cfg, v, s), {}
        for kind in ("vertices", "ellipsoid"):
            t0 = clock()
            Fv = vertices_cert(cfg, tb) if kind == "vertices" else None
            tv = clock()
            W = design_W(law, tb["f"], R, full=True, n=40000 if ex == "order2" else 100000, **({"Fv": Fv} if kind == "vertices" else {"P": tb["P"]}))[0]
            t1, n3 = clock(), nb if R is None else "s1"
            q = published_W({("order2", "vertices"): f"table2|{s}|{nb}|full|vertices" if pct == 0.1 else f"ceiling2|{s}|{nb}|{v:.9g}", ("order2", "ellipsoid"): f"table2|{s}|{nb}|full|ellipsoid" if pct == 0.1 else "",
                             ("order3", "vertices"): f"table3|{v:g}|{s}|{n3}|full|vertices" if pct == 0.1 else f"vertices3|full|{v:g}|{s}|{n3}", ("order3", "ellipsoid"): f"table3|{v:g}|{s}|{n3}|full|ellipsoid"}[ex, kind])
            W = np.array(q["W"]) if q else W
            if W is None:
                sets[kind] = (t1 - tv, 0.0, None, {"c": 0.0})
                continue
            e = ve.evaluate(law, regs, ve.domain(cfg, tb["f"], cs, W), Fv, Serial(), w=W) if kind == "vertices" else evaluate(law, regs, Domain(cfg, tb["f"], tb["P"], W, cs=cs), Serial(), margins=False, w=W)
            sets[kind] = (t1 - tv, clock() - t1, W, e)
            out["time_vertices_s"] = out.get("time_vertices_s", round(tv - t0, 2))
    for kind, (td, tc, W, e) in sets.items():
        ok = e["c"] > 0
        out[kind] = {"certified": bool(ok), "time_design_s": round(td, 2), "time_verification_s": round(tc, 2), "unknowns": cfg.D * (cfg.D + 1) // 2, "c": e["c"], **{k: e.get(k) for k in ("cells", "limited_by", "discarded_radius_max")},
                     **(size(ex, cs, law, lambda Z: U_fun(law, W)(Z) <= 0.995 * e["c"]) if ok else {"window_fraction": 0.0})}
    return out


def law_light(law):
    """Data of the law that the cells need."""
    from certdeepc.verification import light
    return light(law)


def check(cfg, law, R, dm, value, n=100000):
    """Independent check on windows with w <= 1 and outputs at the corners of the predictor set and inside it: increases of w, outputs out of bounds, next windows outside X."""
    from certdeepc.mimo.two_inputs import pi_of
    Z = samples(law, n, np.random.default_rng(17))
    X = Z[value(Z) <= 1]
    w0, two = value(X), hasattr(dm, "radii")
    if two:
        u, mid, rad, SH, EU, EY, yb = pi_of(R, law)(X), X @ dm.f.T, dm.radii(X), cfg.SH, cfg.EU, cfg.EY, np.array(cfg.yb)
    else:
        I = np.eye(cfg.D)
        u, mid, rad, SH, EU, EY, yb = law_of(R, law)(X)[:, None], (X @ dm.f)[:, None], np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", X, dm.P, X), 0))[:, None], cfg.SH, I[:, [cfg.IU]], I[:, [cfg.IY]], cfg.y_max
    rng, r = np.random.default_rng(18), {"pairs": 0, "increases": 0, "y_outside": 0, "outside_X": 0, "max_dw_over_xi2": -np.inf}
    for g in [np.array(c) for c in itertools.product((-1.0, 1.0), repeat=mid.shape[1])] + [rng.uniform(-1, 1, mid.shape) for _ in range(2)]:
        y = mid + g * rad
        X1 = X @ SH.T + u @ EU.T + y @ EY.T
        inX = np.all(X1 @ law["hk"].T <= law["dk"] + 1e-8, axis=1)
        dw = value(X1) - w0
        r["pairs"] += len(X)
        r["increases"] += int(np.sum(dw[inX] > 0))
        r["y_outside"] += int(np.sum(np.any(np.abs(y) > yb + 1e-9, axis=1)))
        r["outside_X"] += int(np.sum(~inX))
        r["max_dw_over_xi2"] = max(r["max_dw_over_xi2"], float(np.max(dw[inX] / np.sum(X[inX] ** 2, 1))))
    return r


def cost_pwq(ex, pct, s, nb, limit):
    """Times of the synthesis (sets and SDPs) and of the verification of the piecewise-quadratic function."""
    cfg, cs, law, R, regs, dm = problem(ex, pct, s, nb)
    if ex.startswith("two"):
        from certdeepc.mimo.pwq_domain import DomainS
        dm = DomainS(cfg, dm, cs)
    clock, t0 = time.process_time, time.process_time()
    parts = merged(law) if R is None else regs
    if not ex.startswith("two"):
        parts = [{**g, "k": np.ravel(g["k"]), "c": float(np.ravel(g["c"])[0])} for g in parts]
    out = {"parts": len(parts), "finished": False, "certified": False, "window_fraction": 0.0}
    q = None
    try:
        q = pwq.Synthesis(parts, dm, law["hk"], law["dk"], limit=limit, max_nonzeros=MAX_NONZEROS)
        out.update({"parts": len(q.parts), "cells": len(q.cells), "sets_Y_I": len(q.fails), "unknowns": q.n_P, "discarded_radius_max": q.dropped})
        r = q.solve(samples(law, 1500, np.random.default_rng(3)))
        out["status"] = r["status"] if r else getattr(q, "status", "")
    except (TimeoutError, MemoryError) as x:
        r, out["status"] = None, f"{type(x).__name__}: {x}"
    out["time_synthesis_s"] = round(clock() - t0, 2)
    out.update(getattr(q, "size", {}))
    out["finished"] = r is not None or not any(x in out["status"] for x in ("Time", "Memory"))
    if r is None:
        return out
    t1 = clock()
    m = [pwq.t_validate(x) for x in q.tasks(r["P"])]
    out.update({"time_verification_s": round(clock() - t1, 2), "certified": pwq.accepted(m), "margin_min": float(min(m)), "P": r["P"]})
    if out["certified"]:
        out.update(size(ex, cs, law, lambda Z: q.value(Z, r["P"]) <= 1))
        out["check"] = check(cfg, law, R, dm, lambda Z: q.value(Z, r["P"]))
    return out


def one(a):
    """Worker."""
    ex, kind, pct, s, nb, limit = a
    return a, (cost_U(ex, pct, s, nb) if kind == "U" else cost_pwq(ex, pct, s, nb, limit))


if __name__ == "__main__":
    ex = sys.argv[1]
    if ex == "large":
        kind, limit, name = "pwq", 3600.0, "candidate_costs_order3_large"
        J = [("order3", kind, 1.5, s, nb, limit) for nb in ("DeePC", "sat") for s in (401, 402, 403)]
    else:
        kind, limit = sys.argv[2], float(sys.argv[3]) if len(sys.argv) > 3 else 3600.0
        name = f"candidate_costs_{ex}_{kind}"
        J = [(ex, kind, pct, s, nb, limit) for pct in LEVELS[ex][::-1] for nb in ("DeePC", "sat") for s in SEEDS[ex]]
    R = {}
    with pool(3 if ex == "large" or (ex, kind) == ("two_outputs_2", "pwq") else min(C.PROCESSES, PROCESSES[ex])) as p:
        for (_, _, pct, s, nb, _), e in p.imap_unordered(one, J, chunksize=1):
            R[f"{pct:.2f}|{s}|{nb}"] = e
            print(ex, kind, f"{pct:.2f}", s, nb, {k: ({a: b for a, b in x.items() if a != "W"} if isinstance(x, dict) else x) for k, x in e.items() if k != "P"}, flush=True)
    save(name, R)
