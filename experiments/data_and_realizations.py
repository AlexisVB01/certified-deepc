"""Full W with the vertices: amount of data (order 2), five more realizations of the main row of Table I and certified fraction against the noise level.
The realizations 401-405 at 0.1 % with all the data are certificates of Table I: they keep its W (rule of certdeepc.storage.proposals).
Usage: python data_and_realizations.py amount | realizations | curve2 | curve3
"""
import sys
import time

from common import C, ORDER2, ORDER3, case, short, save, np, pool, prepare_all, net, predictor_set_of
from certdeepc.deepc import area_X0, explicit_law, mesh, prepare, window_fraction
from memory_matrix import measure
from vertex_checks import ceiling2, vertices_cert

Q_E = (96, 192, 384, 768)
LEVELS = (0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0, 3.52)          # % of the output bound
MORE = (406, 407, 408, 409, 410)
KEYS = ("c", "limited_by", "area", "over_X0", "window_fraction", "kappa_prime", "t", "time_s")


def certificate(p, cfg, pct, s, R, a0=None, n=60000):
    """Certificate of one law of order 2 (R = None: DeePC) with the full W and the vertices of the predictor set; the reason if there is none."""
    v = pct / 100 * cfg.y_max
    cs, tb = prepare(cfg, v, s), predictor_set_of(cfg, v, s)
    e = {"rank": cs.rank, "L_over_v": tb["L"], "norm1_fy": tb["norm1_fy"], "halfwidth": tb.get("halfwidth"), "f0_inside": tb.get("f0_inside")}
    if cs.rank != 2 * cfg.T + cfg.N:
        return {**e, "c": 0.0, "area": 0.0, "limited_by": f"rank {cs.rank}"}
    if not np.isfinite(tb["L"]):
        return {**e, "c": 0.0, "area": 0.0, "limited_by": "predictor set unbounded"}
    law, Fv = explicit_law(cs), vertices_cert(cfg, tb)
    nb = "DeePC" if R is None else "sat"
    key = None if cfg.q_e != ORDER2().q_e else f"table2|{s}|{nb}|full|vertices" if pct == 0.1 else f"ceiling2|{s}|{nb}|{v:.9g}"
    m = measure(p, cfg, cs, law, tb, Fv, R, "full", "vertices", mesh(law), a0, n, key)
    if m["c"] > 0:
        m["window_fraction"] = window_fraction(law, m["c_cert"], m["W"], 30000)
    return {**e, "regions": len(law["regions"]), "vertices": len(Fv), "complete": law["complete"], **m}


def amount():
    """Order 2: L*/v, certified set at 0.1 % and noise ceiling on a coarse grid with q_e = 96 ... 768 experiments."""
    base, result = ORDER2(), {}
    a0 = area_X0(base)[0]
    with pool() as p:
        for q in Q_E:
            cfg = base.updated(q_e=q)
            for s in C.REALIZATIONS:
                for nb in ("DeePC", "sat"):
                    R, t0, hist = None if nb == "DeePC" else net(cfg, cfg.v, s, (), 1), time.time(), {}
                    for pct in LEVELS:
                        hist[f"{pct:g}"] = e = certificate(p, cfg, pct, s, R, a0 if pct == 0.1 else None)
                        if e["area"] < 0.30:
                            break
                    ok = [float(k) for k, e in hist.items() if e["area"] >= 0.30]
                    result[f"{q}|{s}|{nb}"] = {"ceiling_grid_pct": max(ok, default=0.0), "stops": hist[f"{pct:g}"]["limited_by"] if hist[f"{pct:g}"]["area"] < 0.30 else "end of the grid", "levels": hist}
                    print(q, s, nb, "ceiling", max(ok, default=0.0), result[f"{q}|{s}|{nb}"]["stops"], short(hist["0.1"], ("L_over_v", "vertices", *KEYS)), round(time.time() - t0), flush=True)
    for q in Q_E:
        e = [x for k, x in result.items() if k.startswith(f"{q}|")]
        print(q, "L*/v", np.round([min(x["levels"]["0.1"]["L_over_v"] for x in e), max(x["levels"]["0.1"]["L_over_v"] for x in e)], 3), "area", np.round([min(x["levels"]["0.1"].get("over_X0", 0) for x in e), max(x["levels"]["0.1"].get("over_X0", 0) for x in e)], 3), "ceiling worst, median", min(x["ceiling_grid_pct"] for x in e), float(np.median([x["ceiling_grid_pct"] for x in e])))
    save("data_amount", result)


def realizations():
    """Realizations 406-410 of the row 'full W, vertices' of Table I: area at 0.1 % and noise ceiling, DeePC and the saturated linear law."""
    cfg, result = ORDER2(), {}
    a0 = area_X0(cfg)[0]
    prepare_all([], [(cfg, cfg.v, s, (), 1) for s in MORE], 5)
    with pool() as p:
        for s in MORE:
            for nb in ("DeePC", "sat"):
                result[f"{s}|{nb}"] = e = certificate(p, cfg, 0.1, s, None if nb == "DeePC" else net(cfg, cfg.v, s, (), 1), a0, 40000)          # as many windows as in Table I
                print(s, nb, short(e, KEYS), flush=True)
    save("realizations_area", result)
    for s in MORE:
        ceiling2(s, ["DeePC", "sat"], full=True)


def curve2():
    """Certified fraction of the domain (volume of windows) against the noise level, order 2."""
    cfg, result = ORDER2(), {}
    with pool() as p:
        for s in C.REALIZATIONS:
            for nb in ("DeePC", "sat"):
                R = None if nb == "DeePC" else net(cfg, cfg.v, s, (), 1)
                for pct in (0.1, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5231620408712916):           # the last one is the ceiling of Table I
                    result[f"{pct:.4g}|{s}|{nb}"] = e = certificate(p, cfg, pct, s, R)
                    print(pct, s, nb, short(e, KEYS), flush=True)
    save("curve_order2", result)


def curve3():
    """Certified fraction of the domain above the last level of Table I, order 3 (the lower levels are in vertices3_full_* and w1_table3_*)."""
    cfg, sc, result = ORDER3(), {"use_hull": False}, {}
    with pool() as p:
        for v in (0.0025, 0.02):
            for s in (401, 402, 403):
                cs, law = case(cfg, v, s, **sc)
                tb = predictor_set_of(cfg, v, s)
                Fv = vertices_cert(cfg, tb)
                for nb in ("DeePC", "s1"):
                    result[f"{100 * v / cfg.y_max:g}|{s}|{nb}"] = e = measure(p, cfg, cs, law, tb, Fv, None if nb == "DeePC" else net(cfg, v, s, (), 1, **sc), "full", "vertices", n=100000)
                    print(v, s, nb, short(e, KEYS), flush=True)
    save("curve_order3", result)


if __name__ == "__main__":
    {"amount": amount, "realizations": realizations, "curve2": curve2, "curve3": curve3}[sys.argv[1]]()
