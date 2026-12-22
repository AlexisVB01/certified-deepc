"""Process disturbance y_k = F_0 xi_k + e_k, |e_k| <= ebar, order 2: predictor set with vbar + ebar, practical stability with the vertices and the corners of the disturbance, and true plant.
Usage: python process_disturbance.py [seeds]
"""
import sys
import time

from common import C, ORDER2, short, save, np, pool, net, predictor_set
from certdeepc import disturbance as ds
from certdeepc import vertices as ve
from certdeepc.deepc import Case, area_X0, explicit_law, state_area, window_fraction
from certdeepc.laws import regions_of
from certdeepc.memory_design import design_W
from vertex_checks import vertices_cert

LEVELS = (0.01, 0.05, 0.1)                                         # ebar in % of the output bound; vbar = 0.1 %
V_ON = 0.004


def certificate(p, cfg, pct, s, nb, v_on=0.0, a0=None, n=10000):
    """Certificate and simulations of one law; v_on > 0 adds the measurement noise of the loop."""
    v, e = cfg.v, pct / 100 * cfg.y_max
    U, Yn = ds.data(cfg, v, e, s)
    cs = Case(cfg, U, Yn, v + e, None, cfg.lambda_rel)              # the noise floor of the Hankel matrix includes the disturbance
    tb = predictor_set(cfg, U, Yn, v, cfg.f_true, e)
    r = {"rank": cs.rank, "L": tb["L"], "bound_over_v": tb["wb"] / v, "halfwidth": tb["halfwidth"], "f0_inside": tb["f0_inside"]}
    law, Fv = explicit_law(cs), vertices_cert(cfg, tb)
    r.update({"regions": len(law["regions"]), "complete": law["complete"], "f0_in_S": bool(min(np.max(A @ cfg.f_true - b) for A, b in ve.inequalities_S(cfg, tb)) <= 0)})
    R = None if nb == "DeePC" else net(cfg, v, s, () if nb == "sat" else (4, 4), 1)
    w, t, _ = design_W(law, tb["f"], R, Fv=Fv, full=True, n=60000)
    if w is None:
        return {**r, "certified": False, "reason": "without W"}
    regs = regions_of(R, law)
    dbar = v_on * max(float(np.abs(g["k"][cfg.T:]).sum()) for g in regs)
    q = {**r, "W": w, "t": t, **ds.certify(p, law, regs, ve.domain(cfg, tb["f"], cs, w), Fv, e, dbar)}
    if q["certified"]:
        q["window_fraction"] = window_fraction(law, q["c"], w, 30000)
        if a0 is not None:
            q["over_X0"] = state_area(cs, q["c"], w)[0] / a0
        q["control"] = ds.control(law, R, Fv, q, w)
        for m in ("uniform", "adverse"):
            q["simulation_" + m] = ds.simulate(law, R, q["c"], q["c_min"], e, v_on, m, n, w=w)
    return q


if __name__ == "__main__":
    cfg, result, t0 = ORDER2(), {}, time.time()
    a0 = area_X0(cfg)[0]
    with pool() as p:
        for s in [int(x) for x in sys.argv[1:]] or C.REALIZATIONS:
            for pct in LEVELS:
                for nb, von in (("DeePC", 0.0), ("sat", 0.0), ("4x4", 0.0), ("sat", V_ON), ("4x4", V_ON)):
                    k = f"{pct:g}|{s}|{nb}" + ("|online" if von else "")
                    result[k] = q = certificate(p, cfg, pct, s, nb, von, a0)
                    print(k, short(q, ("rank", "f0_inside", "f0_in_S", "bound_over_v", "vertices", "certified", "reason", "limited_by", "c", "c_min_over_c", "mu", "alpha", "window_fraction", "over_X0", "cells", "margin_LMI_min", "discarded_radius_sum", "time_s")),
                          [q[x] for x in ("control", "simulation_uniform", "simulation_adverse") if x in q], round(time.time() - t0), flush=True)
    save("process_disturbance", result)
