"""Comparisons: (a) piecewise-quadratic V with the predictor set, (b) Theorem 1 of Zhang-Coulson-Xu (minimum trace and maximum area) with and without bounds,
(c) our certificate without bounds, violations on the true plant, (d) MPC with the estimated model and (e) quadratic and piecewise-quadratic functions synthesized with our tests on the laws of (b).
Usage: python comparison_zcx_mpc.py [quadratic] [zcx] [nobounds] [mpc] [pwq]   (CERTDEEPC_MARGIN_ZCX sets the margin, default 1e-7)
"""
import os
import sys

from common import ORDER2, C, case, short, save, np, pool, prepare_all, net, predictor_set_of
from certdeepc import comparison as co
from certdeepc.deepc import U_fun, area_X0, explicit_law, mesh, samples, state_area
from certdeepc.optim import cheb, row_norm
from certdeepc.laws import law_of, regions_of
from certdeepc.verification import Domain, bound_QP, evaluate


def quadratic(p, cfg, a0):
    """Common piecewise-quadratic Lyapunov function with the predictor set."""
    result = {}
    for seed in C.REALIZATIONS:
        tb, k = predictor_set_of(cfg, cfg.v, seed), net(cfg, cfg.v, seed, (), 1)["a"]
        P0, g0 = co.local_robust(cfg, k, tb["f"], tb["P"])
        m = co.piecewise_quadratic(cfg, k, tb["f"], tb["P"], P0, g0)
        result[str(seed)] = {"local_over_X0": co.area_ellipse(cfg, P0, g0) / a0, "over_X0": m["area"] / a0, "best_q": m}
        print(seed, result[str(seed)]["local_over_X0"], result[str(seed)]["over_X0"], flush=True)
    return result


def zcx(p, cfg, a0):
    """ZCX ellipsoids (minimum trace, maximum area; with and without our bounds) for s1-s3, accepted with the normalized margin MARGIN."""
    result, data, mg = {"margin": MARGIN}, co.data_zcx(cfg), MARGIN
    cs, law = case(cfg)
    for s in C.NET_SEEDS:
        R, row = net(cfg, rng_seed=s), {}
        pol = law_of(R, law)
        for cc in (False, True):
            for label, f in (("min_trace", co.zcx_min_trace), ("area", co.zcx_area)):
                m = f(cfg, R["a"], data, cc, mg)
                q = ("bounds_" if cc else "without_") + label
                row[q] = {"over_X0": m["area"] / a0, "delta": m["delta"], "eigval_Omega": m["eigval_Omega"], "eigval_Omega_normalized": m["eigval_Omega_normalized"], "P": m["P"], "violations": co.violations(cfg, co.ellipse_samples(m["P"], 10000), pol, 4.0)}
                print(s, q, round(m["area"] / a0, 4), row[q]["violations"], flush=True)
        row["ours_with_bounds"] = co.violations(cfg, samples(law, 10000, np.random.default_rng(9)), pol, 4.0, Uf=U_fun(law))
        result[f"s{s}"] = row
    return result


def without_bounds(p, cfg, a0, box_y=40.0):
    """Our certificate without (Y) nor output bounds; the artificial box |y| <= box_y must stay outside {U <= c}."""
    cu, result = cfg.updated(without_y_bounds=True, y_max=1e6, box_y=box_y), {}
    cs, law = case(cu)
    dm = Domain(cu, cs.f, np.zeros((cu.D, cu.D)), cs=cs)
    for nb in ("s1", "s2", "s3"):
        R = net(cfg, rng_seed=int(nb[1]))
        ev = evaluate(law, regions_of(R, law), dm, p, None, cs, a0)
        ev["c_cert"] = min(ev["c_cert"], 4975.0)
        faces = []
        for i in range(cu.T, cu.D):
            for sg in (1.0, -1.0):
                F, b = row_norm(np.vstack([cu.F_box, -sg * np.eye(cu.D)[i:i + 1]]), np.r_[cu.b_box, -(cu.box_sup[i] - 1e-6)])
                if cheb(F, b)[1] > -1e-9:
                    faces.append(bound_QP(dm, F, b))
        X = co.level_samples(law, ev["c_cert"], 10000)
        result[nb] = {**ev, "U_min_in_box": float(min(faces)), "box_outside": bool(min(faces) > ev["c_cert"]), "violations": co.violations(cu, X, law_of(R, law), 4.0, Uf=U_fun(law))}
        print(nb, short(ev, ("c", "limited_by", "over_X0")), result[nb]["U_min_in_box"], result[nb]["violations"], flush=True)
    return result


def mpc(p, cfg, a0):
    """Value function of a least-squares MPC as V."""
    result = {}
    for seed in C.REALIZATIONS:
        tb, R, row = predictor_set_of(cfg, cfg.v, seed), net(cfg, cfg.v, seed, (), 1), {}
        for met in ("DeePC", "MPC"):
            if met == "DeePC":
                cs, law = case(cfg, cfg.v, seed)
            else:
                cs = co.model_case(cfg, tb["f"])
                law, e_vol = co.complete_domain(cs, explicit_law(cs))
                if abs(e_vol) > 1e-9:
                    raise RuntimeError(f"MPC, realization {seed}: the regions do not cover the domain ({e_vol:.1e})")
            row[met] = ev = evaluate(law, regions_of(R, law), Domain(cfg, tb["f"], tb["P"], cs=cs), p, mesh(law), cs, a0)
            if met == "MPC":
                ev.update({"facets_X": len(law["hk"]), "volume_error_rel": e_vol})
            print(seed, met, short(ev, ("c", "c_I", "limited_by", "area", "over_X0", "facets_X", "volume_error_rel")), flush=True)
        result[str(seed)] = row
    return result


def synthesized(p, cfg, a0):
    """Exact data, the three laws of zcx: one quadratic function and a piecewise-quadratic one over the parts of the law, with our tests (Y), (I) and cells."""
    from certdeepc import pwq
    result, (cs, law) = {}, case(cfg)
    dm, Z = Domain(cfg, cs.f, np.zeros((cfg.D, cfg.D)), cs=cs), samples(law, 200000, np.random.default_rng(7))
    b, d0 = np.floor(Z @ cfg.S_x.T / 0.1).astype(int), state_area(cs, 1e9)[0] / a0
    n0 = len(np.unique(b, axis=0))
    for s in C.NET_SEEDS:
        for mode in ("common", "law"):
            q = pwq.Synthesis(regions_of(net(cfg, rng_seed=s), law), dm, law["hk"], law["dk"], mode == "common")
            r = q.solve(samples(law, 1500, np.random.default_rng(3)))
            m = [pwq.t_validate(x) for x in q.tasks(r["P"])]
            result[f"s{s}|{mode}"] = e = {"certified": pwq.accepted(m), "margin_min": float(min(m)), "over_X0": d0 * len(np.unique(b[q.value(Z, r["P"]) <= 1], axis=0)) / n0, "P": r["P"]}
            print(s, mode, {k: x for k, x in e.items() if k != "P"}, flush=True)
    return result


MARGIN = float(os.environ.get("CERTDEEPC_MARGIN_ZCX", co.MARGIN_ZCX))

if __name__ == "__main__":
    cfg = ORDER2()
    which = sys.argv[1:] or ["quadratic", "zcx", "nobounds", "mpc"]
    prepare_all([(cfg, 0.0, None)] + [(cfg, cfg.v, s) for s in C.REALIZATIONS], [(cfg, 0.0, None, (), s) for s in C.NET_SEEDS] + [(cfg, cfg.v, s, (), 1) for s in C.REALIZATIONS])
    a0 = area_X0(cfg)[0]
    with pool() as p:
        for q in which:
            save("comparison_" + q + (f"_m{MARGIN:g}" if q == "zcx" else ""), {"area_X0": a0, "res": {"quadratic": quadratic, "zcx": zcx, "nobounds": without_bounds, "mpc": mpc, "pwq": synthesized}[q](p, cfg, a0)})
