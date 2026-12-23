"""Cases where the choice of law changes the certified set. Usage: python law_sweep.py | python law_sweep.py noise <pole> <umax> [ymax]
Default: exact data, unstable pole {1.2, 1.4, 1.6} x |u| <= {1, 0.6, 0.4}, |y| <= 4: DeePC, saturated linear laws (3 seeds) and a 4x4 network.
"""
import sys
import time

from common import C, ORDER2, case, short, save, np, pool, prepare_all, net, predictor_set_of
from certdeepc import vertices as ve
from certdeepc.comparison import counterexamples, simulate_from
from certdeepc.deepc import U_fun, area_X0, state_area, diagnosis, mesh, samples
from certdeepc.memory_design import design_W
from certdeepc.plant import simulate_certified
from certdeepc.storage import proposals
from certdeepc.laws import max_error, law_of, dead_neurons, numbers, regions_of
from certdeepc.verification import Domain, evaluate
from vertex_checks import vertices_cert
from memory_matrix import measure, samples_Sc

POLES, UMAX = (1.2, 1.4, 1.6), (1.0, 0.6, 0.4)


def config(pole, umax, ymax=4.0):
    """Order-2 configuration with the given unstable pole and bounds."""
    return ORDER2(A=np.array([[pole, 1.0], [0.0, 0.7]]), u_max=umax, y_max=ymax, v=0.001 * ymax)


def limited_by(ev):
    """Test that sets the certified level."""
    if ev["c"] <= 0:
        return ev["limited_by"]
    return "none" if ev["c"] >= 1e4 else ev["limited_by"]


def nominal(p, cfg, cs, law, M, a0, R, kind, key):
    """Certificate of one law with exact data."""
    for w, _, _ in proposals(key if kind == "full" else None, lambda: design_W(law, cs.f, R, Fv=cs.f[None], full=True, n=40000) if kind == "full" else (None, 0.0)):
        if kind == "full" and w is None:
            return {"c": 0.0, "area": 0.0, "over_X0": 0.0, "limited_by": "without W"}
        e = evaluate(law, regions_of(R, law), Domain(cfg, cs.f, np.zeros((cfg.D, cfg.D)), w, cs=cs), p, M, cs, a0, True, w)
        if e["c"] > 0:
            break
    e["W"], e["limited_by"] = w, limited_by(e)
    if e["c"] > 0:
        Xc = samples_Sc(law, min(e["c_cert"], 1e4), w, 5000)
        e["true_plant"] = simulate_certified(cfg, Xc, law_of(R, law), U_fun(law, w), max(e["c_cert"], 1e4) if e["c"] >= 1e4 else e["c_cert"])
    return e


def sweep():
    """Nine cases with exact data."""
    result, laws = {}, [("DeePC", None)] + [(f"linear_s{s}", ((), s)) for s in C.NET_SEEDS] + [("4x4_s1", ((4, 4), 1))]
    cfgs = [config(a, b) for a in POLES for b in UMAX]
    prepare_all([(c, 0.0, None) for c in cfgs], [(c, 0.0, None, *q) for c in cfgs for _, q in laws if q])
    with pool() as p:
        for cfg in cfgs:
            t0, k = time.time(), f"{cfg.A[0, 0]:g}|{cfg.u_max:g}"
            cs, law = case(cfg)
            a0, M = area_X0(cfg)[0], mesh(law)
            tb = {"f": cs.f, "P": np.zeros((cfg.D, cfg.D))}
            f = {"y_max": cfg.y_max, "area_X0": a0, "domain_over_X0": state_area(cs, 1e4)[0] / a0, "diag": diagnosis(cs, law), "laws": {}}
            print(k, short(f, ("area_X0", "domain_over_X0")), short(f["diag"], ("regions", "complete", "volume", "volume_sum", "error_V_max", "without_region")), flush=True)
            for nb, q in laws:
                R = None if q is None else net(cfg, 0.0, None, *q)
                e = {t: nominal(p, cfg, cs, law, M, a0, R, t, f"law_sweep|{k}|{nb}") for t in ("kappa", "full")}
                if R is not None:
                    e["error_max"], e["neurons"] = max_error(p, regions_of(R, law), law), dead_neurons(R, law)
                    e["counterexamples"], _ = counterexamples(law, R, tb, cfg.f_true, 100000)
                    e["simulation_domain"] = simulate_from(law, R, samples(law, 3000, np.random.default_rng(301)))
                f["laws"][nb] = e
                print("  ", nb, *[(t, short(e[t], ("c", "limited_by", "area", "over_X0", "fail_without_level", "margin_LMI_min"))) for t in ("kappa", "full")], round(e.get("error_max", 0), 3), {x: e["simulation_domain"][x] for x in ("no_converge_1e-4", "y_outside")} if R is not None else "", [sum(v for n, v in e[t].get("true_plant", {}).items() if n in ("U_no_decrease", "exit_of_S_c", "violate_bounds", "law_undefined")) for t in ("kappa", "full")], flush=True)
            f["time_s"] = round(time.time() - t0, 1)
            result[k] = f
    save("law_sweep", result)


def noisy(pole, umax, ymax=4.0):
    """Noisy data at 0.1 % of ymax, full W, vertices, five realizations."""
    cfg = config(pole, umax, ymax)
    arch = [(), (2, 2), (4, 4), (8, 8)]
    prepare_all([(cfg, cfg.v, s) for s in C.REALIZATIONS], [(cfg, cfg.v, s, q, r) for s in C.REALIZATIONS for q in arch for r in C.NET_SEEDS])
    a0, result = area_X0(cfg)[0], {"pole": pole, "u_max": umax, "y_max": ymax, "v": cfg.v, "cases": {}}
    with pool() as p:
        for s in C.REALIZATIONS:
            cs, law = case(cfg, cfg.v, s)
            tb, M = predictor_set_of(cfg, cfg.v, s), mesh(law)
            Fv = vertices_cert(cfg, tb)
            dom = state_area(cs, 1e4)[0] / a0
            print(s, "regions", len(law["regions"]), "vertices", len(Fv), "domain/X0", round(dom, 4), "diag", short(diagnosis(cs, law), ("complete", "error_V_max", "without_region", "rank_hankel")), flush=True)
            for nb, q, r in [("DeePC", None, 1)] + [(("x".join(map(str, q)) or "linear"), q, r) for q in arch for r in C.NET_SEEDS]:
                R = None if q is None else net(cfg, cfg.v, s, q, r)
                e = measure(p, cfg, cs, law, tb, Fv, R, "full", "vertices", M, a0)
                e["limited_by"], e["domain_over_X0"] = limited_by(e), dom
                w = e.get("W")
                if R is not None:
                    e["error_max"], e["neurons"], e["numbers"] = max_error(p, regions_of(R, law), law), dead_neurons(R, law), numbers(R)
                    e["counterexamples"], pts = counterexamples(law, R, tb, cfg.f_true, 100000, w)
                    e["simulation_counterexamples"] = {n: simulate_from(law, R, X.copy(), 200, w) for n, X in pts.items()}
                    e["simulation_domain"] = simulate_from(law, R, samples(law, 3000, np.random.default_rng(301)), 200, w)
                if e["c"] > 0:
                    e["control"] = ve.control(law, law_of(R, law), Fv, e["c_cert"], w, n=200000)
                    e["true_plant"] = simulate_certified(cfg, samples_Sc(law, e["c_cert"], w, 10000), law_of(R, law), U_fun(law, w), e["c_cert"])
                result["cases"][f"{s}|{nb}|{r}"] = e
                print(s, nb, r, short(e, ("c", "limited_by", "over_X0", "kappa_prime", "margin_LMI_min", "error_max", "time_s")), e.get("control"), "plant", sum(v for n, v in e.get("true_plant", {}).items() if n not in ("trajectories",)), "U increases (true plant)", e.get("counterexamples", {}).get("true_plant", {}).get("U_increases"), {n: (x["no_converge_1e-4"], x["y_outside"], x["n"]) for n, x in e.get("simulation_counterexamples", {}).items()}, "domain", {x: e["simulation_domain"][x] for x in ("no_converge_1e-4", "y_outside")} if R is not None else "", flush=True)
    save(f"law_noise_p{pole:g}_u{umax:g}", result)


if __name__ == "__main__":
    if sys.argv[1:2] == ["noise"]:
        noisy(*map(float, sys.argv[2:5]))
    else:
        sweep()
