"""Memory matrix W and predictor set: Table I, Table II (orders 2 and 3), kappa', networks, true plant and online noise.
Usage: python memory_matrix.py eigval | leak | plant | online | table2 | summary | nets [design] | ceiling2 <kappa|diag|full> <ellipsoid|vertices> [seeds]
       | table3 <v> [kind-set ...]
"""
import json
import os
import sys
import time

from common import C, ORDER2, ORDER3, case, short, experiments, save, read, np, pool, prepare_all, net, noise, predictor_set, predictor_set_of
from certdeepc import online_noise
from certdeepc import vertices as ve
from certdeepc.config import RESULTS
from certdeepc.deepc import Case, U_fun, area_X0, explicit_law, window_fraction, mesh, samples, prepare, state_area
from certdeepc.deepc import weight
from certdeepc.memory_design import design_W, kappa_prime, origin_region
from certdeepc.plant import simulate_certified
from certdeepc.laws import origin_gain, train, law_of, regions_of
from certdeepc.verification import Domain, evaluate
from vertex_checks import vertices_cert

ARCH = {"sat": (), "2x2": (2, 2), "4x4": (4, 4), "8x8": (8, 8)}


def net2(cfg, s, nb, r=1):
    """Law of realization s: None for DeePC, else the network of the given architecture trained at 0.1 %."""
    return None if nb == "DeePC" else net(cfg, 0.004, s, ARCH[nb], r)




def t_eigval2(a):
    """Worker: full W and kappa' of one order-2 certificate."""
    s, nb, v = a
    cfg = ORDER2()
    cs, tb = prepare(cfg, v, s), predictor_set_of(cfg, v, s)
    law, R = explicit_law(cs), net2(cfg, s, nb)
    w, t, c_v = design_W(law, tb["f"], R, Fv=vertices_cert(cfg, tb), full=True, n=60000)
    return (s, nb, v), ({"W": w, "t": t, **kappa_prime(law, w)} if w is not None else {"W": None})


def t_eigval3(a):
    """Worker: kappa' of one order-3 certificate."""
    s, nb, v, W = a
    _, law = case(ORDER3(), v, s, use_hull=False)
    return (s, nb, v), {"W": W, **kappa_prime(law, np.array(W))}


def eigval():
    """Eigenvalues of W and kappa' = min U / |xi|^2 of every certificate with full W."""
    t2, t3 = [], []
    for s in C.REALIZATIONS:
        h = {}
        for n in range(1, 4):
            p = os.path.join(RESULTS, f"vertices_ceiling2_full_s{s}" + ("" if n == 1 else f"_{n}") + ".json")
            if os.path.exists(p):
                with open(p, encoding="utf-8") as f:
                    for nb, x in json.load(f).items():
                        h.setdefault(nb, set()).update(round(q[0], 12) for q in x["history"] if q[1] >= 0.30)
        t2 += [(s, nb, v) for nb, vs in h.items() for v in sorted(vs | {0.004})]
    for v in (0.0075, 0.01, 0.0125, 0.015, 0.0175):
        for s in (401, 402, 403):
            d = read(f"vertices3_full_v{v:g}_s{s}_q768")
            t3 += [(s, nb, v, d[nb]["W"]) for nb in ("DeePC", "s1") if d[nb].get("c", 0) > 0]
    print(len(t2), len(t3), flush=True)
    result = {"order2": {}, "order3": {}}
    with pool() as p:
        for label, f, ts in (("order3", t_eigval3, t3), ("order2", t_eigval2, t2)):
            for k, r in p.imap_unordered(f, ts, chunksize=1):
                result[label]["|".join(str(x) for x in k)] = r
            q = [r for r in result[label].values() if r["W"] is not None]
            print(label, "cases", len(result[label]), "without W", len(result[label]) - len(q), "eigval min W: min", min(r["eigval_min_W"] for r in q), "median", float(np.median([r["eigval_min_W"] for r in q])), "kappa' min", min(r["kappa_prime"] for r in q), "median", float(np.median([r["kappa_prime"] for r in q])), flush=True)
    c2 = read("vertices_control2_full")
    result["reproduce"] = {k: float(np.abs(np.array(x["W"]) - np.array(result["order2"][k + "|" + str(round(x["v"], 12))]["W"])).max()) for k, x in c2.items() if k + "|" + str(round(x["v"], 12)) in result["order2"]}
    result["kappa_positive_in_all"] = all(r["kappa_prime"] > 0 for n in ("order2", "order3") for r in result[n].values() if r["W"] is not None)
    print(result["reproduce"], result["kappa_positive_in_all"])
    save("w1_eigvals", result)




def chain(cfg, U, Yn, v, vert_tb, p, do_train):
    """Data -> case, law, predictor set, vertices, W, certificate (and network), with the given configuration. Nothing reads the plant."""
    cs = Case(cfg, U, Yn, v, None, cfg.lambda_rel)
    law = explicit_law(cs, vertices=False)
    tb = predictor_set(cfg, U, Yn, v)
    Fv = vertices_cert(cfg, tb)
    R = train(cs, law, (), 1) if do_train else None
    w, t, _ = design_W(law, tb["f"], R, Fv=Fv, full=True, n=40000)
    ev = ve.evaluate(law, regions_of(R, law), ve.domain(cfg, tb["f"], cs, w), Fv, p, w=w)
    return {"W": w, "t": t, "c": ev["c"], "L": tb["L"], "regions": len(law["regions"]), "k": None if R is None else R["a"], "c_cert": ev["c_cert"]}


def leak():
    """The whole chain with the plant matrices replaced by NaN gives the same network, W and c."""
    result, nan = {}, float("nan")
    with pool() as p:
        for label, cfg, v, s in (("order2", ORDER2(), 0.14092648163485166, 401), ("order3", ORDER3(), 0.015, 401)):
            U, Y = experiments(cfg)
            Yn = noise(Y, v, s)
            bad = cfg.updated(A=np.full_like(cfg.A, nan), B=np.full_like(cfg.B, nan), C=np.full_like(cfg.C, nan))
            a, b = chain(cfg, U, Yn, v, None, p, True), chain(bad, U, Yn, v, None, p, True)
            result[label] = {"with_plant": a, "plant_NaN": b, "diff_W": float(np.abs(a["W"] - b["W"]).max()), "diff_k": float(np.abs(a["k"] - b["k"]).max()), "diff_c": abs(a["c"] - b["c"]), "same_L": a["L"] == b["L"]}
            print(label, {k: x for k, x in result[label].items() if k.startswith(("diff", "same"))}, "c", a["c"], b["c"], flush=True)
    save("w1_leak", result)




def samples_Sc(law, c, w, n):
    """n windows in S_c = {U <= c}."""
    X, out, k = None, [], 0
    while sum(len(q) for q in out) < n and k < 20:
        Z = samples(law, 40000, np.random.default_rng(300 + k), 0.1)
        out.append(Z[U_fun(law, w)(Z) <= c])
        k += 1
    return np.vstack(out)[:n]


def plant():
    """True plant, 1e4 trajectories of 50 steps from S_c at the noise ceilings."""
    result = {}
    with pool() as p:
        cfg, v = ORDER2(), 0.14092648163485166
        for s in C.REALIZATIONS:
            cs, tb = prepare(cfg, v, s), predictor_set_of(cfg, v, s)
            law = explicit_law(cs)
            Fv, M = vertices_cert(cfg, tb), mesh(law)
            laws = {"DeePC": None, "sat": net2(cfg, s, "sat"), "sat_retrained": train(cs, law, (), 1), "4x4": net2(cfg, s, "4x4")}
            for nb, R in laws.items():
                w, t, _ = design_W(law, tb["f"], R, Fv=Fv, full=True, n=60000)
                if w is None:
                    result[f"2|{s}|{nb}"] = {"certified": False}
                    print(s, nb, "without W", flush=True)
                    continue
                ev = ve.evaluate(law, regions_of(R, law), ve.domain(cfg, tb["f"], cs, w), Fv, p, M, cs, None, w)
                e = {"v": v, "v_pct": 100 * v / cfg.y_max, "W": w, "t": t, **kappa_prime(law, w), **short(ev, ("c", "c_cert", "area", "limited_by", "margin_LMI_min"))}
                if ev["c"] > 0:
                    e["true_plant"] = simulate_certified(cfg, samples_Sc(law, ev["c_cert"], w, 10000), law_of(R, law), U_fun(law, w), ev["c_cert"])
                    e["control"] = ve.control(law, law_of(R, law), Fv, ev["c_cert"], w, 1000000)
                result[f"2|{s}|{nb}"] = e
                print(s, nb, short(e, ("t", "c", "area", "limited_by", "eigval_min_W", "kappa_prime")), e.get("true_plant"), e.get("control"), flush=True)
        cfg, v = ORDER3(), 0.015
        for s in (401, 402, 403):
            d = read(f"vertices3_full_v{v:g}_s{s}_q768")
            cs, law = case(cfg, v, s, use_hull=False)
            for nb in ("DeePC", "s1"):
                R, w = None if nb == "DeePC" else net(cfg, v, s, (), 1, use_hull=False), np.array(d[nb]["W"])
                e = {"v": v, "v_pct": 100 * v / cfg.y_max, "c_cert": d[nb]["c_cert"], "fraction": d[nb]["window_fraction"], **kappa_prime(law, w), "control_previous": d[nb]["control"]}
                e["true_plant"] = simulate_certified(cfg, samples_Sc(law, e["c_cert"], w, 10000), law_of(R, law), U_fun(law, w), e["c_cert"])
                result[f"3|{s}|{nb}"] = e
                print(3, s, nb, short(e, ("c_cert", "eigval_min_W", "kappa_prime")), e["true_plant"], flush=True)
    save("w1_plant", result)


def online():
    """Online noise v_on = 0.004 with full W designed for the ellipsoid, data at 0.1 %: DeePC, saturated linear laws and 2x2, 4x4, 8x8 networks (3 seeds, 5 realizations)."""
    cfg, result = ORDER2(), {}
    prepare_all([(cfg, 0.004, s) for s in C.REALIZATIONS], [(cfg, 0.004, s, q, r) for s in C.REALIZATIONS for q in ARCH.values() for r in C.NET_SEEDS])
    with pool() as p:
        for s in C.REALIZATIONS:
            cs, law = case(cfg, 0.004, s)
            tb = predictor_set_of(cfg, 0.004, s)
            for nb in ("DeePC", *ARCH):
                for r in ((0,) if nb == "DeePC" else C.NET_SEEDS):
                    R = None if nb == "DeePC" else net2(cfg, s, nb, r)
                    w, t, _ = design_W(law, tb["f"], R, P=tb["P"], full=True, n=40000)
                    e = online_noise.certify(p, cs, law, R, tb, 0.004, w=w)
                    e.update({"W": w, "t": t, **kappa_prime(law, w)})
                    if e["certified"]:
                        for m in ("uniform", "adverse"):
                            e["simulation_" + m] = online_noise.simulate(law, R, e["c"], e["c_min"], tb, 0.004, m, w=w)[0]
                    result[f"{s}|{nb}|{r}"] = e
                    print(s, nb, r, short(e, ("certified", "reason", "t", "dbar", "c", "c_min_over_c", "margin_LMI_min", "kappa_prime", "time_s")), {k: e["simulation_adverse"][k] for k in ("violates_y", "violates_u", "exits_of_c", "exits_of_c_min_after_enter", "no_enter")} if e["certified"] else None, flush=True)
    print("certify", sum(e["certified"] for e in result.values()), "de", len(result))
    save("w1_online", result)




def weights(kind, set_kind, law, tb, Fv, R, n=40000):
    """W of a kind (kappa: kappa (1..T); diag: diagonal by LP; full) designed for the given predictor set."""
    if kind == "kappa":
        return None, None
    w, t, _ = design_W(law, tb["f"], R, full=kind == "full", n=n, **({"Fv": Fv} if set_kind == "vertices" else {"P": tb["P"]}))
    return w, t


def origin_failure(law, Fv, R, w):
    """True if the origin cell does not decrease at some vertex (then there is no vertex certificate)."""
    cfg, D, g0 = law["cfg"], law["cfg"].D, origin_region(law)
    H = g0["H"] + weight(cfg, w)
    As = (cfg.SH + np.outer(np.eye(D)[cfg.IU], g0["Ku"] if R is None else origin_gain(R)))[None] + np.eye(D)[cfg.IY][None, :, None] * Fv[:, None, :]
    return bool(np.linalg.eigvalsh(np.einsum("vji,jk,vkl->vil", As, H, As) - H)[:, -1].max() >= 0)


def measure(p, cfg, cs, law, tb, Fv, R, kind, set_kind, M=None, a0=None, n=40000, stored=None):
    """Certificate of one law with one kind of W and predictor set. stored: a W already proposed (with its t), verified instead of a new design."""
    w, t = (np.array(stored["W"]), stored["t"]) if stored else weights(kind, set_kind, law, tb, Fv, R, n)
    if kind != "kappa" and w is None:
        return {"c": 0.0, "area": 0.0, "limited_by": "without W", "t": t, "window_fraction": 0.0}
    if set_kind == "vertices" and origin_failure(law, Fv, R, w):
        return {"c": 0.0, "area": 0.0, "limited_by": "origin", "t": t, "W": w, "window_fraction": 0.0, **kappa_prime(law, w)}
    regs = regions_of(R, law)
    ev = ve.evaluate(law, regs, ve.domain(cfg, tb["f"], cs, w), Fv, p, M, cs, a0, w) if set_kind == "vertices" else evaluate(law, regs, Domain(cfg, tb["f"], tb["P"], w, cs=cs), p, M, cs, a0, False, w)
    ev["t"], ev["W"] = t, w
    if ev["c"] > 0:
        ev.update(kappa_prime(law, w))
        if cfg.T == 3:
            ev["window_fraction"] = window_fraction(law, ev["c_cert"], w, 30000)
    return ev


KINDS = [(t, c) for t in ("kappa", "diag", "full") for c in ("ellipsoid", "vertices")]


def table2(v=0.004):
    """Order 2 at 0.1 %: every kind of W and predictor set, DeePC and the saturated linear law, five realizations (Table I, Table II)."""
    cfg, result = ORDER2(), {}
    a0 = area_X0(cfg)[0]
    with pool() as p:
        for s in C.REALIZATIONS:
            cs, law = case(cfg, v, s)
            tb, M = predictor_set_of(cfg, v, s), mesh(law)
            Fv = vertices_cert(cfg, tb)
            for nb in ("DeePC", "sat"):
                for kind, set_kind in KINDS:
                    result[f"{s}|{nb}|{kind}|{set_kind}"] = e = measure(p, cfg, cs, law, tb, Fv, net2(cfg, s, nb), kind, set_kind, M, a0)
                    print(s, nb, kind, set_kind, short(e, ("c", "limited_by", "area", "over_X0", "eigval_min_W", "kappa_prime", "t")), flush=True)
    save("w1_table2", result)


def ceiling2(kind, set_kind, seeds=C.REALIZATIONS):
    """Noise ceiling (largest v with area >= 0.30 of the domain), order 2: grid x 1.25 and bisection."""
    cfg, result, t0 = ORDER2(), {}, time.time()
    with pool() as p:
        for s in seeds:
            for nb in ("DeePC", "sat"):
                R, hist, found = net2(cfg, s, nb), [], {}

                def ok(v):
                    try:
                        cs, tb = prepare(cfg, v, s), predictor_set_of(cfg, v, s)
                        law = explicit_law(cs)
                        ev = measure(p, cfg, cs, law, tb, vertices_cert(cfg, tb), R, kind, set_kind, mesh(law), None) if cs.rank == 14 else {"area": 0.0, "limited_by": "rank 13", "c": 0.0}
                    except Exception as e:
                        ev = {"area": 0.0, "limited_by": f"failure {type(e).__name__}: {str(e)[:80]}", "c": 0.0}
                    hist.append([v, ev.get("area", 0.0), ev["limited_by"], ev["c"], ev.get("eigval_min_W"), ev.get("kappa_prime")])
                    print(s, nb, kind, set_kind, hist[-1], round(time.time() - t0), flush=True)
                    if ev.get("area", 0.0) >= 0.30:
                        found[v] = {"W": ev.get("W"), "c": ev["c"], "c_cert": ev["c_cert"], "area": ev["area"]}
                    return v in found
                lo, hi, v = 0.0, None, 0.016 if kind == "kappa" else 0.02
                while hi is None and v < 0.4:
                    if ok(v):
                        lo, v = v, v * 1.25
                    else:
                        hi = v
                if lo == 0.0:
                    for v in (0.016, 0.0125, 0.01, 0.008):
                        if ok(v):
                            lo = v
                            break
                        hi = v
                while lo > 0 and hi is not None and hi / lo > 1.03:
                    md = float(np.sqrt(lo * hi))
                    lo, hi = (md, hi) if ok(md) else (lo, md)
                result[f"{s}|{nb}"] = {"v_max": lo, "v_max_pct": 100 * lo / cfg.y_max, "certificate": found.get(lo), "history": hist}
    print(kind, set_kind, "worst", min(x["v_max_pct"] for x in result.values()), "median", float(np.median([x["v_max_pct"] for x in result.values()])))
    save(f"w1_ceiling2_{kind}_{set_kind}" + ("" if len(seeds) == 5 else "_s" + "_".join(map(str, seeds))), result)


def table3(v, kinds):
    """Order 3 at noise v: kinds of W and predictor sets, DeePC and s1, three realizations."""
    cfg, sc = ORDER3(), {"use_hull": False}
    prepare_all([(cfg, v, s, sc) for s in (401, 402, 403)], [(cfg, v, s, (), 1, sc) for s in (401, 402, 403)])
    result = {}
    with pool() as p:
        for s in (401, 402, 403):
            cs, law = case(cfg, v, s, use_hull=False)
            tb = predictor_set_of(cfg, v, s)
            Fv = vertices_cert(cfg, tb)
            for nb in ("DeePC", "s1"):
                R = None if nb == "DeePC" else net(cfg, v, s, (), 1, use_hull=False)
                for kind, set_kind in kinds:
                    result[f"{s}|{nb}|{kind}|{set_kind}"] = e = measure(p, cfg, cs, law, tb, Fv, R, kind, set_kind, n=100000)
                    print(v, s, nb, kind, set_kind, short(e, ("c", "limited_by", "window_fraction", "eigval_min_W", "kappa_prime", "t", "time_s")), flush=True)
    save(f"w1_table3_v{v:g}_" + "_".join(sorted({t[0] + t[1][0] for t in kinds})), result)


def nets(design=False):
    """ReLU networks 2x2, 4x4, 8x8 (3 seeds, 5 realizations, trained at 0.1 %) with full W and vertices: area at 0.1 %, certificate and true plant at 3.52 %.
    The W stored in results/single_output/nets_W.json are verified; design: they are proposed again by eq. (8) (saved apart, as w1_nets_design)."""
    cfg, result, W = ORDER2(), {}, {} if design else json.load(open(os.path.join(C.ROOT, "results", "single_output", "nets_W.json"), encoding="utf-8"))
    a0, v2 = area_X0(cfg)[0], 0.14092648163485166
    prepare_all([(cfg, 0.004, s) for s in C.REALIZATIONS], [(cfg, 0.004, s, ARCH[q], r) for s in C.REALIZATIONS for q in ("2x2", "4x4", "8x8") for r in C.NET_SEEDS])
    with pool() as p:
        for s in C.REALIZATIONS:
            for v in (0.004, v2):
                cs, tb = prepare(cfg, v, s), predictor_set_of(cfg, v, s)
                law = explicit_law(cs)
                Fv, M, aD = vertices_cert(cfg, tb), mesh(law), state_area(cs, 1e4)[0]
                for nb in ("2x2", "4x4", "8x8"):
                    for q in C.NET_SEEDS:
                        R = net2(cfg, s, nb, q)
                        e = measure(p, cfg, cs, law, tb, Fv, R, "full", "vertices", M, a0 if v == 0.004 else None, stored=W.get(f"{s}|{nb}|{q}|{v:.4g}"))
                        if e["c"] > 0:
                            w = e["W"]
                            e["true_plant"] = simulate_certified(cfg, samples_Sc(law, e["c_cert"], w, 10000), law_of(R, law), U_fun(law, w), e["c_cert"])
                            e["area_exact"] = state_area(cs, e["c_cert"], w)[0] / aD
                        result[f"{s}|{nb}|{q}|{v:.4g}"] = e
                        print(s, nb, q, round(v, 4), short(e, ("c", "limited_by", "area", "over_X0", "kappa_prime", "margin_LMI_min", "t", "time_s")), sum(x for k, x in e.get("true_plant", {}).items() if k != "trajectories"), flush=True)
    for v in (0.004, v2):
        q = [e for k, e in result.items() if k.endswith(f"|{v:.4g}")]
        print(v, "certified (area >= 0.30)", sum(e.get("area", 0) >= 0.30 for e in q), "de", len(q))
    save("w1_nets" + ("_design" if design else ""), result)


def summary():
    """Table I: ceiling (worst and median), area at 0.1 % and kappa' of every combination; order 2 (DeePC and saturated linear, 5 realizations) and order 3 (DeePC and s1, 3 realizations)."""
    import glob
    result, loaded = {"order2": {}, "order3": {}}, lambda n: json.load(open(os.path.join(RESULTS, n), encoding="utf-8"))
    t2 = loaded("w1_table2.json")
    te = {}
    te["kappa", "vertices"] = {f"{s}|{n}": read(f"vertices_ceiling2_s{s}")[n]["v_max_pct"] for s in C.REALIZATIONS for n in ("DeePC", "sat")}
    te["full", "vertices"] = {f"{s}|{n}": read(f"vertices_ceiling2_full_s{s}")[n]["v_max_pct"] for s in C.REALIZATIONS for n in ("DeePC", "sat")}
    for tc in (("kappa", "ellipsoid"), ("diag", "ellipsoid"), ("diag", "vertices"), ("full", "ellipsoid")):
        te[tc] = {k: x["v_max_pct"] for k, x in loaded(f"w1_ceiling2_{tc[0]}_{tc[1]}.json").items()}
        for p in glob.glob(os.path.join(RESULTS, f"w1_ceiling2_{tc[0]}_{tc[1]}_s*.json")):
            te[tc].update({k: x["v_max_pct"] for k, x in json.load(open(p, encoding="utf-8")).items()})
    for tc in KINDS:
        e = [x for k, x in t2.items() if k.endswith("|".join(tc))]
        v = list(te[tc].values())
        result["order2"]["|".join(tc)] = {"ceiling_worst_pct": min(v), "ceiling_median_pct": float(np.median(v)), "area_worst": min(x["over_X0"] for x in e), "area_median": float(np.median([x["over_X0"] for x in e])), "kappa_min": min(x["kappa_prime"] for x in e), "eigval_min_W": min(x["eigval_min_W"] for x in e), "ceiling_by_case": te[tc]}
    fr = {}
    for p in glob.glob(os.path.join(RESULTS, "w1_table3_v*.json")):
        v = float(os.path.basename(p).split("_v")[1].split("_")[0])
        for k, x in json.load(open(p, encoding="utf-8")).items():
            s, n, t, c = k.split("|")
            fr[t, c, v, f"{s}|{n}"] = (x.get("window_fraction", 0.0), x.get("kappa_prime"), x.get("eigval_min_W"))
    for mode, t, vs in (("weights123", "kappa", (0.0015,)), ("lp", "diag", (0.0025, 0.0035)), ("full", "full", (0.0075, 0.01, 0.0125, 0.015, 0.0175))):
        for v in vs:
            for s in (401, 402, 403):
                try:
                    d = read(f"vertices3_{mode}_v{v:g}_s{s}_q768")
                except FileNotFoundError:
                    continue
                for n in ("DeePC", "s1"):
                    q = kappa_prime(case(ORDER3(), v, s, use_hull=False)[1], None if d[n]["W"] is None else np.array(d[n]["W"])) if d[n].get("c", 0) > 0 else {}
                    fr.setdefault((t, "vertices", v, f"{s}|{n}"), (d[n].get("window_fraction", 0.0) if d[n].get("c", 0) > 0 else 0.0, q.get("kappa_prime"), q.get("eigval_min_W")))
    cases = [f"{s}|{n}" for s in (401, 402, 403) for n in ("DeePC", "s1")]
    for tc in KINDS:
        tp = {}
        for q in cases:
            ok = [v for (t, c, v, k), x in fr.items() if (t, c) == tc and k == q and x[0] >= 0.30]
            tp[q] = 100 * max(ok, default=0.0) / 5
        e = [fr[(*tc, 0.005, q)] for q in cases if (*tc, 0.005, q) in fr]
        kp = [x[1] for (t, c, v, k), x in fr.items() if (t, c) == tc and x[1]]
        lm = [x[2] for (t, c, v, k), x in fr.items() if (t, c) == tc and x[2]]
        result["order3"]["|".join(tc)] = {"ceiling_worst_pct": min(tp.values()), "ceiling_median_pct": float(np.median(list(tp.values()))), "area_worst": min((x[0] for x in e), default=None), "area_median": float(np.median([x[0] for x in e])) if e else None, "cases_area": len(e),
                                        "kappa_min": min(kp, default=None), "eigval_min_W": min(lm, default=None), "ceiling_by_case": tp}
    for o in result:
        for k, x in result[o].items():
            print(o, k, {q: (round(v, 4) if isinstance(v, float) else v) for q, v in x.items() if q != "ceiling_by_case"}, x["ceiling_by_case"] if o == "order3" else "")
    save("w1_summary", result)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "nets":
        nets("design" in a or os.environ.get("CERTDEEPC_RECOMPUTE") == "1")
    elif a[0] in ("eigval", "leak", "plant", "online", "table2", "summary"):
        globals()[a[0]]()
    elif a[0] == "ceiling2":
        ceiling2(a[1], a[2], [int(x) for x in a[3:]] or C.REALIZATIONS)
    elif a[0] == "table3":
        table3(float(a[1]), [tuple(q.split("-")) for q in a[2:]] or KINDS)
