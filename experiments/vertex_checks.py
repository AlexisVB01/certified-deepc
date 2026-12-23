"""Exact vertices of F and S, vertex certificate against the ellipsoid, noise ceilings and sampling checks.
Usage: python vertex_checks.py exact2 | exact3 [v1,v2,..] | areas2 [--nets] | ceiling2 <seed> [laws] [full] | ellipsoid2 <v1,v2,..> | control2 [seeds] [full]
       | one3 <v> <seed> <q_e> [weights123|lp|full] | qp3 <v> <seed> <q_e> <mode>
"""
import sys
import time

from common import ORDER2, ORDER3, C, case, short, save, np, pool, prepare_all, net, predictor_set_of
from certdeepc import vertices as ve
from certdeepc.deepc import area_X0, window_fraction, explicit_law, mesh, samples, prepare
from certdeepc.memory_design import design_W
from certdeepc.storage import proposals
from certdeepc.plant import simulate_certified
from certdeepc.deepc import U_fun
from certdeepc.laws import law_of, regions_of
from certdeepc.predictor_set import summary
from certdeepc.verification import Domain, evaluate


def vertices_cert(cfg, tb, predictor_set="S"):
    """Vertices (Qhull, widened by 1e-9) used in the certificate; with the set S, those of S (union over orthants)."""
    if predictor_set == "F":
        V = tb["f"] + tb["V"]
    else:
        V = np.vstack([ve.vertices_float(A, b)[0] for A, b in ve.inequalities_S(cfg, tb)])
    return ve.widen(V, tb["f"])


def exact(cfg, vs, seeds):
    """Exact vertices of F(L*) and S, compared with Qhull."""
    result = {}
    for v in vs:
        for s in seeds:
            tb = predictor_set_of(cfg, v, s)
            q = {"L": tb["L"], "vertices_F_pset": len(tb["V"])}
            A, b = ve.inequalities_F(tb)
            for label, (A_, b_) in [("F", (A, b))] + [(f"S{i}", x) for i, x in enumerate(ve.inequalities_S(cfg, tb))]:
                e = ve.exact_vertices(A_, b_)
                e["hausdorff_qhull"] = ve.set_distance(e["V"], e["Vf"])
                e["f0_inside"] = bool(np.all(A_ @ cfg.f_true <= b_))
                q[label] = {k: x for k, x in e.items() if k not in ("V", "Vf")}
                print(cfg.T, v, s, label, q[label], flush=True)
            rng, n = np.random.default_rng(0), 20000
            Vs = vertices_cert(cfg, tb)
            d = rng.standard_normal((200, cfg.D))
            q["width_S_over_F"] = float(np.median(np.ptp(Vs @ d.T, axis=0) / np.ptp(tb["V"] @ d.T, axis=0)))
            result[f"{v:g}|{s}"] = q
    save(f"exact_vertices{cfg.T}", result)


def areas2(nets):
    """Order 2: certified area with the vertices against the ellipsoid at 0.1 % noise."""
    cfg = ORDER2()
    a0, v, result = area_X0(cfg)[0], cfg.v, {}
    arch = [(), (2, 2), (4, 4), (8, 8)] if nets else [()]
    prepare_all([(cfg, v, s) for s in C.REALIZATIONS], [(cfg, v, s, q, 1) for s in C.REALIZATIONS for q in arch])
    with pool() as p:
        for s in C.REALIZATIONS:
            cs, law = case(cfg, v, s)
            tb, M = predictor_set_of(cfg, v, s), mesh(law)
            Fv = vertices_cert(cfg, tb)
            dm = ve.domain(cfg, tb["f"], cs)
            for nb in ["DeePC"] + ["x".join(map(str, q)) or "sat" for q in arch]:
                R = None if nb == "DeePC" else net(cfg, v, s, () if nb == "sat" else tuple(int(x) for x in nb.split("x")), 1)
                regs = regions_of(R, law)
                e = {"vertices": ve.evaluate(law, regs, dm, Fv, p, M, cs, a0), "ellipsoid": evaluate(law, regs, Domain(cfg, tb["f"], tb["P"], cs=cs), p, M, cs, a0)}
                e["control"] = ve.control(law, law_of(R, law), Fv, e["vertices"]["c_cert"])
                result[f"{s}|{nb}"] = e
                print(s, nb, "vert", short(e["vertices"], ("c", "limited_by", "over_X0", "cells", "multipliers_reused", "fail_without_level", "margin_LMI_min", "time_s")), "ell", short(e["ellipsoid"], ("c", "limited_by", "over_X0", "time_s")), e["control"], flush=True)
    save("vertices_areas2", result)


def ellipsoid2(vs, seeds):
    """Order 2, full W designed for the vertices: vertices against the ellipsoid with the same W (law s1)."""
    cfg, result = ORDER2(), {}
    with pool() as p:
        for v in vs:
            for s in seeds:
                cs, tb = prepare(cfg, v, s), predictor_set_of(cfg, v, s)
                law = explicit_law(cs)
                Fv, M, R = vertices_cert(cfg, tb), mesh(law), net(cfg, cfg.v, s, (), 1)
                w, t, _ = design_weights(law, tb["f"], Fv, R, 60000, full=True)
                if w is None:
                    continue
                e = ve.evaluate(law, regions_of(R, law), ve.domain(cfg, tb["f"], cs, w), Fv, p, M, cs, None, w)
                q = evaluate(law, regions_of(R, law), Domain(cfg, tb["f"], tb["P"], w, cs=cs), p, M, cs, None, margins=False)
                result[f"{v:g}|{s}"] = {"t": t, "vertices": e, "ellipsoid": q}
                print(v, s, "t", round(t, 3), "vert", short(e, ("c", "area", "limited_by")), "ell", short(q, ("c", "area", "limited_by")), flush=True)
    save("vertices_ellipsoid2", result)


def ceiling2(seed, laws, full=False):
    """Largest v with area >= 0.30 of the domain using the vertices (networks fixed at v = 0.004; DeePC recomputed): grid x 1.25 and bisection."""
    cfg, t0 = ORDER2(), time.time()
    a0, result = area_X0(cfg)[0], {}
    arch = {"sat": (), "2x2": (2, 2), "4x4": (4, 4), "8x8": (8, 8)}
    prepare_all([(cfg, cfg.v, seed)], [(cfg, cfg.v, seed, arch[q], 1) for q in laws if q in arch])
    with pool() as p:
        for nb in laws:
            R, hist = None if nb == "DeePC" else net(cfg, cfg.v, seed, arch[nb], 1), []
            found = {}

            def ok(v):
                try:
                    tb = predictor_set_of(cfg, v, seed)
                    cs = prepare(cfg, v, seed)
                    law = explicit_law(cs)
                    Fv, M = vertices_cert(cfg, tb), mesh(law)
                    for w, t, origin in proposals(f"ceiling2|{seed}|{nb}|{v:.9g}" if full else None, lambda: design_weights(law, tb["f"], Fv, R, 60000, full=True) if full else (None, 0.0)):
                        if full and w is None:
                            raise ValueError("no W")
                        ev = ve.evaluate(law, regions_of(R, law), ve.domain(cfg, tb["f"], cs, w), Fv, p, M, cs, None if full else a0, w)
                        if ev["c"] > 0:
                            break
                except Exception as e:
                    ev = {"area": 0.0, "limited_by": f"failure {type(e).__name__}: {str(e)[:80]}", "c": 0.0}
                hist.append([v, ev.get("area", 0.0), ev["limited_by"], ev["c"], ev.get("over_X0")])
                print(seed, nb, hist[-1], round(time.time() - t0), flush=True)
                if ev.get("area", 0.0) >= 0.30:
                    found[v] = {"W": w, "W_from": origin if full else "standard", "c": ev["c"], "c_cert": ev["c_cert"], "area": ev["area"], "limited_by": ev["limited_by"]}
                return v in found
            lo, hi, v = 0.0, None, 0.025 if full else 0.016
            while hi is None and v < 0.4:
                if ok(v):
                    lo, v = v, v * 1.25
                else:
                    hi = v
            while lo > 0 and hi is not None and hi / lo > 1.03:
                md = float(np.sqrt(lo * hi))
                lo, hi = (md, hi) if ok(md) else (lo, md)
            result[nb] = {"v_max": lo, "v_max_pct": 100 * lo / cfg.y_max, "certificate": found.get(lo), "certificates": {repr(float(v)): q for v, q in found.items()}, "history": hist}
    save("vertices_ceiling2" + ("_full" if full else "") + f"_s{seed}", result)




def design_weights(law, f, Fv, R, n=100000, c_min=3.0, full=False):
    """Memory matrix for the vertex certificate (diagonal, LP or full)."""
    return design_W(law, f, R, Fv=Fv, full=full, n=n, c_min=c_min)


def one3(v, seed, q_e, mode="lp", laws=("DeePC", "s1")):
    """Order 3, one realization: vertex certificate with the given weights."""
    cfg, sc, t0 = ORDER3(q_e=q_e), {"use_hull": False}, time.time()
    prepare_all([(cfg, v, seed, sc)], [(cfg, v, seed, (), 1, sc)])
    cs, law = case(cfg, v, seed, use_hull=False)
    tb = predictor_set_of(cfg, v, seed)
    Fv = vertices_cert(cfg, tb)
    result = {"v": v, "v_pct": 100 * v / cfg.y_max, "rng_seed": seed, "q_e": q_e, "mode": mode, "predictor_set": summary(tb), "vertices_S": len(Fv), "regions": len(law["regions"]), "facets": len(law["hk"]), "complete": law["complete"]}
    print(v, seed, q_e, "regions", result["regions"], "vertices", len(Fv), round(time.time() - t0), flush=True)
    with pool() as p:
        for nb in laws:
            R = None if nb == "DeePC" else net(cfg, v, seed, (), 1, use_hull=False)
            for w, t, origin in proposals(f"vertices3|{mode}|{v:g}|{seed}|{nb}", lambda: (None, None) if mode == "weights123" else design_weights(law, tb["f"], Fv, R, full=mode == "full")):
                ev = ve.evaluate(law, regions_of(R, law), ve.domain(cfg, tb["f"], cs, w), Fv, p, w=w) if mode == "weights123" or w is not None else {"c": 0.0}
                if ev["c"] > 0:
                    break
            q = {"W": w, "t": t, "W_from": "standard" if mode == "weights123" else origin}
            print(v, seed, nb, "t", t, "W", q["W_from"], round(time.time() - t0), flush=True)
            if mode == "weights123" or w is not None:
                if ev["c"] > 0:
                    ev["window_fraction"] = window_fraction(law, ev["c_cert"], w, 30000)
                    X = samples(law, 30000, np.random.default_rng(301))
                    X = X[U_fun(law, w)(X) <= ev["c_cert"]][:4000]
                    ev["simulation"] = simulate_certified(cfg, X, law_of(R, law), U_fun(law, w), ev["c_cert"]) if len(X) else None
                    ev["control"] = ve.control(law, law_of(R, law), Fv, ev["c_cert"], w, 200000)
                q.update(ev)
                if mode != "weights123" and ev["c"] > 0:
                    ee = evaluate(law, regions_of(R, law), Domain(cfg, tb["f"], tb["P"], w, cs=cs), p, margins=False)
                    q["ellipsoid"] = {k: ee.get(k) for k in ("c", "limited_by", "fail_without_level", "cells", "alpha_origin")}
                    if ee["c"] > 0:
                        q["ellipsoid"]["window_fraction"] = window_fraction(law, ee["c_cert"], w, 30000)
                    print(v, seed, nb, "ellipsoid, same W", q["ellipsoid"], flush=True)
            result[nb] = q
            print(v, seed, q_e, nb, short(q, ("c", "c_cert", "limited_by", "c_Y", "c_I", "fail_without_level", "cells", "multipliers_reused", "window_fraction", "margin_LMI_min", "alpha_origin", "t", "c_V_design", "time_s")), q.get("control"), flush=True)
    result["time_s"] = round(time.time() - t0, 1)
    save(f"vertices3_{mode}_v{v:g}_s{seed}_q{q_e}", result)
    return result


def control2(seeds, full=False):
    """At the ceiling of each realization (order 2): certificate, 1e6 pairs with f in the set, true plant (1e4 x 50) and f_0 in S."""
    from common import read
    cfg, result = ORDER2(), {}
    a0 = area_X0(cfg)[0]
    with pool() as p:
        for s in seeds:
            v = min(x["v_max"] for x in read("vertices_ceiling2" + ("_full" if full else "") + f"_s{s}").values())
            tb, cs = predictor_set_of(cfg, v, s), prepare(cfg, v, s)
            law = explicit_law(cs)
            Fv, M = vertices_cert(cfg, tb), mesh(law)
            for nb in ("DeePC", "sat"):
                R = None if nb == "DeePC" else net(cfg, cfg.v, s, (), 1)
                for w, _, _ in proposals(f"ceiling2|{s}|{nb}|{v:.9g}" if full else None, lambda: design_weights(law, tb["f"], Fv, R, 60000, full=True) if full else (None, 0.0)):
                    ev = ve.evaluate(law, regions_of(R, law), ve.domain(cfg, tb["f"], cs, w), Fv, p, M, cs, None if full else a0, w)
                    if ev["c"] > 0:
                        break
                X, DW = samples(law, 60000, np.random.default_rng(301)), np.diag(np.tile(cfg.weights_W, 2)) if w is None else w
                X = X[U_fun(law, w)(X) <= ev["c_cert"]][:10000]
                rs = np.array(p.map(t_qp, [(cs, DW, ev["c_cert"], R, X[i:i + 500], Fv[np.random.default_rng(i).integers(0, len(Fv), len(X[i:i + 500]))]) for i in range(0, len(X), 500)]))
                e = {"v": v, "v_pct": 100 * v / cfg.y_max, "f0_in_S": all(bool(np.all(A @ cfg.f_true <= b)) for A, b in ve.inequalities_S(cfg, tb)), "regions": len(law["regions"]), **short(ev, ("c", "area", "over_X0", "limited_by", "margin_LMI_min")),
                     "W": w, "control": ve.control(law, law_of(R, law), Fv, ev["c_cert"], w), "simulation": simulate_certified(cfg, X, law_of(R, law), U_fun(law, w), ev["c_cert"]),
                     "QP": {"pairs": int(rs[:, 0].sum()), "without_QP": int(rs[:, 1].sum()), "failures": int(rs[:, 2:5].sum()), "max_dU_over_xi2": float(rs[:, 5].max())}}
                result[f"{s}|{nb}"] = e
                print(s, nb, e, flush=True)
    save("vertices_control2" + ("_full" if full else ""), result)


def t_qp(a):
    """Independent check with V and u from the QP (not the explicit law) on pairs (xi, f); returns (pairs, without QP, increases, outside S_c, out of bounds, worst decrease)."""
    cs, DW, c, R, X, F = a
    cfg, T, r = cs.cfg, cs.cfg.T, [0, 0, 0, 0, 0, -np.inf]
    for x, f in zip(X, F):
        q = cs.qp(x)
        if q is None or q[1] + x @ DW @ x > c:
            continue
        u = q[2] if R is None else float(np.clip(x @ R["a"], -cfg.cap, cfg.cap))
        y = float(f @ x)
        z = np.r_[x[1:T], u, x[T + 1:], y]
        p = cs.qp(z)
        r[0] += 1
        if p is None:
            r[1] += 1
            continue
        d = p[1] + z @ DW @ z - q[1] - x @ DW @ x
        r[2] += d > 1e-9
        r[3] += p[1] + z @ DW @ z > c + 1e-9
        r[4] += y > cfg.y_max + 1e-9 or y < cfg.y_inf - 1e-9
        r[5] = max(r[5], d / float(x @ x))
    return r


def control_qp(v, seed, q_e, mode, n=40000):
    """QP check of an order-3 vertex certificate."""
    from common import read
    cfg, res = ORDER3(q_e=q_e), read(f"vertices3_{mode}_v{v:g}_s{seed}_q{q_e}")
    cs, law = case(cfg, v, seed, use_hull=False)
    Fv, result = vertices_cert(cfg, predictor_set_of(cfg, v, seed)), {}
    with pool() as p:
        for nb in ("DeePC", "s1"):
            if res[nb].get("c", 0) <= 0:
                continue
            R, w, rng = None if nb == "DeePC" else net(cfg, v, seed, (), 1, use_hull=False), np.array(res[nb]["W"]), np.random.default_rng(99)
            X = samples(law, 2 * n, rng, 0.3)
            k = rng.integers(0, len(Fv), (len(X), 7))
            F = np.einsum("ij,ijk->ik", rng.dirichlet(np.full(7, 0.5), len(X)), Fv[k])
            ex = rng.uniform(size=len(X)) < 0.7
            F[ex] = Fv[k[ex, 0]]
            DW = w if w.ndim == 2 else np.diag(w)
            rs = np.array(p.map(t_qp, [(cs, DW, res[nb]["c_cert"], R, X[i:i + 500], F[i:i + 500]) for i in range(0, len(X), 500)]))
            result[nb] = {"pairs": int(rs[:, 0].sum()), "without_QP": int(rs[:, 1].sum()), "U_increases": int(rs[:, 2].sum()), "exits_of_S_c": int(rs[:, 3].sum()), "y_outside": int(rs[:, 4].sum()), "max_dU_over_xi2": float(rs[:, 5].max())}
            print(v, seed, nb, result[nb], flush=True)
    save(f"vertices3_qp_{mode}_v{v:g}_s{seed}_q{q_e}", result)


if __name__ == "__main__":
    a = sys.argv[1:] or ["all"]
    if a[0] == "exact2":
        exact(ORDER2(), (0.004, 0.02), C.REALIZATIONS)
    elif a[0] == "exact3":
        exact(ORDER3(), [float(x) for x in a[1].split(",")] if len(a) > 1 else (0.0025,), (401, 402, 403))
    elif a[0] == "areas2":
        areas2("--nets" in a)
    elif a[0] == "ceiling2":
        ceiling2(int(a[1]), [q for q in a[2:] if q != "full"] or ["DeePC", "sat"], "full" in a)
    elif a[0] == "ellipsoid2":
        ellipsoid2([float(x) for x in a[1].split(",")], C.REALIZATIONS)
    elif a[0] == "control2":
        control2([int(x) for x in a[1:] if x != "full"] or C.REALIZATIONS, "full" in a)
    elif a[0] == "qp3":
        control_qp(float(a[1]), int(a[2]), int(a[3]), a[4])
    elif a[0] == "one3":
        one3(float(a[1]), int(a[2]), int(a[3]), a[4] if len(a) > 4 else "lp")
    else:
        exact(ORDER2(), (0.004, 0.02), C.REALIZATIONS)
        areas2(True)
        for s_ in C.REALIZATIONS:
            ceiling2(s_, ["DeePC", "sat", "2x2", "4x4", "8x8"])
        for s_ in (401, 402, 403):
            one3(0.0025, s_, 768)
