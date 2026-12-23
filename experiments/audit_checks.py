"""Numbers of the paper checked from stored laws or short runs.
Usage: python audit_checks.py regions | orthants | rank | rho | volume
"""
import sys

from common import case, ORDER2, ORDER3, cache_key, experiments, save, np, noise
from certdeepc.data import lag, windows
from certdeepc.predictor_set import L_star

SEED2, SEED3 = (401, 402, 403, 404, 405), (401, 402, 403)


def regions():
    """Number of regions of the explicit DeePC law (= regions of V) per realization at 0.1 %."""
    result = {}
    for name, cfg, seeds, use_hull in (("order2", ORDER2(), SEED2, True), ("order3", ORDER3(), SEED3, False)):
        v = 0.001 * cfg.y_max
        for s in seeds:
            cs, law = case(cfg, v, s, use_hull=use_hull)
            result[f"{name}|{s}"] = {"v": v, "cache": cache_key(cfg, v, s, "" if use_hull else "_sc") + ".npz", "regions_V": len(law["regions"]), "rank_hankel": int(cs.rank)}
            print(name, s, result[f"{name}|{s}"], flush=True)
    for name in ("order2", "order3"):
        r = [d["regions_V"] for k, d in result.items() if k.startswith(name)]
        result[f"{name}|rank"] = [min(r), max(r)]
    save("gaps_regions", result)


def orthants():
    """Status of the 2^T LPs of L* (optimal = nonempty orthant) at the noise levels used in the paper."""
    result = {}
    for name, cfg, seeds, pcts in (("order2", ORDER2(), SEED2, (0.1, 0.5, 1.76, 3.52)), ("order3", ORDER3(), SEED3, (0.02, 0.05, 0.1, 0.15, 0.3))):
        U, Y = experiments(cfg)
        for pct in pcts:
            v = pct / 100 * cfg.y_max
            for s in seeds:
                X, y = windows(cfg, U, noise(Y, v, s))
                L, det = L_star(cfg, X, y, v)
                sat = [d["state"] for d in det.values()]
                result[f"{name}|{pct:g}|{s}"] = {"v": v, "no_empty": sat.count("optimal"), "empty": sat.count("empty"), "others": len(sat) - sat.count("optimal") - sat.count("empty"), "L": L}
                print(name, pct, s, result[f"{name}|{pct:g}|{s}"], flush=True)
    result["a_only_orthant_in_all"] = all(d["no_empty"] == 1 and d["others"] == 0 for d in result.values() if isinstance(d, dict))
    save("gaps_orthants", result)


def rank():
    """Bisection on v of the largest noise with lag(U, Y + noise, v) = T, per realization."""
    result = {}
    for name, cfg, seeds in (("order2", ORDER2(), SEED2), ("order3", ORDER3(), SEED3)):
        for q in (768, 192):
            U, Y = experiments(cfg, q)
            for s in seeds:
                ok = lambda v: lag(U, noise(Y, v, s), v) == cfg.T
                rej = [0.001 * 2 ** k for k in range(12)]
                mesh = {f"{100 * v / cfg.y_max:.4g}": bool(ok(v)) for v in rej}
                lo, hi = 0.0, None
                for v in rej:
                    if ok(v):
                        lo = v
                    else:
                        hi = v
                        break
                while hi is not None and hi - lo > 1e-4 * cfg.y_max:
                    md = 0.5 * (lo + hi)
                    lo, hi = (md, hi) if ok(md) else (lo, md)
                result[f"{name}|q{q}|{s}"] = {"q_e": q, "v_max": lo, "v_max_pct": 100 * lo / cfg.y_max, "mesh_pct": mesh}
                print(name, q, s, round(100 * lo / cfg.y_max, 3), flush=True)
        for q in (768, 192):
            r = [d["v_max_pct"] for k, d in result.items() if k.startswith(f"{name}|q{q}|")]
            result[f"{name}|q{q}|worst_pct"] = min(r)
    save("gaps_rank", result)


def rho():
    """Law sat(rho k xi) with k of the saturated linear law s1 (realization 404), diagonal W and ellipsoid: certified area and spectral radius of the unsaturated true loop."""
    cfg, s = ORDER2(), 404
    prepare_all([(cfg, cfg.v, s)], [(cfg, cfg.v, s, (), 1)])
    cs, law = case(cfg, cfg.v, s)
    tb, k, a0 = predictor_set_of(cfg, cfg.v, s), net(cfg, cfg.v, s, (), 1)["a"], area_X0(cfg)[0]
    A = cfg.SH.copy()
    A[cfg.IY] = cfg.f_true
    B = np.eye(cfg.D)[cfg.IU]
    result = {"realization": s, "k": k, "by_rho": {}}
    with pool() as p:
        for r in (0.3, 0.5, 0.7, 0.8, 0.85, 0.9, 1.0, 1.1, 1.2, 1.4, 1.6, 1.7, 1.8, 2.0, 2.2):
            R = {"layers": [], "w": np.zeros(0), "c": 0.0, "a": r * k}
            ev = evaluate(law, regions_of(R, law), Domain(cfg, tb["f"], tb["P"], cs=cs), p, mesh(law), cs, a0)
            result["by_rho"][f"{r:g}"] = {"radius_spectral_real": float(np.abs(np.linalg.eigvals(A + np.outer(B, r * k))).max()), "over_X0": ev.get("over_X0", 0.0), "W": ev["W"], "c": ev["c"], "limited_by": ev["limited_by"]}
            print(r, {q: x for q, x in result["by_rho"][f"{r:g}"].items() if q != "W"}, flush=True)
    cert = [float(r) for r, d in result["by_rho"].items() if d["over_X0"] > 0]
    result["rho_certified"] = [min(cert), max(cert)] if cert else None
    result["rho_diverges_from"] = min(float(r) for r, d in result["by_rho"].items() if d["radius_spectral_real"] > 1)
    radius = lambda r: float(np.abs(np.linalg.eigvals(A + np.outer(B, r * k))).max())
    lo, hi = 1.0, result["rho_diverges_from"]
    while hi - lo > 1e-4:
        md = 0.5 * (lo + hi)
        lo, hi = (lo, md) if radius(md) > 1 else (md, hi)
    result["rho_radius_spectral_1"] = hi
    save("gaps_rho", result)


def volume(n=2000000):
    """vol(polytope F) / vol(covering ellipsoid), order 3, by uniform sampling of the ellipsoid (seed 1)."""
    cfg, result = ORDER3(), {}
    U, Y = experiments(cfg)
    for pct in (0.04, 0.1):
        v = pct / 100 * cfg.y_max
        for s in SEED3:
            tb = predictor_set(cfg, U, noise(Y, v, s), v, cfg.f_true)
            L, A, b, sc = np.linalg.cholesky(tb["P"]), tb["A_des"], tb["b_des"], tb["scale"]
            rng, inside, tot = np.random.default_rng(1), 0, 0
            while tot < n and inside < 4000:
                z = rng.standard_normal((2000, cfg.D))
                z *= (rng.uniform(size=2000) ** (1 / cfg.D) / np.linalg.norm(z, axis=1))[:, None]
                d = z @ L.T
                inside += int(np.sum(np.all((d * sc) @ A.T <= b, axis=1)))
                tot += len(d)
            result[f"{pct:g}|{s}"] = {"v": v, "vol_polyhedron_over_ellipsoid": inside / tot, "samples": tot, "vertices": len(tb["V"])}
            print(pct, s, result[f"{pct:g}|{s}"], flush=True)
    for pct in (0.04, 0.1):
        r = [d["vol_polyhedron_over_ellipsoid"] for k, d in result.items() if k.startswith(f"{pct:g}|")]
        result[f"{pct:g}|rank"] = [min(r), max(r)]
    save("gaps_volume", result)


if __name__ == "__main__":
    from common import case, pool, prepare_all, net, predictor_set, predictor_set_of
    from certdeepc.deepc import area_X0, mesh
    from certdeepc.laws import regions_of
    from certdeepc.verification import Domain, evaluate
    {"regions": regions, "orthants": orthants, "rank": rank, "rho": rho, "volume": volume}[sys.argv[1]]()
