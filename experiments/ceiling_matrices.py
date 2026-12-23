"""Noise ceilings of order 2 (Table I): the certificate at the ceiling of every realization, law and kind of W is repeated once and stored with its W (rule of
certdeepc.storage.proposals), so that it can be verified without repeating the design. The level c must be the one found in the search (memory_matrix.py ceiling2). Usage: python ceiling_matrices.py
"""
from common import C, ORDER2, np, pool, predictor_set_of, read, save
from certdeepc.deepc import explicit_law, mesh, prepare
from memory_matrix import measure, net2
from vertex_checks import vertices_cert

KINDS = [(k, q) for k in ("kappa", "diag", "full") for q in ("ellipsoid", "vertices")]


def ceilings(kind, set_kind):
    """{(realization, law): (noise level, c found in the search)}."""
    if set_kind == "vertices" and kind != "diag":
        d = {f"{s}|{nb}": x for s in C.REALIZATIONS for nb, x in read("vertices_ceiling2" + ("_full" if kind == "full" else "") + f"_s{s}").items() if nb in ("DeePC", "sat")}
    else:
        d = read(f"w1_ceiling2_{kind}_{set_kind}")
    return {tuple(k.split("|")): (x["v_max"], next(h[3] for h in x["history"] if h[0] == x["v_max"])) for k, x in d.items()}


if __name__ == "__main__":
    cfg, result, worst = ORDER2(), {}, 0.0
    with pool() as p:
        for kind, q in KINDS:
            for (s, nb), (v, c0) in ceilings(kind, q).items():
                cs, tb = prepare(cfg, v, int(s)), predictor_set_of(cfg, v, int(s))
                law = explicit_law(cs)
                e = measure(p, cfg, cs, law, tb, vertices_cert(cfg, tb), net2(cfg, int(s), nb), kind, q, mesh(law), None, **({"n": 60000, "key": f"ceiling2|{s}|{nb}|{v:.9g}"} if kind == "full" and q == "vertices" else {}))
                d = e["c"] / c0 - 1
                worst = max(worst, abs(d))
                result[f"{s}|{nb}|{kind}|{q}"] = {"v": v, "v_pct": 100 * v / cfg.y_max, "c_search": c0, **{k: e.get(k) for k in ("c", "c_cert", "area", "limited_by", "W", "kappa_prime", "discarded_radius_max")}}
                print(s, nb, kind, q, f"{100 * v / cfg.y_max:.3f} %  c {c0:.5f} -> {e['c']:.5f} ({d:+.1e})  area {e['area']:.4f}", flush=True)
    print("largest relative difference with the search:", f"{worst:.1e}")
    save("ceiling_matrices", result)
