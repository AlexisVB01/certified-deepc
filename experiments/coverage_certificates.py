"""Stored certificates against the gaps of their explicit law: a gap is harmless if the certified level is below the minimum of U on the exposed facet
pieces (see certdeepc.coverage). Otherwise the law is completed (missing regions, their mirror images, and facets of X from Farkas certificates) and the
certificate is computed again with its stored W.
Usage: python coverage_certificates.py levels [2|3|m1|m2]       level of every certificate against its gaps
       python coverage_certificates.py ceiling2                order 2 at 3.52 % noise, on laws computed again (not stored)
       python coverage_certificates.py redo [v] [seed]          order 3: complete the affected laws and repeat their certificates
"""
import glob
import json
import os
import re
import sys
import time
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from common import C, ORDER2, ORDER3, case, net, np, pool, predictor_set_of, save
from certdeepc import vertices as ve
from certdeepc.coverage import facet_gaps, min_quadratic
from certdeepc.deepc import farkas_facet, prepare, weight
from certdeepc.laws import regions_of
from certdeepc.optim import row_norm
from certdeepc.storage import load_case
from certdeepc.verification import Domain, evaluate
from coverage_checks import config_of
from memory_matrix import window_fraction
from vertex_checks import safe_law, vertices_cert

R1, R2 = (os.path.join(C.ROOT, "results", d) for d in ("single_output", "two_outputs"))


def stored(f):
    """Contents of a result file."""
    with open(f, encoding="utf-8") as g:
        return json.load(g)


def certificates(which):
    """{law file name: [(label, certified level, W)]} of the stored certificates of order 2, order 3, m1 or m2 (two outputs)."""
    J = {}

    def add(law, label, e):
        if isinstance(e, dict) and (e.get("c") or 0) > 0:
            J.setdefault(law, []).append((label, e.get("c_cert") or 0.995 * e["c"], e.get("W")))
    if which == "2":
        for f in ("w1_table2", "w1_nets", "w1_online"):
            for k, e in stored(os.path.join(R1, f + ".json")).items():
                if k[:3].isdigit() and not k.endswith("|0.1409"):
                    add(f"o2_y-4_4_u1_q768_v0.004_s{k[:3]}", f + "|" + k, e)
    elif which == "3":
        for f in sorted(glob.glob(os.path.join(R1, "w1_table3_v*.json"))):
            v = re.search(r"_v([\d.]+)_", f)[1]
            for k, e in stored(f).items():
                add(f"o3_y-5_5_u1_q768_v{v}_s{k[:3]}_sc", "table3|" + k, e)
        for f in sorted(glob.glob(os.path.join(R1, "vertices3_*.json"))):
            v, s = re.search(r"_v([\d.]+)_s(\d+)_", f).groups()
            for k, e in stored(f).items():
                add(f"o3_y-5_5_u1_q768_v{v}_s{s}_sc", os.path.basename(f)[:-5] + "|" + k, e)
    elif which == "m1":
        for k, e in stored(os.path.join(R2, "m3_base.json")).items():
            if k[:3].isdigit():
                add(f"m1p2_N10_y4_4_v0.1_s{k[:3]}", "base|" + k, e)
        for f in ("m3_ceiling", "m3_ceiling_0.9"):
            for k, e in stored(os.path.join(R2, f + ".json")).items():
                v, s = k.split("|")[:2]
                for n in ("DeePC", "linear", "4x4"):
                    add(f"m1p2_N10_y4_4_v{float(v):g}_s{s}", f"{f}|{k}|{n}", e.get(n))
    else:
        for f in ("m6_base", "m6_ceiling_0.3_0.6_1.0", "m6_ceiling_1.1_1.2"):
            for k, e in stored(os.path.join(R2, f + ".json")).items():
                if not k.startswith("data"):
                    v, s = k.split("|")[:2]
                    add(f"m2p2_N10_v{float(v):g}_s{s}", f + "|" + k, e)
    return J


def gaps(law, p):
    """Exposed facet pieces of a law: list of (radius, region, facet, point, (V, x0, N, F, b))."""
    cfg = law["cfg"]
    Fx, bx = row_norm(np.vstack([law["hk"], cfg.F_box]), np.r_[law["dk"], cfg.b_box])
    regs = [row_norm(g["Fall"], g["ball"]) for g in law["regions"]]
    return [g for r in p.map(facet_gaps, [(i, regs, Fx, bx, (g["H"], g["h"], g["c"]), True) for i, g in enumerate(law["regions"])], chunksize=1) for g in r[2]]


def level(G, W):
    """Minimum of U = V + xi'W xi on the exposed pieces."""
    return min((min_quadratic((q[0] + W, *q[1:]), *r) for q, *r in (g["piece"] for g in G)), default=np.inf)


def complete(cs, law, p, iterations=6):
    """Law with the missing regions (and mirror images, V being even) and facets of X; returns (law, gaps left, regions added, facets added)."""
    regs, hk, dk = list(law["regions"]), law["hk"], law["dk"]
    n0, m0, known = len(regs), len(hk), {tuple(g["active"]) for g in regs}

    def facet(h, d):
        nonlocal hk, dk
        if not np.any((np.abs(hk - h).max(1) < 1e-6) & (np.abs(dk - d) < 1e-6)):
            hk, dk = np.vstack([hk, h]), np.r_[dk, d]

    def window(x):
        r = cs.qp(x)
        if r is None:
            f = farkas_facet(cs, x)
            if f is not None:
                facet(*f)
                facet(-f[0], f[1])
        elif r[0] not in known:
            known.add(r[0])
            g = cs.region(r[0], False)
            if g is not None:
                regs.append(g)
    for h, d in zip(law["hk"], law["dk"]):
        facet(-h, d)
    for g in list(regs):
        window(-g["center"])
    for _ in range(iterations):
        L, size = {**law, "regions": regs, "hk": hk, "dk": dk}, (len(regs), len(hk))
        G = gaps(L, p)
        for g in G:
            for t in (0, 3e-7, 1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 1e-3):
                window(np.array(g["x"]) + t * regs[g["region"]]["Fall"][g["facet"]])
        for g in list(regs):
            window(-g["center"])
        if (len(regs), len(hk)) == size:
            break
    return L, G, len(regs) - n0, len(hk) - m0


def load(name):
    """(case, law) of a stored law."""
    f = next(q for d in (("single_output", "results"), ("two_outputs", "results"), ("two_outputs", "zenodo")) for q in [os.path.join(C.ROOT, d[1], "laws", d[0], name + ".npz")] if os.path.exists(q))
    cfg, build = config_of(name)
    return load_case(f, cfg, build)[:2]


def levels(which):
    """Certified level and level of the gaps for every stored certificate."""
    result = {}
    with pool() as p:
        for name, L in certificates(which).items():
            law = load(name)[1]
            G = gaps(law, p)
            result[name] = [{"certificate": k, "c_cert": c, "U_min_gaps": level(G, weight(law["cfg"], W))} for k, c, W in L]
            a = [r for r in result[name] if r["c_cert"] >= r["U_min_gaps"]]
            print(name, len(G), "gaps,", len(L), "certificates,", len(a), "reach a gap", flush=True)
    return result


def ceiling2(v=0.14092648163485166):
    """Order 2 at the highest noise level: DeePC, saturated linear law and networks (full W, vertices) against the gaps of the law of each realization."""
    result, ref = {}, {**stored(os.path.join(R1, "vertices_control2_full.json")), **{k: e for k, e in stored(os.path.join(R1, "w1_nets.json")).items() if k.endswith("|0.1409")}}
    with pool() as p:
        for s in C.REALIZATIONS:
            law = safe_law(prepare(ORDER2(), v, s))
            G = gaps(law, p)
            result[str(s)] = [{"certificate": k, "c_cert": 0.995 * e["c"], "U_min_gaps": level(G, weight(law["cfg"], e["W"]))} for k, e in ref.items() if k.startswith(str(s)) and e["c"] > 0]
            print(s, len(law["regions"]), "regions,", len(G), "gaps,", len(result[str(s)]), "certificates,", sum(q["c_cert"] >= q["U_min_gaps"] for q in result[str(s)]), "reach a gap", flush=True)
    return result


def redo(v0=None, s0=None):
    """Order 3: certificates that reach a gap, computed again on the completed law with the same W."""
    out, cfg = [], ORDER3()
    with pool() as p:
        for name, L in certificates("3").items():
            v, s = float(re.search(r"_v([\d.]+)_", name)[1]), int(re.search(r"_s(\d+)", name)[1])
            if (v0 and v != v0) or (s0 and s != s0):
                continue
            cs, law = case(cfg, v, s, use_hull=False)
            G = gaps(law, p)
            L = [x for x in L if x[1] >= level(G, weight(cfg, x[2]))]
            if not L:
                continue
            new, G, nr, nf = complete(cs, law, p)
            tb, done = predictor_set_of(cfg, v, s), {}
            Fv = vertices_cert(cfg, tb)
            for k, c, W in L:
                q = k.split("|")
                nb, vert = (q[2], q[4] == "vertices") if q[0] == "table3" else (q[1], True)
                key = (nb, vert, np.round(weight(cfg, W), 10).tobytes())
                if key not in done:
                    t0, R = time.time(), None if nb == "DeePC" else net(cfg, v, s, (), 1, use_hull=False)
                    rg = regions_of(R, new)
                    e = ve.evaluate(new, rg, ve.domain(cfg, tb["f"], cs, W), Fv, p) if vert else evaluate(new, rg, Domain(cfg, tb["f"], tb["P"], W, cs=cs), p, margins=False)
                    cc = e.get("c_cert", 0.0)
                    done[key] = {"c_cert_new": cc, "limited_by": e["limited_by"], "U_min_gaps_left": level(G, weight(cfg, W)), "window_fraction_old": window_fraction(law, c, W, 30000), "window_fraction_new": window_fraction(new, cc, W, 30000) if cc else 0.0, "time_s": round(time.time() - t0, 1)}
                out.append({"law": name, "certificate": k, "c_cert_old": c, "regions_added": nr, "facets_added": nf, "gaps_left": len(G), **done[key]})
                print(name, k, {a: b for a, b in out[-1].items() if a not in ("law", "certificate")}, flush=True)
    return out


if __name__ == "__main__":
    if sys.argv[1] == "levels":
        for q in sys.argv[2:] or ["2", "3", "m1", "m2"]:
            save("coverage_levels_" + q, levels(q))
    elif sys.argv[1] == "ceiling2":
        save("coverage_levels_2_ceiling", ceiling2())
    else:
        save("coverage_redo", redo(*(f(x) for f, x in zip((float, int), sys.argv[2:]))))
