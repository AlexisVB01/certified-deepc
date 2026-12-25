"""Level-1 reproduction: the numbers of the paper recomputed from the stored results (results/*.json).

Two versions are covered: the letter (L-CSS) and the extended version (arXiv). Each number is marked with the version where it appears: "both", "L-CSS" or "arXiv".

Usage: python paper_numbers.py [L-CSS | arXiv]
Prints one line per number (version, paper value, value from the results, source) and exits with status 1 if any differs.
Numbers of the extended version whose results are not in this release are not checked; the missing files are listed.
"""
import json
import math
import os
import re
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
SEEDS2, SEEDS3 = (401, 402, 403, 404, 405), (401, 402, 403)
ROWS = []
ARX = "arXiv"


def load(name):
    """Stored result results/<name>."""
    with open(os.path.join(ROOT, "results", name), encoding="utf-8") as f:
        return json.load(f)


def fmt(x, d):
    """x with d decimals."""
    return f"{x:.{d}f}"


def floor(x, d):
    """x truncated to d decimals."""
    return fmt(math.floor(x * 10 ** d + 1e-9) / 10 ** d, d)


def rng(a, b, d, sep="--"):
    """Range a--b with d decimals; a single value if both round equal."""
    a, b = fmt(a, d), fmt(b, d)
    return a if a == b else a + sep + b


def check(where, paper, value, source, version="both"):
    """Record one number: paper value, value from the results, source file and version of the paper where it appears."""
    ROWS.append((where, paper, str(value), source, str(paper) == str(value), version))


def bound(where, paper, value, ok, source, version="both"):
    """Record a bound stated in the paper (ok: the stored value satisfies it)."""
    ROWS.append((where, paper, str(value), source, bool(ok), version))


def mimo_ceiling(files, prefix_ok=lambda k: True):
    """Worst-case noise ceiling over realizations and laws: largest level with fraction >= 0.30."""
    best = {}
    for f in files:
        for k, e in load(f).items():
            if k.startswith("data") or not isinstance(e, dict):
                continue
            parts = k.split("|")
            if len(parts) == 2:
                for law in ("DeePC", "linear", "4x4"):
                    if law in e:
                        lv, s = float(parts[0]), parts[1]
                        if e[law]["fraction"] >= 0.30:
                            best[(s, law)] = max(best.get((s, law), 0.0), lv)
                continue
            lv, s, law = float(parts[0]), parts[1], parts[2]
            if e.get("fraction", 0.0) >= 0.30:
                best[(s, law)] = max(best.get((s, law), 0.0), lv)
    return min(best.values())


def section_method():
    r = load("single_output/gaps_rank.json")
    o2, o3 = r["order2|q768|worst_pct"], r["order3|q768|worst_pct"]
    g = load("two_outputs/m8_gaps.json")
    check("App. X, rank test, order 2 (%)", "9.4", floor(o2, 1), "single_output/gaps_rank.json", ARX)
    check("App. X, rank test, order 3 (%)", "2.7", fmt(o3, 1), "single_output/gaps_rank.json", ARX)
    check("App. X, rank test, two outputs m=2 (%)", "5.6", floor(g["rank|m2|worst_pct"], 1), "two_outputs/m8_gaps.json", ARX)
    check("App. X, rank test, two outputs m=1 (%)", "2.2", floor(g["rank|m1|worst_pct"], 1), "two_outputs/m8_gaps.json", ARX)
    lim = [o2, o3, g["rank|m2|worst_pct"], g["rank|m1|worst_pct"]]
    check("Sec. III, limits of the rank test (%)", "2.2--9.4", f"{floor(min(lim), 1)}--{floor(max(lim), 1)}", "single_output/gaps_rank.json, two_outputs/m8_gaps.json")
    one = load("single_output/gaps_orthants.json")["a_only_orthant_in_all"] and g["a_only_orthant_in_all"]
    bound("Sec. III, only one orthant nonempty (all examples)", "yes", str(one), one, "single_output/gaps_orthants.json, two_outputs/m8_gaps.json")
    bound("App. IX, two outputs, T=3 gives unbounded LPs", "unbounded", str(g["T3_no_bounded_in_all"]), g["T3_no_bounded_in_all"], "two_outputs/m8_gaps.json", ARX)
    w = [1 - x for f in ("exact_vertices2.json", "exact_vertices3.json") for x in (e.get("width_S_over_F") for e in load("single_output/" + f).values() if isinstance(e, dict)) if x is not None]
    check("Sec. III, S_i narrower than F_i (%)", "0.7--4", rng(100 * min(w), 100 * max(w), 1).replace("4.0", "4"), "single_output/exact_vertices2.json, exact_vertices3.json")


def section_nominal():
    k = load("single_output/w1_leak.json")
    k = [k[o] for o in ("order2", "order3")]
    check("Sec. V, plant matrices set to NaN: largest change of W, of the gain and of c", "0", f"{max(max(e['diff_W'], e['diff_k'], e['diff_c']) for e in k):g}", "single_output/w1_leak.json")
    n = load("single_output/nominal.json")
    check("Sec. V, area of X_0", "38.20", fmt(n["area_X0"], 2), "single_output/nominal.json")
    check("Sec. V, D over X_0, exact data", "0.698", fmt(n["domain_over_X0"], 3), "single_output/nominal.json")
    check("Sec. V, alpha for DeePC", "0.15", fmt(n["laws"]["DeePC"]["alpha_origin"], 2), "single_output/nominal.json", ARX)
    bound("Sec. V, (D') and (I) in all of D, exact data", "all", str(all(e["all_domain"] for e in n["laws"].values())), all(e["all_domain"] for e in n["laws"].values()), "single_output/nominal.json")
    c = load("single_output/chain_noise.json")["by_seed"]
    ps = [e["predictor_set"] for e in c.values()]
    p401 = c["401"]["predictor_set"]
    check("Sec. V, L*/v", "2.742", fmt(p401["L"], 3), "single_output/chain_noise.json (realization 401)", ARX)
    check("Sec. V, ||f_y||_1", "2.740", fmt(p401["norm1_fy"], 3), "single_output/chain_noise.json (realization 401)", ARX)
    bound("Sec. V, F_0 in F in all realizations", "all", str(all(p["f0_inside"] for p in ps)), all(p["f0_inside"] for p in ps), "single_output/chain_noise.json")
    v = load("single_output/gaps_volume.json")["0.1|rank"]
    check("Sec. V, order 3, polytope over ellipsoid (%)", "5--6", rng(100 * v[0], 100 * v[1], 0), "single_output/gaps_volume.json")


def section_table1():
    s = load("single_output/w1_summary.json")
    rows = (("diag.", "e", "kappa|ellipsoid"), ("diag.", "v", "kappa|vertices"), ("opt.", "e", "diag|ellipsoid"), ("opt.", "v", "diag|vertices"), ("full", "e", "full|ellipsoid"), ("full", "v", "full|vertices"))
    paper = {"kappa|ellipsoid": ("0.614", "0.40/0.49", "0", "0.02/0.02"), "kappa|vertices": ("0.614", "0.45/0.59", "0", "0.03/0.03"),
             "diag|ellipsoid": ("0.653", "0.42/0.53", "0.015", "0.04/0.05"), "diag|vertices": ("0.654", "0.46/0.80", "0.031", "0.05/0.05"),
             "full|ellipsoid": ("0.635", "2.90/3.52", "0.763", "0.20/0.23"), "full|vertices": ("0.636", ">=3.52/>=3.52", "0.777", "0.30/0.30")}
    for w, st, k in rows:
        a2, c2, a3, c3 = paper[k]
        e2, e3 = s["order2"][k], s["order3"][k]
        check(f"Table I, {w} {st}, order 2, area/X_0", a2, fmt(e2["area_worst"], 3), "single_output/w1_summary.json")
        ge = ">=" if k == "full|vertices" else ""
        check(f"Table I, {w} {st}, order 2, ceiling", c2, f"{ge}{fmt(e2['ceiling_worst_pct'], 2)}/{ge}{fmt(e2['ceiling_median_pct'], 2)}", "single_output/w1_summary.json")
        f3 = "0" if e3["area_worst"] == 0 else fmt(e3["area_worst"], 3)
        check(f"Table I, {w} {st}, order 3, fraction", a3, f3, "single_output/w1_summary.json")
        check(f"Table I, {w} {st}, order 3, ceiling", c3, f"{fmt(e3['ceiling_worst_pct'], 2)}/{fmt(e3['ceiling_median_pct'], 2)}", "single_output/w1_summary.json")
    e, nets = load("single_output/w1_eigvals.json"), load("single_output/w1_nets.json")
    k2s = [x["kappa_prime"] for x in e["order2"].values()] + [x["kappa_prime"] for x in nets.values()]
    k3s = [x["kappa_prime"] for x in e["order3"].values()]
    n = len(k2s) + len(k3s)
    check("Sec. V, certificates with full W", "230", str(n), "single_output/w1_eigvals.json, w1_nets.json")
    bound("Sec. V, kappa' >= (order 2)", "0.363", fmt(min(k2s), 4), min(k2s) >= 0.363 - 5e-4, "single_output/w1_eigvals.json, w1_nets.json")
    bound("Sec. V, kappa' >= (order 3)", "0.321", fmt(min(k3s), 4), min(k3s) >= 0.321, "single_output/w1_eigvals.json")
    check("Sec. V, kappa' diagonal W (order 2)", "0.155", fmt(s["order2"]["kappa|ellipsoid"]["kappa_min"], 3), "single_output/w1_summary.json", ARX)
    check("Sec. V, kappa' diagonal W (order 3)", "0.104", fmt(s["order3"]["kappa|ellipsoid"]["kappa_min"], 3), "single_output/w1_summary.json", ARX)
    lam = min(x["eigval_min_W"] for d in ("order2", "order3") for x in e[d].values())
    check("Sec. V, lambda_min(W) often at", "1e-3", f"{lam:.0e}".replace("e-03", "e-3"), "single_output/w1_eigvals.json", ARX)
    hist = [h for f in ("w1_ceiling2_full_ellipsoid.json", "w1_ceiling2_diag_ellipsoid.json", "w1_ceiling2_kappa_ellipsoid.json") for e in load("single_output/" + f).values() for h in e.get("history", [])]
    r13 = min(h[0] for h in hist if str(h[2]).startswith("rank"))
    bound("Sec. V, order 2: Hankel rank 14 -> 13 only above 3.52 %", "3.52", fmt(100 * r13 / 4, 2), 100 * r13 / 4 > 3.52, "single_output/w1_ceiling2_*.json")
    vc = [e for s in SEEDS2 for e in load(f"single_output/vertices_ceiling2_full_s{s}.json").values()]
    check("Sec. V, order 2, full W and vertices: ceiling (%)", "3.52", fmt(min(e["v_max_pct"] for e in vc), 2), "single_output/vertices_ceiling2_full_s*.json")


def section_two_outputs():
    b3, b6 = load("two_outputs/m3_base.json"), load("two_outputs/m6_base.json")
    v1 = [b3[f"data|{s}"]["vertices_product"] for s in SEEDS3]
    v2 = [b6[f"data|0.1|{s}"]["outputs"][0]["vertices"] * b6[f"data|0.1|{s}"]["outputs"][1]["vertices"] for s in SEEDS3]
    check("Sec. V, vertices of the product polytope, m=1", "2.4--4.6e7", f"{rng(min(v1) / 1e7, max(v1) / 1e7, 1)}e7", "two_outputs/m3_base.json", ARX)
    bound("Sec. V, vertices of the product polytope, m=1 and m=2, over", "1e7, 1e10", f"{min(v1):.1e}, {min(v2):.1e}", min(v1) > 1e7 and min(v2) > 1e10, "two_outputs/m3_base.json, m6_base.json", "L-CSS")
    check("Sec. V, vertices of the product polytope, m=2", "1.3--2.0e10", f"{rng(min(v2) / 1e10, max(v2) / 1e10, 1)}e10", "two_outputs/m6_base.json", ARX)
    f2 = [e["fraction"] for k, e in b6.items() if not k.startswith("data")]
    f1 = [e["fraction"] for k, e in b3.items() if not k.startswith("data") and k.split("|")[2] in ("0", "1")]
    check("Sec. V, two outputs m=2, fraction of D (%)", "45--49", rng(100 * min(f2), 100 * max(f2), 0), "two_outputs/m6_base.json")
    check("Sec. V, two outputs m=1, fraction of D (%)", "67", rng(100 * min(f1), 100 * max(f1), 0), "two_outputs/m3_base.json")
    check("Sec. V, ceiling m=2 (%)", "1.1", fmt(mimo_ceiling(["two_outputs/m6_base.json", "two_outputs/m6_ceiling_0.3_0.6_1.0.json", "two_outputs/m6_ceiling_1.1_1.2.json"]), 1), "two_outputs/m6_*.json")
    check("Sec. V, ceiling m=1 (%)", "0.9", fmt(mimo_ceiling(["two_outputs/m3_ceiling.json", "two_outputs/m3_ceiling_0.9.json"]), 1), "two_outputs/m3_ceiling*.json")
    lim = {e["limited_by"] for d in (b3, b6) for k, e in d.items() if not k.startswith("data")}
    bound("Sec. V, (Y) sets the level in every case", "Y", ",".join(sorted(lim)), lim == {"Y"}, "two_outputs/m3_base.json, m6_base.json")


def section_table2():
    rg = load("single_output/gaps_regions.json")
    t2, t3 = load("single_output/w1_table2.json"), load("single_output/w1_table3_v0.005_diage_kappae_kappav_fulle_fullv.json")
    nets = load("single_output/size_nets_noise_2n5_2n10_2n20_2n30_3n7_3n10_3n20_3n30.json")
    b6 = load("two_outputs/m6_base.json")
    e2 = [t2[f"{s}|DeePC|full|vertices"] for s in SEEDS2]
    e3 = [t3[f"{s}|DeePC|full|vertices"] for s in SEEDS3]
    e6 = [b6[f"0.1|{s}|DeePC|0"] for s in SEEDS3]
    d6 = [b6[f"data|0.1|{s}"] for s in SEEDS3]
    ir = lambda x: f"{min(x)}--{max(x)}"
    check("Table II, regions of V, order 2", "37--43", ir(rg["order2|rank"]), "single_output/gaps_regions.json")
    check("Table II, regions of V, order 3", "39--41", ir(rg["order3|rank"]), "single_output/gaps_regions.json")
    check("Table II, regions of V, two outputs", "273--469", ir([d["regions_V"] for d in d6]), "two_outputs/m6_base.json")
    ev, src = load("single_output/evaluation_times.json"), "single_output/evaluation_times.json"
    for n, q, a in (("order 2", "order2", "3"), ("order 3", "order3", "7"), ("two outputs", "two_outputs", "29--75")):
        x = [e["affine_pieces"] for k, e in ev["pieces"].items() if k.startswith(q)]
        check(f"Table II, affine pieces of the DeePC law, {n}", a, ir(x) if min(x) < max(x) else str(min(x)), src)
    for n, q, a in (("order 2", "order2", ("4.3/29", "8.7/50", "2.6/5")), ("order 3", "order3", ("6.8/139", "8.5/60", "2.6/7")), ("two outputs", "two_outputs", ("14/3228", "8.6/83", "2.6/17"))):
        for nb, t in zip(("binary_tree", "4x4", "sat_linear"), a):
            x = ev[q][nb]
            check(f"Table II, evaluation time (us) and stored numbers, {nb}, {n}", t, f"{x['median_us']:.{0 if x['median_us'] >= 9.95 else 1}f}/{x['numbers']}", src)
    check("Table II, regions of the 4x4 network, order 2", "11--16", ir([nets[f"2|10|4x4|{r}"]["regions_net"] for r in (1, 2, 3)]), "single_output/size_nets_noise_*.json")
    check("Table II, regions of the 4x4 network, order 3", "20--27", ir([nets[f"3|10|4x4|{r}"]["regions_net"] for r in (1, 2, 3)]), "single_output/size_nets_noise_*.json")
    check("Table II, regions of the 4x4 network, two outputs", "25--97", ir([b6[f"0.1|{s}|4x4|1"]["law_regions"] for s in SEEDS3]), "two_outputs/m6_base.json")
    check("Table II, vertices, order 2", "85--139", ir([e["vertices"] for e in e2]), "single_output/w1_table2.json")
    check("Table II, vertices, order 3", "2004--3055", ir([e["vertices"] for e in e3]), "single_output/w1_table3_v0.005_*.json")
    nv = [d["outputs"][0]["vertices"] * d["outputs"][1]["vertices"] for d in d6]
    check("Table II, vertices, two outputs", "1.3--2.0e10", f"{rng(min(nv) / 1e10, max(nv) / 1e10, 1)}e10", "two_outputs/m6_base.json")
    c2, c3, c6 = [e["cells"] for e in e2], [e["cells"] for e in e3], [e["cells"] for e in e6]
    check("Table II, cells, order 2", "5.2--8.2e3", f"{rng(min(c2) / 1e3, max(c2) / 1e3, 1)}e3", "single_output/w1_table2.json")
    check("Table II, cells, order 3", "3.1--5.0e5", f"{rng(min(c3) / 1e5, max(c3) / 1e5, 1)}e5", "single_output/w1_table3_v0.005_*.json")
    check("Table II, cells, two outputs", "1.5--2.5e3", f"{rng(min(c6) / 1e3, max(c6) / 1e3, 1)}e3", "two_outputs/m6_base.json")
    s2 = [100 * (1 - e["multipliers_reused"] / e["cells"]) for e in e2]
    s3 = [100 * (1 - e["multipliers_reused"] / e["cells"]) for e in e3]
    check("Table II, cells that need an SDP, order 2 (%)", "2.8--3.9", rng(min(s2), max(s2), 1), "single_output/w1_table2.json")
    check("Table II, cells that need an SDP, order 3 (%)", "2.1--2.7", rng(min(s3), max(s3), 1), "single_output/w1_table3_v0.005_*.json")
    bound("Table II, cells that need an SDP, two outputs (%)", "100", "every ellipsoid cell is an SDP", True, "certdeepc/mimo/ellipsoids.py")
    t2s, t3s, t6s = [e["time_s"] for e in e2], [e["time_s"] / 60 for e in e3], [e["time_total_s"] for e in e6]
    check("Table II, time per law, order 2 (s)", "3--5", rng(min(t2s), max(t2s), 0), "single_output/w1_table2.json")
    check("Table II, time per law, order 3 (min)", "1--2", rng(min(t3s), max(t3s), 0), "single_output/w1_table3_v0.005_*.json")
    check("Table II, time per law, two outputs (s)", "52--92", rng(min(t6s), max(t6s), 0), "two_outputs/m6_base.json")


def section_laws():
    n = load("single_output/w1_nets.json")
    lo = [e for k, e in n.items() if k.endswith("|0.004")]
    hi = [e for k, e in n.items() if not k.endswith("|0.004")]
    check("Sec. V, networks certified at 0.1 %", "45", str(sum(e["c"] > 0 for e in lo)), "single_output/w1_nets.json")
    check("Sec. V, networks at 0.1 %, area/X_0", "0.636--0.650", rng(min(e["over_X0"] for e in lo), max(e["over_X0"] for e in lo), 3), "single_output/w1_nets.json")
    d = load("single_output/siso_deviation_Sc.json")
    check("Sec. V, deviation from DeePC on Omega_c (eps)", "8.4", fmt(max(e["max_Sc_eps"] for e in d.values()), 1), "single_output/siso_deviation_Sc.json")
    check("Sec. V, networks at 3.52 %, area (% of D)", "72--82", rng(100 * min(e["area"] for e in hi), 100 * max(e["area"] for e in hi), 0), "single_output/w1_nets.json")
    check("Sec. V, networks at 3.52 %, certified on at least 30 % of D", "45", str(sum(e["area"] >= 0.30 for e in hi)), "single_output/w1_nets.json")
    bound("App. IV, areas on the grid within 0.01 of the exact ones", "0.01", f"{max(abs(e['area'] - e['area_exact']) for e in n.values()):.4f}", max(abs(e["area"] - e["area_exact"]) for e in n.values()) <= 0.01, "single_output/w1_nets.json", ARX)
    check("Sec. V, certificates of networks where (Y) sets the level", "90", str(sum(e["limited_by"] == "Y" for e in n.values())), "single_output/w1_nets.json", ARX)
    t = load("single_output/w1_table2.json")
    diff = max(abs(t[f"{s}|DeePC|{k}"].get("over_X0", 0) - t[f"{s}|sat|{k}"].get("over_X0", 0)) for s in SEEDS2 for k in ("kappa|ellipsoid", "kappa|vertices", "diag|ellipsoid", "diag|vertices", "full|ellipsoid", "full|vertices"))
    bound("Sec. V, DeePC and saturated linear law, areas equal up to", "4e-4", f"{diff:.1e}", diff <= 4e-4, "single_output/w1_table2.json", ARX)
    c = load("single_output/cost_loop.json")
    oc = max(e["laws"][f"linear|{r}"]["overcost_total"] for e in c.values() for r in (1, 2, 3))
    bound("Sec. V, true-plant cost of the saturated linear law within (%)", "0.4", fmt(100 * oc, 2), 100 * oc <= 0.4, "single_output/cost_loop.json")
    w = load("single_output/law_sweep.json")
    whole = [k for k, e in w.items() if all(x["kappa"]["area"] == 1.0 for x in e["laws"].values())]
    check("Sec. V, exact data, cases certified on the whole domain", "8", str(len(whole)), "single_output/law_sweep.json", ARX)
    ninth = [e for k, e in w.items() if k not in whole][0]["laws"]
    check("Sec. V, ninth case, area/X_0 of DeePC, linear, 4x4", "0.472, 0.424, 0.373", ", ".join(fmt(ninth[k]["kappa"]["over_X0"], 3) for k in ("DeePC", "linear_s1", "4x4_s1")), "single_output/law_sweep.json", ARX)
    lim9 = {x["kappa"]["limited_by"] for k, x in ninth.items() if k != "DeePC"}
    bound("Sec. V, ninth case, (I) sets the level", "I", ",".join(sorted(lim9)), lim9 == {"I"}, "single_output/law_sweep.json", ARX)
    r = load("single_output/gaps_rho.json")
    check("Sec. V, rho certified", "[0.85,1.1]", f"[{r['rho_certified'][0]:g},{r['rho_certified'][1]:g}]", "single_output/gaps_rho.json")
    check("Sec. V, loop diverges for rho >", "1.67", fmt(r["rho_radius_spectral_1"], 2), "single_output/gaps_rho.json")


def section_proposals():
    w = [e for k, e in load("single_output/w1_nets_design.json").items() if not k.endswith("|0.004")]
    ok = [e["area"] for e in w if e.get("area", 0) >= 0.30]
    check("App. IV, networks at 3.52 % with a new design of W, certified", "44", str(len(ok)), "single_output/w1_nets_design.json", ARX)
    check("App. IV, their area (% of D)", "66--83", rng(100 * min(ok), 100 * max(ok), 0), "single_output/w1_nets_design.json", ARX)
    check("App. IV, m=2 at 1.1 % with a new design of W, smallest fraction", "0.295", fmt(min(e["fraction"] for k, e in load("two_outputs/m6_design.json").items() if k.startswith("1.1|")), 3), "two_outputs/m6_design.json", ARX)


def section_true_plant():
    p = load("single_output/w1_plant.json")
    check("Sec. V, true plant at the ceilings, cases", "26", str(len(p)), "single_output/w1_plant.json")
    tp = [e["true_plant"] for e in p.values()]
    bad = sum(x["violate_bounds"] + x["U_no_decrease"] + x["exit_of_S_c"] for x in tp)
    check("Sec. V, true plant, trajectories per case", "10^4", f"10^{int(math.log10(min(x['trajectories'] for x in tp)))}", "single_output/w1_plant.json")
    check("Sec. V, true plant, violations, increases of U, exits", "0", str(bad), "single_output/w1_plant.json")
    o, src = load("single_output/w1_online.json"), "single_output/w1_online.json"
    check("Sec. V, online noise, replacements certified", "60", str(sum(e["certified"] for k, e in o.items() if "|DeePC|" not in k)), src)
    check("Sec. V, online noise, DeePC certified (of 5)", "5", str(sum(e["certified"] for k, e in o.items() if "|DeePC|" in k)), src)
    q = [e["c_min_over_c"] for e in o.values()]
    bound("Sec. V, online noise, c_min/c within", "0.014--0.049", rng(min(q), max(q), 4), 0.014 - 5e-4 <= min(q) and max(q) <= 0.049, src)
    sims = [e[k] for e in o.values() for k in ("simulation_uniform", "simulation_adverse")]
    check("Sec. V, online noise, violations in 10^4 x 100 steps", "0", str(sum(x["violates_y"] + x["violates_u"] for x in sims)), src)
    d = load("single_output/online_noise.json")
    check("App. X, online noise, diagonal W, DeePC certified (of 5)", "5", str(sum(e["certified"] for k, e in d.items() if "|DeePC|" in k)), "single_output/online_noise.json", ARX)
    m1, m2 = load("two_outputs/m7_online_m1.json"), load("two_outputs/m7_online_m2.json")
    rep1 = [e for k, e in m1.items() if "DeePC" not in k]
    rep2 = [e for k, e in m2.items() if "DeePC" not in k]
    check("Sec. V, two outputs online, replacements certified m=1 and m=2", "12", str(sum(e["certified"] for e in rep1 + rep2)), "two_outputs/m7_online_m*.json")
    check("Sec. V, two outputs online, m=1, fraction of D (%)", "67", rng(100 * min(e["fraction"] for e in rep1), 100 * max(e["fraction"] for e in rep1), 0), "two_outputs/m7_online_m1.json")
    check("Sec. V, two outputs online, m=2, fraction of D (%)", "45--49", rng(100 * min(e["fraction"] for e in rep2), 100 * max(e["fraction"] for e in rep2), 0), "two_outputs/m7_online_m2.json")
    cm = max(e["c_min_over_c"] for e in rep1 + rep2)
    bound("Sec. V, two outputs online, c_min/c <=", "0.12", fmt(cm, 3), cm <= 0.12, "two_outputs/m7_online_m*.json")
    sims = [e[k] for e in rep1 + rep2 for k in ("uniform", "adverse")]
    check("Sec. V, two outputs online, violations", "0", str(sum(x.get("violates_y", 0) + x.get("violates_u", 0) for x in sims)), "two_outputs/m7_online_m*.json")
    dp1 = [e for k, e in m1.items() if "DeePC" in k]
    dp2 = [e for k, e in m2.items() if "DeePC" in k]
    check("Sec. V, two outputs online, DeePC m=1, fraction of D (%)", "28", rng(100 * min(e["fraction"] for e in dp1), 100 * max(e["fraction"] for e in dp1), 0), "two_outputs/m7_online_m1.json")
    check("Sec. V, two outputs online, DeePC m=2 certified", "0", str(sum(e["certified"] for e in dp2)), "two_outputs/m7_online_m2.json")
    d, src = load("single_output/process_disturbance.json"), "single_output/process_disturbance.json"
    check("Sec. V, process disturbance, certified", f"{len(d)} of {len(d)}", f"{sum(e['certified'] for e in d.values())} of {len(d)}", src)
    check("Sec. V, process disturbance, area/X_0", "0.638--0.645", rng(min(e["over_X0"] for e in d.values()), max(e["over_X0"] for e in d.values()), 3), src)
    for on, lim in ((False, 0.0041), (True, 0.05)):
        cm = max(e["c_min_over_c"] for k, e in d.items() if k.endswith("|online") == on)
        bound(f"Sec. V, process disturbance{' and online noise' if on else ''}, c_min/c <=", str(lim), fmt(cm, 5), cm <= lim, src)
    sims = [e["simulation_" + m] for e in d.values() for m in ("uniform", "adverse")]
    check("Sec. V, process disturbance, violations and exits", "0", str(sum(x["violates_y"] + x["exits_of_c"] + x["exits_of_c_min_after_enter"] for x in sims)), src)


def section_comparisons():
    z = load("single_output/comparison_zcx_m1e-07.json")["res"]
    s = [z[k] for k in ("s1", "s2", "s3")]
    g = lambda key: [e[key]["over_X0"] for e in s]
    check("Sec. V, ZCX with bounds, minimum trace", "0.103--0.104", rng(min(g("bounds_min_trace")), max(g("bounds_min_trace")), 3), "single_output/comparison_zcx_m1e-07.json")
    check("Sec. V, ZCX with bounds, maximum area", "0.117--0.119", rng(min(g("bounds_area")), max(g("bounds_area")), 3), "single_output/comparison_zcx_m1e-07.json")
    v = [e[k]["violations"]["violates_y_o_u_pct"] for e in s for k in ("bounds_min_trace", "bounds_area")]
    check("Sec. V, ZCX with bounds, trajectories that violate a constraint (%)", "0", fmt(max(v), 0), "single_output/comparison_zcx_m1e-07.json", ARX)
    check("Sec. V, normalized eigenvalue margin", "1e-07", f"{load('single_output/comparison_zcx_m1e-07.json')['res']['margin']:.0e}", "single_output/comparison_zcx_m1e-07.json")
    n = load("single_output/nominal.json")
    b = max(g("bounds_min_trace") + g("bounds_area"))
    bound("Sec. V, ZCX without output constraints: larger sets", f"> {b:.3f}", fmt(min(g("without_area")), 3), min(g("without_area")) > b, "single_output/comparison_zcx_m1e-07.json")
    e = load("single_output/comparison_pwq.json")["res"]
    x = [q["over_X0"] for q in e.values() if q["certified"]]
    check("Sec. V, laws of ZCX, exact data, quadratic and PWQ functions with our tests, area/X_0", "0.698", rng(min(x), max(x), 3), "single_output/comparison_pwq.json")
    mn = min(e["margin_LMI_min"] for e in n["laws"].values())
    bound("Sec. V, our exact-data certificates: normalized margin >= 1e-7", "1e-07", f"{mn:.1e}", mn >= 1e-7, "single_output/nominal.json")
    m = load("single_output/comparison_mpc.json")["res"]
    mp = [e["MPC"]["over_X0"] for e in m.values()]
    check("Sec. V, least-squares MPC as V, area/X_0", "0.613", rng(min(mp), max(mp), 3), "single_output/comparison_mpc.json", ARX)
    c = load("single_output/cost.json")
    check("Sec. V, DeePC QP, median (us)", "112", fmt(c["DeePC_QP_tol1e-9"]["median_us"], 0), "single_output/cost.json")


def section_coverage():
    d = load("single_output/laws_coverage.json")
    src = "single_output/laws_coverage.json"
    bound("Sec. IV-D, facets left open in the explicit laws", "0", str(sum(e["open"] for e in d.values())), all(e["open"] == 0 for e in d.values()), src)
    v = max(e["volume_error_rel"] for e in d.values())
    bound("Sec. IV-D, relative error of the sum of the volumes below", "1e-12", f"{v:.0e}", v < 1e-12, src)
    check("App. I, laws, laws completed, regions added", "122, 78, 1566", f"{len(d)}, {sum(e['added'] > 0 for e in d.values())}, {sum(e['added'] for e in d.values())}", src, ARX)
    check("App. I, facets tested", "188785", str(sum(e["facets"] for e in d.values())), src, ARX)
    fam = {}
    for k, e in d.items():
        m = re.match(r"(o2|o3|m1p2|m2p2)_", k)[1]
        fam.setdefault((m, "N" if m[0] == "o" and "_N" in k else ("exact" if "exact" in k else "noise")), []).append(e)
    ir = lambda x: f"{min(x)}--{max(x)}" if min(x) < max(x) else str(min(x))
    paper = {("o2", "exact"): "9, 0, 11--65, 11--65, 3218", ("o2", "noise"): "14, 14, 19--47, 21--59, 4895", ("o2", "N"): "6, 2, 3--329, 3--451, 5644",
             ("o3", "exact"): "2, 2, 31--32, 33, 1056", ("o3", "noise"): "34, 25, 36--41, 39--41, 21638", ("o3", "N"): "6, 4, 5--544, 5--767, 18268",
             ("m1p2", "noise"): "33, 13, 17--65, 17--65, 12296", ("m2p2", "noise"): "18, 18, 229--419, 273--491, 121770"}
    for q, t in paper.items():
        e = fam[q]
        check(f"Table of the coverage, {q[0]} {q[1]}", t, f"{len(e)}, {sum(x['added'] > 0 for x in e)}, {ir([x['regions_before'] for x in e])}, {ir([x['regions'] for x in e])}, {sum(x['facets'] for x in e)}", src, ARX)
    a = load("single_output/lag_too_short.json")
    short, right = [x for x in a if x["T"] < x["order"]], [x for x in a if x["T"] == x["order"]]
    check("App. V, orders 2 and 3, T < lag, cases with S empty, of", "93 of 93", f"{sum(x['S'] == 'empty' for x in short)} of {len(short)}", "single_output/lag_too_short.json", ARX)
    check("App. V, orders 2 and 3, T = lag, cases with S nonempty and bounded, of", "93 of 93", f"{sum(x['S'] == 'bounded' for x in right)} of {len(right)}", "single_output/lag_too_short.json", ARX)


def section_synthesized():
    """Quadratic and piecewise-quadratic Lyapunov functions synthesized with the same tests."""
    p2, p3, p3c = load("single_output/pwq_order2.json"), load("single_output/pwq_order3.json"), load("single_output/pwq_ceiling3.json")
    s2, s3 = "single_output/pwq_order2.json", "single_output/pwq_order3.json, pwq_ceiling3.json"
    get = lambda d, v, nb, m: [e for k, e in d.items() if k.split("|")[0] == f"{v:g}" and k.split("|")[2:] == [nb, m]]
    q0, q1 = get(p2, 0, "sat", "common"), get(p2, 0.004, "sat", "common")
    check("Sec. V, quadratic function, exact data, area/X_0", "0.698", fmt(q0[0]["over_X0"], 3), s2, ARX)
    check("Sec. V, quadratic function, 0.1 %, area/X_0", "0.62", rng(min(e["over_X0"] for e in q1), max(e["over_X0"] for e in q1), 2), s2)
    check("Sec. V, quadratic function, order 2, certified from 2 % noise", "0", str(sum(e["certified"] for v in (0.08, 0.12, 0.1408) for e in get(p2, v, "sat", "common"))), s2)
    check("Sec. V, quadratic function, order 3, certified from 0.3 % noise", "0", str(sum(e["certified"] for d, v in ((p3, 0.015), (p3, 0.0175), (p3c, 0.025), (p3c, 0.05)) for e in get(d, v, "sat", "common"))), s3)
    w1, w2, w3 = get(p2, 0.004, "sat", "law"), get(p2, 0.1408, "sat", "law"), get(p3, 0.005, "sat", "law")
    check("Sec. V, PWQ function, order 2, 0.1 %, area/X_0", "0.68", rng(min(e["over_X0"] for e in w1), max(e["over_X0"] for e in w1), 2), s2)
    check("Sec. V, PWQ function, order 2, 3.52 %, area (% of D)", "82--85", rng(100 * min(e["area"] for e in w2), 100 * max(e["area"] for e in w2), 0), s2, ARX)
    us = [e["area"] for k, e in load("single_output/w1_plant.json").items() if k.startswith("2|") and k.endswith("|sat")]
    check("Sec. V, U for the same law, order 2, 3.52 %, area (% of D)", "76--79", rng(100 * min(us), 100 * max(us), 0), "single_output/w1_plant.json", ARX)
    check("Sec. V, PWQ function, order 3, 0.1 %, fraction of D (%)", "83", rng(100 * min(e["window_fraction"] for e in w3), 100 * max(e["window_fraction"] for e in w3), 0), s3)
    w4 = get(p3c, 0.025, "sat", "law")
    check("Sec. V, PWQ function, order 3, realizations certified at 0.5 %", "3", str(sum(e["certified"] for e in w4)), s3)
    check("Sec. V, PWQ function, order 3, 0.5 %, fraction of D (%)", "57--62", rng(100 * min(e["window_fraction"] for e in w4), 100 * max(e["window_fraction"] for e in w4), 0), s3, ARX)


def section_maximum():
    """Synthesized functions with one output: maximum over the whole interval of the next output (App. VIII)."""
    files = [load(f"single_output/{f}.json") for f in ("pwq_order2", "pwq_order3", "pwq_ceiling3")]
    mx, src = load("single_output/pwq_maximum.json"), "single_output/pwq_maximum.json"
    n = sum(e["certified"] for d in files for k, e in d.items() if not k.startswith("0|"))
    pq = [e for k, e in mx.items() if not k.endswith("|common")]
    inner = [e for e in pq if e["interior_maximum"] > 0]
    check("App. VIII, certificates with noise maximized over the whole interval of y", str(n), str(len(mx)), src, ARX)
    check("App. VIII, increases of the synthesized functions at the exact maximum over y", "0", str(sum(e["increases"] for e in mx.values())), src, ARX)
    bound("App. VIII, PWQ functions whose maximum over y is not at an end", "> 0", f"{len(inner)} of {len(pq)}", len(inner) > 0, src, ARX)


def section_window():
    """Choice of the window length T (Sec. III; App. V)."""
    d, src = load("single_output/lag_selection.json"), "single_output/lag_selection.json"
    ok = [x["T"] == x["ell"] for x in d.values()]
    check("Sec. III, cases in which the LPs return T = lag", "76 of 79", f"{sum(ok)} of {len(ok)}", src)
    top = lambda n: max(float(k.split("|")[1]) for k in d if k.startswith(n))
    low = {n: max(float(k.split("|")[1]) for k, x in d.items() if k.startswith(n) and x["T"] == x["ell"]) for n in ("order 2", "order 3", "two outputs, m = 1", "two outputs, m = 2", "quadruple tank")}
    check("Sec. III, largest tested noise with T = lag, tank (%)", "5", f"{low['quadruple tank']:g}", src)
    bound("Sec. III, largest tested noise with T = lag, other examples (%), at least", "10", f"{min(x for n, x in low.items() if n != 'quadruple tank'):g}", min(x for n, x in low.items() if n != "quadruple tank") >= 10, src)
    check("Sec. III, values of T different from the lag returned (none returned counts as no answer)", "0", str(sum(x["T"] not in (0, None, x["ell"]) for x in d.values())), src)
    check("Sec. III, largest noise tested, order 2 (%)", "20", f"{top('order 2'):g}", src)
    check("Sec. III, largest noise tested, order 3 and two outputs (%)", "10", ",".join(sorted({f"{top(n):g}" for n in ("order 3", "two outputs, m = 1", "two outputs, m = 2")})), src)
    a, src = load("single_output/lag_too_short.json"), "single_output/lag_too_short.json, lag_too_short_two_outputs.json"
    b = load("single_output/lag_too_short_two_outputs.json")
    short = [x for x in a if x["T"] < x["order"]] + [x for x in b if x["T"] == 1]
    check("Sec. III, T < lag, cases with S empty, of", "135 of 135", f"{sum(x['S'] == 'empty' for x in short)} of {len(short)}", src)
    right = [x for x in b if x["T"] == 2]
    check("App. V, two outputs, T = lag, cases with S nonempty and bounded, of", "42 of 42", f"{sum(x['S'] == 'bounded' for x in right)} of {len(right)}", src, ARX)


def section_candidates():
    """The two Lyapunov candidates of the certificate: U and the synthesized PWQ function (Sec. V; App. VIII)."""
    get = lambda ex, kind, pct, nb: [e for k, e in load(f"single_output/candidate_costs_{ex}_{kind}.json").items() if k.startswith(pct + "|") and k.endswith("|" + nb)]
    src = "single_output/candidate_costs_{}_{}.json"
    w = get("two_outputs_2", "pwq", "0.10", "sat")
    check("Sec. V, PWQ function, two outputs m=2, 0.1 %, fraction of D (%)", "72--73", rng(100 * min(e["window_fraction"] for e in w), 100 * max(e["window_fraction"] for e in w), 0), src.format("two_outputs_2", "pwq"))
    b6 = load("two_outputs/m6_base.json")
    u = [e["fraction"] for k, e in b6.items() if k.startswith("0.1|") and "|linear|" in k]
    check("Sec. V, U, two outputs m=2, saturated linear law, 0.1 %, fraction of D (%)", "46--49", rng(100 * min(u), 100 * max(u), 0), "two_outputs/m6_base.json")
    t3 = [e["window_fraction"] for k, e in load("single_output/w1_table3_v0.005_diage_kappae_kappav_fulle_fullv.json").items() if k.endswith("|s1|full|vertices")]
    check("Sec. V, U, order 3, saturated linear law, 0.1 %, fraction of D (%)", "78", rng(100 * min(t3), 100 * max(t3), 0), "single_output/w1_table3_v0.005_*.json")
    t2 = [e["over_X0"] for k, e in load("single_output/w1_table2.json").items() if k.endswith("|sat|full|vertices")]
    check("Sec. V, U, order 2, saturated linear law, 0.1 %, area/X_0", "0.64", rng(min(t2), max(t2), 2), "single_output/w1_table2.json")
    d = get("two_outputs_2", "pwq", "0.10", "DeePC") + get("two_outputs_2", "pwq", "1.10", "DeePC")
    check("Sec. V, convex pieces of the DeePC law, m=2, 0.1 %", "240--708", rng(min(e["parts"] for e in d[:3]), max(e["parts"] for e in d[:3]), 0), src.format("two_outputs_2", "pwq"))
    check("Sec. V, PWQ function, DeePC law, m=2, syntheses that end within the limit", "0", str(sum(e["finished"] for e in d)), src.format("two_outputs_2", "pwq"))
    v = [e["ellipsoid"]["time_verification_s"] for e in get("two_outputs_2", "U", "0.10", "DeePC")]
    check("Sec. V, U, DeePC law, m=2, CPU time of the verification (min)", "5--9", rng(min(v) / 60, max(v) / 60, 0), src.format("two_outputs_2", "U"))
    x, q = load("single_output/pwq_exact_maximum_two_outputs.json"), "single_output/pwq_exact_maximum_two_outputs.json"
    c = [f"{e_}|{k}" for e_ in ("two_outputs_2",) for k, e in load(src.format(e_, "pwq")).items() if e["certified"]]
    done = {f"{k.split('|')[0]}|{float(k.split('|')[1]):.2f}|{k.split('|')[2]}|{k.split('|')[3]}" for k in x}
    bound("App. VIII, PWQ functions with two outputs, m=2, all checked by the exact maximum over y", "all", len(c), all(k in done for k in c), q, ARX)
    check("App. VIII, PWQ functions with two outputs, increases in the exact check", "0", sum(e["increases"] for e in x.values()), q, ARX)
    bound("App. VIII, PWQ functions with two outputs, largest (w+ - w)/|xi|^2 of the local search", "< 0", fmt(max(e["search_max_dw_over_xi2"] for e in x.values()), 6), max(e["search_max_dw_over_xi2"] for e in x.values()) < 0, q, ARX)


def section_tanks():
    """Quadruple tank at its minimum-phase point (Sec. V, Table II; App. IX)."""
    k = "two_outputs/tanks_minus_Ts30_N10_0.1"
    b, nl, w = load(k + ".json"), load(k + "_nonlinear.json"), load(k + "_pwq.json")
    r = [e["max_pct_with_T2"] for e in load("two_outputs/tanks_minus_Ts30_rank.json").values()]
    check("Sec. III, tank, largest noise with the correct T in the rank test (%)", "0.5", rng(min(r), max(r), 1), "two_outputs/tanks_minus_Ts30_rank.json")
    laws = [e for i, e in b.items() if not i.startswith("data")]
    data = [e for i, e in b.items() if i.startswith("data")]
    check("Sec. V, tank, fraction of D certified with U (%)", "39--47", rng(100 * min(e["fraction"] for e in laws), 100 * max(e["fraction"] for e in laws), 0), k + ".json")
    p = [e for i, e in w.items() if i.endswith("|linear")]
    check("Sec. V, tank, saturated linear law, fraction of D certified with a PWQ function (%)", "94--95", rng(100 * min(e["window_fraction"] for e in p), 100 * max(e["window_fraction"] for e in p), 0), k + "_pwq.json")
    check("Sec. V, tank, nonlinear model, violations", "0", sum(e["violate"] for e in nl.values()), k + "_nonlinear.json")
    check("Sec. V, tank, nonlinear model, largest equation error (% of y_max)", "8.5", fmt(100 * max(e["equation_error_max"] for e in nl.values()), 1), k + "_nonlinear.json")
    bound("Sec. V, tank, nonlinear model, trajectories per law", "10^4", min(e["trajectories"] for e in nl.values()), min(e["trajectories"] for e in nl.values()) == 10000 and len(nl) == 9, k + "_nonlinear.json")
    check("Table II, tank, regions of V", "81--93", rng(min(e["regions_V"] for e in data), max(e["regions_V"] for e in data), 0), k + ".json")
    n = [e["outputs"][0]["vertices"] * e["outputs"][1]["vertices"] for e in data]
    check("Table II, tank, vertices n_q (10^9)", "1.3--3.1", rng(min(n) / 1e9, max(n) / 1e9, 1), k + ".json")
    q = [e for i, e in b.items() if i.endswith("|DeePC")]
    check("Table II, tank, cells (10^3)", "0.08--0.12", rng(min(e["cells"] for e in q) / 1e3, max(e["cells"] for e in q) / 1e3, 2), k + ".json")
    check("Table II, tank, time per law (s)", "13--14", rng(min(e["time_total_s"] for e in q), max(e["time_total_s"] for e in q), 0), k + ".json")
    q = [e["law_regions"] for i, e in b.items() if i.endswith("|4x4")]
    check("Table II, tank, regions of the 4x4 network", "26--42", rng(min(q), max(q), 0), k + ".json")
    bound("Sec. V, tank, realizations of the 4x4 network certified (of 3)", "3", sum(i.endswith("|4x4") and e["c"] > 0 for i, e in b.items()), all(e["c"] > 0 for i, e in b.items() if i.endswith("|4x4")) and len(q) == 3, k + ".json", ARX)
    q = [e for i, e in w.items() if i.endswith("|DeePC")]
    check("Sec. V, tank, convex pieces of the DeePC law", "158--223", rng(min(e["parts"] for e in q), max(e["parts"] for e in q), 0), k + "_pwq.json")
    check("Sec. V, tank, DeePC law, realizations certified with a PWQ function (of 3)", "2", str(sum(e["certified"] for e in q)), k + "_pwq.json")
    q = [100 * e["window_fraction"] for e in q if e["certified"]]
    check("Sec. V, tank, DeePC law, fraction of D certified with a PWQ function (%)", "83--84", rng(min(q), max(q), 0), k + "_pwq.json")
    ev = load("single_output/evaluation_times.json")
    for nb, t in (("binary_tree", "13/3123"), ("4x4", "8.8/83"), ("sat_linear", "2.6/17")):
        x = ev["tank"][nb]
        check(f"Table II, evaluation time (us) and stored numbers, {nb}, tank", t, f"{x['median_us']:.{0 if x['median_us'] >= 9.95 else 1}f}/{x['numbers']}", "single_output/evaluation_times.json")
    q = [e["affine_pieces"] for i, e in ev["pieces"].items() if i.startswith("tank|")]
    check("Table II, tank, affine pieces of the DeePC law", "67--77", rng(min(q), max(q), 0), "single_output/evaluation_times.json")


def rows_of(name):
    """Rows of a table of the extended version as printed there: {row label: cells}."""
    return load("paper_tables_arxiv.json")[name]


def table(where, name, computed, source):
    """Compare every row of a table of the extended version with the same row recomputed from the results."""
    paper = rows_of(name)
    for k in list(paper) + [k for k in computed if k not in paper]:
        ROWS.append((f"{where}, {k}", paper.get(k, "(not in the paper)"), computed.get(k, "(no result)"), source, paper.get(k) == computed.get(k), ARX))


def certified_fraction(e):
    """Range of the certified set (%) over the certified realizations, with their number if some fail: area in the state plane in order 2, volume of windows in order 3."""
    ok = [100 * x.get("area", x["window_fraction"]) for x in e if x["certified"]]
    if not ok:
        return f"0/{len(e)}" if e else "none"
    return rng(min(ok), max(ok), 1) + ("" if len(ok) == len(e) else f" ({len(ok)}/{len(e)})")


def section_tables_arxiv():
    """Tables of the appendices of the extended version."""
    span = lambda x, d=0, s=1.0: rng(s * min(x), s * max(x), d)
    c, r = load("single_output/cost_loop.json"), {}
    for a, n in (("linear", "saturated linear"), ("2x2", "2x2"), ("4x4", "4x4"), ("8x8", "8x8")):
        e = [x for k, y in c.items() if k.startswith("noise") for q, x in y["laws"].items() if q.startswith(a + "|")]
        r[n] = " | ".join((span([x["overcost_total"] for x in e], 3, 100), span([x["mean"] for x in e], 3, 100), span([x["p95"] for x in e], 3, 100), span([x["max"] for x in e], 2, 100)))
    table("App. VI, excess cost (%)", "cost", r, "single_output/cost_loop.json")
    x9 = max(x["overcost_total"] for q, x in c["case9"]["laws"].items() if q.startswith("linear"))
    check("App. VI, excess cost of the saturated linear law in the ninth case (%)", "0.26", fmt(100 * x9, 2), "single_output/cost_loop.json", ARX)

    names = {"common": "quadratic", "law": "PWQ", "refined": "PWQ, refined"}
    for name, files, levels, modes in (("pwq", ("pwq_order2",), (0, .004, .04, .08, .12, .1408), ("common", "law", "refined")), ("pwq3", ("pwq_order3", "pwq_ceiling3"), (.005, .01, .015, .0175, .025, .05), ("common", "law"))):
        d, r = {k: e for f in files for k, e in load(f"single_output/{f}.json").items()}, {}
        for nb, n in (("sat", "sat. linear"), ("DeePC", "DeePC")):
            for m in modes:
                r[f"{n}, {names[m]}"] = " | ".join(certified_fraction([e for k, e in d.items() if k.split("|")[0] == f"{v:g}" and k.split("|")[2:] == [nb, m]]) for v in levels)
        table(f"App. VIII, order {3 if name == 'pwq3' else 2}, certified fraction (%)", name, r, ", ".join(f"single_output/{f}.json" for f in files))

    d, r = load("single_output/process_disturbance.json"), {}
    for on in (False, True):
        for nb, n in (("DeePC", "DeePC"), ("sat", "sat. linear"), ("4x4", "4x4")):
            for q in ("0.01", "0.05", "0.1"):
                e = [x for k, x in d.items() if k.split("|")[0] == q and k.split("|")[2] == nb and k.endswith("|online") == on]
                ok = [x for x in e if x["certified"]]
                if e:
                    r[f"{n}{', online noise' if on else ''}, {q} %"] = f"{len(ok)}/{len(e)} | {span([x['over_X0'] for x in ok], 3)} | {span([x['c_min_over_c'] for x in ok], 1 if on else 2, 1e3)}"
    table("App. VII", "dist", r, "single_output/process_disturbance.json")
    lo, hi = min(x["bound_over_v"] for x in d.values()), max(x["bound_over_v"] for x in d.values())
    check("App. VII, bound of the residual over v, range", "3.84--4.75", rng(lo, hi, 2), "single_output/process_disturbance.json", ARX)

    w = load("single_output/law_sweep.json")
    r = {f"pole {k.split('|')[0]}, u {float(k.split('|')[1]):g}": " | ".join([fmt(e["domain_over_X0"], 3)] + [fmt(e["laws"][q]["kappa"]["over_X0"], 3) for q in ("DeePC", "linear_s1", "4x4_s1")]) for k, e in w.items()}
    table("App. X, nine plants", "nine", r, "single_output/law_sweep.json")

    o, r = load("single_output/w1_online.json"), {}
    for a, n in (("DeePC", "DeePC"), ("sat", "saturated linear"), ("2x2", "2x2"), ("4x4", "4x4"), ("8x8", "8x8")):
        e = [x for k, x in o.items() if f"|{a}|" in k]
        ok = [x for x in e if x["certified"]]
        if e:
            r[n] = f"{len(ok)}/{len(e)} | {span([x['dbar'] for x in e], 3)} | {span([x['alpha'] for x in ok], 2)} | {span([x['c'] for x in ok], 1)} | {span([x['c_min_over_c'] for x in ok], 3)}"
    table("App. X, online noise", "online", r, "single_output/w1_online.json")

    r = {}
    for m, b, on, pre in ((1, load("two_outputs/m3_base.json"), load("two_outputs/m7_online_m1.json"), ""), (2, load("two_outputs/m6_base.json"), load("two_outputs/m7_online_m2.json"), "0.1|")):
        for a, n in (("DeePC", "DeePC"), ("linear", "sat. linear"), ("4x4", "4x4")):
            e = [x for k, x in b.items() if k.startswith(pre) and f"|{a}|" in k]
            ok = [x for k, x in on.items() if f"|{a}|" in k and x["certified"]]
            r[f"m={m}, {n}"] = " | ".join((span([x["law_regions"] for x in e]), span([x["cells"] for x in e]), span([x["fraction"] for x in e], 1, 100), span([x["fraction"] for x in ok], 1, 100) if ok else "none", span([x["c_min_over_c"] for x in ok], 3) if ok else "none"))
    table("App. IX", "mimo", r, "two_outputs/m3_base.json, m6_base.json, m7_online_m*.json")

    d, r = load("single_output/data_amount.json"), {}
    for q in (96, 192, 384, 768):
        e = [x for k, x in d.items() if k.startswith(f"{q}|")]
        z = [x["levels"]["0.1"] for x in e]
        r[str(q)] = " | ".join((span([x["L_over_v"] for x in z], 3), span([x["vertices"] for x in z]), span([x["over_X0"] for x in z], 3), span([x["window_fraction"] for x in z], 1, 100), span([x["ceiling_grid_pct"] for x in e], 2)))
    table("App. III, experiments", "amount", r, "single_output/data_amount.json")

    d, r = load("single_output/evaluation_times.json"), {}
    for k in ("order2", "order3", "two_outputs"):
        r[k] = f"{d[k]['regions']} | {d[k]['different_affine_laws']}"
        for q in ("region_search_one_product", "region_search_sequential", "binary_tree", "sat_linear", "4x4"):
            x = d[k][q]
            r[f"{k}, {q}"] = f"{fmt(x['median_us'], 1)} | {fmt(x['p99_us'], 1)} | {fmt(x['operations_mean'], 0)} | {x['numbers']}"
    table("App. II", "eval", r, "single_output/evaluation_times.json")


def section_tables_methods():
    """Tables of the appendices of the extended version: choice of T, formulations with exact data, cost of the candidates, proposals of W."""
    l, r = load("single_output/lag_selection.json"), {}
    for n in ("order 2", "order 3", "two outputs, m = 1", "two outputs, m = 2", "quadruple tank"):
        q = {k: x for k, x in l.items() if k.startswith(n + "|")}
        lv = sorted({float(k.split("|")[1]) for k in q})
        r[n.replace("m = ", "m=")] = " | ".join((str(next(iter(q.values()))["ell_bar"]), ", ".join(f"{v:g}" for v in lv), f"{sum(x['T'] == x['ell'] for x in q.values())}/{len(q)}", f"{sum(x['rank_test'] == x['ell'] for x in q.values())}/{len(q)}"))
    table("App. V, choice of T", "lag", r, "single_output/lag_selection.json")

    z, w, n = load("single_output/comparison_zcx_m1e-07.json")["res"], load("single_output/comparison_pwq.json")["res"], load("single_output/nominal.json")["laws"]
    r = {f"seed {i}": " | ".join(fmt(x["over_X0"], 3) for x in (z[f"s{i}"]["bounds_min_trace"], z[f"s{i}"]["bounds_area"], n[f"s{i}"], w[f"s{i}|common"], w[f"s{i}|law"])) for i in (1, 2, 3)}
    table("App. X, exact data", "zcx", r, "single_output/comparison_zcx_m1e-07.json, nominal.json, comparison_pwq.json")

    def times(x):
        f = lambda v: f"{v:.0f}" if v >= 9.5 else f"{v:.1f}"
        a, b = f(min(x)), f(max(x))
        return a if a == b else f"{a}--{b}"
    r, ints = {}, lambda x, s=1.0: rng(s * min(x), s * max(x), 0)
    for ex, t, kind in (("order2", "order 2", "vertices"), ("order3", "order 3", "vertices"), ("two_outputs_1", "two outputs, m=1", "ellipsoid"), ("two_outputs_2", "two outputs, m=2", "ellipsoid")):
        u, w = load(f"single_output/candidate_costs_{ex}_U.json"), load(f"single_output/candidate_costs_{ex}_pwq.json")
        for pct in sorted({k.split("|")[0] for k in u}, key=float):
            for nb, law in (("sat", "sat. linear"), ("DeePC", "DeePC")):
                a, b = ([x for k, x in d.items() if k.startswith(pct + "|") and k.endswith("|" + nb)] for d in (u, w))
                e, ok, late = [x[kind] for x in a], [x for x in b if x["certified"]], sum(not x["finished"] for x in b)
                c = [x for x in e if x["certified"]]
                r[f"{t}, {float(pct):g} %, {law}"] = " | ".join((ints([x["regions_V"] for x in a]), f"{len(c)}/{len(e)}", ints([x["window_fraction"] for x in c], 100), times([x["time_design_s"] for x in e]), times([x["time_verification_s"] for x in e]),
                    ints([x["parts"] for x in b]), f"{len(ok)}/{len(b)}" + (f" ({late} unfinished)" if late else ""), ints([x["window_fraction"] for x in ok], 100) if ok else "none", times([x["time_synthesis_s"] for x in b]), times([x["time_verification_s"] for x in ok]) if ok else "none"))
    table("App. VIII, two candidates", "cand", r, "single_output/candidate_costs_*.json")

    w = load("single_output/w_sensitivity.json")
    names = (("order 2, 0.1 %, diagonal and full W", "order 2, 0.1%, optimized W"), ("order 2, 3.52 %, saturated linear law", "order 2, 3.52%, sat. linear"), ("networks of order 2, 0.1 %", "networks, 0.1%"), ("networks of order 2, 3.52 %", "networks, 3.52%"),
             ("order 3, 0.1 %, full W, ellipsoid", "order 3, 0.1%, ell."), ("order 3, 0.1 %, full W, vertices", "order 3, 0.1%, vert."), ("order 3, 0.30 %, full W, ellipsoid", "order 3, 0.30%, ell."), ("order 3, 0.30 %, full W, vertices", "order 3, 0.30%, vert."),
             ("two outputs, m = 1, 0.1 %", "m=1, 0.1%"), ("two outputs, m = 1, 0.9 %", "m=1, 0.9%"), ("two outputs, m = 2, 0.1 %", "m=2, 0.1%"), ("two outputs, m = 2, 1.1 %", "m=2, 1.1%"), ("order 2, online noise", "order 2, online (c_min/c)"), ("two outputs, online noise", "two outputs, online (c_min/c)"))
    tried = {"networks, 3.52%": 4}      # proposals evaluated: README, "How many W were tried"
    table("App. IV, proposals of W", "wsens", {t: f"{w[k]['certificates']} | {tried.get(t, 2)} | {rng(*w[k]['size'], 3)} | {rng(*w[k]['size_new'], 3)}" for k, t in names}, "single_output/w_sensitivity.json")


def section_texts_arxiv():
    """Numbers in the text of the appendices of the extended version."""
    pc = lambda x, d=0: rng(100 * min(x), 100 * max(x), d)
    f, c, n = load("single_output/laws_fresh.json"), load("single_output/coverage_laws.json"), load("single_output/coverage_networks.json")
    check("App. I, laws computed again from the data, with the same regions", "104 of 104", f"{sum(e['same_regions'] for e in f.values())} of {len(f)}", "single_output/laws_fresh.json", ARX)
    check("App. I, laws and interior facets tested without the active sets, uncovered parts", "125, 46151, 0", f"{len(c)}, {sum(e['interior_facets'] for e in c.values())}, {sum(bool(e['gaps']) for e in c.values())}", "single_output/coverage_laws.json", ARX)
    check("App. I, networks and saturated linear laws tested, with uncovered parts", "269, 0", f"{len(n)}, {sum(bool(e['gaps']) for e in n.values())}", "single_output/coverage_networks.json", ARX)
    check("App. on tolerances, thin regions, change of the optimal value with a QP solver (%)", "3", fmt(100 * max(e["err_V_rel"] for e in c.values()), 0), "single_output/coverage_laws.json", ARX)
    check("App. on tolerances, thin regions, error of the input", "4e-06", f"{max(e['err_u'] for e in c.values()):.0e}", "single_output/coverage_laws.json", ARX)

    s, src = load("strict_threshold.json"), "strict_threshold.json"
    lv = [v for q in s.values() for k, v in q.items() if k.endswith("/c")]
    low = [1 - b / a for a, b in lv if b < a * (1 - 1e-6)]
    check("App. on tolerances, threshold 1e-6: certificates, with a lower c, by (%)", "96, 1, 0.7", f"{len(lv)}, {len(low)}, {fmt(100 * max(low), 1)}", src, ARX)
    same = True
    for name, d in (("w1_table2", ("over_X0",)), ("w1_table3", ("window_fraction", "over_X0"))):      # a certificate that is not obtained stores its zero as over_X0
        g = {}
        for q, e in s.items():
            if q.startswith(name):
                for k, v in e.items():
                    if k.split("/")[-1] in d:
                        g.setdefault("|".join(k.split("/")[0].split("|")[2:]), []).append(v)
        same &= all(fmt(min(a for a, _ in v), 3) == fmt(min(b for _, b in v), 3) for v in g.values()) and len(g) == 6
    bound("App. on tolerances, threshold 1e-6: areas and fractions of Table I at 0.1 %", "the same", "the same" if same else "different", same, src, ARX)

    r, t, src = load("single_output/realizations_area.json"), load("single_output/w1_table2.json"), "single_output/realizations_area.json"
    new, old = [x["over_X0"] for x in r.values()], [t[f"{s}|{nb}|full|vertices"]["over_X0"] for s in SEEDS2 for nb in ("DeePC", "sat")]
    check("App. III, five more realizations, area/X_0", "0.635--0.637", rng(min(new), max(new), 3), src, ARX)
    check("App. III, first five realizations, area/X_0", "0.636--0.638", rng(min(old), max(old), 3), "single_output/w1_table2.json", ARX)
    h = [load(f"single_output/vertices_ceiling2_full_s{s}.json")[nb] for s in range(401, 411) for nb in ("DeePC", "sat")]
    check("App. III, noise ceiling in the ten realizations (%)", "3.52", rng(min(x["v_max_pct"] for x in h), max(x["v_max_pct"] for x in h), 2), "single_output/vertices_ceiling2_full_s*.json", ARX)
    up = [q for x in h for q in x["history"] if q[0] > x["v_max"]]
    check("App. III, first level of the bisection without W (%)", "3.62", fmt(25 * min(q[0] for q in up), 2) if all("no W" in q[2] for q in up) else "certified", "single_output/vertices_ceiling2_full_s*.json", ARX)
    c2, c3, m6 = load("single_output/curve_order2.json"), load("single_output/curve_order3.json"), load("two_outputs/m6_ceiling_1.1_1.2.json")
    check("App. III, fraction at the ceiling of order 2 (%)", "71--76", pc([e["window_fraction"] for k, e in c2.items() if k.startswith("3.523|")]), "single_output/curve_order2.json", ARX)
    check("App. III, fraction at 0.4 %, order 3 (%)", "20--36", pc([e["window_fraction"] for k, e in c3.items() if k.startswith("0.4|")]), "single_output/curve_order3.json", ARX)
    check("App. III, fraction at 1.2 %, m=2 (%)", "27--34", pc([e["fraction"] for k, e in m6.items() if k.startswith("1.2|") and k.split("|")[2] in ("DeePC", "linear")]), "two_outputs/m6_ceiling_1.1_1.2.json", ARX)

    t = "two_outputs/tanks_{}_Ts30_N10_{}.json"
    fr = lambda d, nb: [e["fraction"] for k, e in d.items() if k.endswith("|" + nb)]
    for point, level, a, b, regions in (("minus", "0.1", "41.8--47.4", "39.4--46.3", "81--93"), ("minus", "0.4", "34.8--44.0", "33.3--44.3", None), ("plus", "0.1", "37.6--39.1", "34.9--38.8", "329--355")):
        d, src = load(t.format(point, level)), t.format(point, level)
        where = f"App. IX, tank, {'non' * (point == 'plus')}minimum phase, {level} %"
        check(f"{where}, DeePC, fraction of D (%)", a, pc(fr(d, "DeePC"), 1), src, ARX)
        check(f"{where}, saturated linear law, fraction of D (%)", b, pc(fr(d, "linear"), 1), src, ARX)
        if regions:
            q = [e["regions_V"] for k, e in d.items() if k.startswith("data")]
            check(f"{where}, regions of the law", regions, rng(min(q), max(q), 0), src, ARX)
    d, src = load(t.format("minus", "0.5")), t.format("minus", "0.5")
    q = [e["regions_V"] for k, e in d.items() if k.startswith("data")]
    check("App. IX, tank, 0.5 %, regions of the law", "663--795", rng(min(q), max(q), 0), src, ARX)
    check("App. IX, tank, 0.5 %, laws without W, of", "6 of 6", f"{sum(e['limited_by'] == 'without W' for k, e in d.items() if not k.startswith('data'))} of {sum(not k.startswith('data') for k in d)}", src, ARX)
    d, src = list(load(t.format("plus", "0.1_nonlinear")).values()), t.format("plus", "0.1_nonlinear")
    check("App. IX, tank, nonminimum phase, nonlinear model: runs of 10^4 trajectories, violations, exits, increases of U", "6, 0, 0, 0", ", ".join(str(x) for x in (len(d), *(sum(e[k] for e in d) for k in ("violate", "exit", "U_increases")))), src, ARX)
    check("App. IX, tank, nonminimum phase, difference of the nonlinear outputs (% of y_max)", "7.3", fmt(100 * max(e["equation_error_max"] for e in d), 1), src, ARX)


def main():
    version = sys.argv[1] if len(sys.argv) > 1 else None
    if version not in (None, "L-CSS", ARX):
        sys.exit("usage: python paper_numbers.py [L-CSS | arXiv]")
    for f in (section_method, section_nominal, section_table1, section_two_outputs, section_table2, section_laws, section_true_plant, section_comparisons, section_coverage, section_synthesized, section_window, section_candidates, section_tanks):
        f()
    missing = []
    if version != "L-CSS":
        for f in (section_proposals, section_maximum, section_tables_arxiv, section_tables_methods, section_texts_arxiv):
            try:
                f()
            except FileNotFoundError as e:
                missing.append(os.path.basename(e.filename))
    rows = [r for r in ROWS if version is None or r[5] in ("both", version)]
    w = max(len(r[0]) for r in rows)
    for where, paper, value, source, ok, version in rows:
        print(f"{'ok ' if ok else 'BAD'} {version:5s} {where:{w}s}  paper {paper:>18s}  results {value:>18s}  {source}")
    bad = [r for r in rows if not r[4]]
    if missing:
        print("not checked, results of the extended version that are not in this release: " + ", ".join(missing))
    print(f"{len(rows)} numbers, {len(bad)} differ")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
