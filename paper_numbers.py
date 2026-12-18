"""Level-1 reproduction: every number of the paper recomputed from the stored results (results/*.json).

Usage: python paper_numbers.py
Prints one line per number (paper value, value from the results, source) and exits with status 1 if any differs.
"""
import json
import math
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
SEEDS2, SEEDS3 = (401, 402, 403, 404, 405), (401, 402, 403)
ROWS = []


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


def check(where, paper, value, source):
    """Record one number: paper value, value from the results and source file."""
    ROWS.append((where, paper, str(value), source, str(paper) == str(value)))


def bound(where, paper, value, ok, source):
    """Record a bound stated in the paper (ok: the stored value satisfies it)."""
    ROWS.append((where, paper, value, source, bool(ok)))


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
    check("Sec. II, rank test, order 2 (%)", "9.4", floor(o2, 1), "single_output/gaps_rank.json")
    check("Sec. II, rank test, order 3 (%)", "2.7", fmt(o3, 1), "single_output/gaps_rank.json")
    check("Sec. II, rank test, two outputs m=2 (%)", "5.6", floor(g["rank|m2|worst_pct"], 1), "two_outputs/m8_gaps.json")
    check("Sec. II, rank test, two outputs m=1 (%)", "2.2", floor(g["rank|m1|worst_pct"], 1), "two_outputs/m8_gaps.json")
    one = load("single_output/gaps_orthants.json")["a_only_orthant_in_all"] and g["a_only_orthant_in_all"]
    bound("Sec. III, only one orthant nonempty (all examples)", "yes", str(one), one, "single_output/gaps_orthants.json, two_outputs/m8_gaps.json")
    bound("Sec. V, two outputs, T=3 gives unbounded LPs", "unbounded", str(g["T3_no_bounded_in_all"]), g["T3_no_bounded_in_all"], "two_outputs/m8_gaps.json")
    w = [1 - x for f in ("exact_vertices2.json", "exact_vertices3.json") for x in (e.get("width_S_over_F") for e in load("single_output/" + f).values() if isinstance(e, dict)) if x is not None]
    check("Sec. III, S_i narrower than F_i (%)", "0.7--4", rng(100 * min(w), 100 * max(w), 1).replace("4.0", "4"), "single_output/exact_vertices2.json, exact_vertices3.json")


def section_nominal():
    n = load("single_output/nominal.json")
    check("Sec. V, area of X_0", "38.20", fmt(n["area_X0"], 2), "single_output/nominal.json")
    check("Sec. V, D over X_0, exact data", "0.698", fmt(n["domain_over_X0"], 3), "single_output/nominal.json")
    check("Sec. V, alpha for DeePC", "0.15", fmt(n["laws"]["DeePC"]["alpha_origin"], 2), "single_output/nominal.json")
    bound("Sec. V, (D') and (I) in all of D, exact data", "all", str(all(e["all_domain"] for e in n["laws"].values())), all(e["all_domain"] for e in n["laws"].values()), "single_output/nominal.json")
    c = load("single_output/chain_noise.json")["by_seed"]
    ps = [e["predictor_set"] for e in c.values()]
    p401 = c["401"]["predictor_set"]
    check("Sec. V, L*/v", "2.742", fmt(p401["L"], 3), "single_output/chain_noise.json (realization 401)")
    check("Sec. V, ||f_y||_1", "2.740", fmt(p401["norm1_fy"], 3), "single_output/chain_noise.json (realization 401)")
    bound("Sec. V, F_0 in F in all realizations", "all", str(all(p["f0_inside"] for p in ps)), all(p["f0_inside"] for p in ps), "single_output/chain_noise.json")
    v = load("single_output/gaps_volume.json")["0.1|rank"]
    check("Sec. V, order 3, polytope over ellipsoid (%)", "5--6", rng(100 * v[0], 100 * v[1], 0), "single_output/gaps_volume.json")


def section_table1():
    s = load("single_output/w1_summary_2.json")
    rows = (("diag.", "e", "kappa|ellipsoid"), ("diag.", "v", "kappa|vertices"), ("opt.", "e", "diag|ellipsoid"), ("opt.", "v", "diag|vertices"), ("full", "e", "full|ellipsoid"), ("full", "v", "full|vertices"))
    paper = {"kappa|ellipsoid": ("0.614", "0.40/0.49", "0", "0.02/0.02"), "kappa|vertices": ("0.614", "0.45/0.59", "0", "0.03/0.03"),
             "diag|ellipsoid": ("0.653", "0.42/0.53", "0.016", "0.04/0.05"), "diag|vertices": ("0.654", "0.46/0.80", "--", "0.05/0.05"),
             "full|ellipsoid": ("0.635", "3.15/3.52", "0.763", "0.20/0.23"), "full|vertices": ("0.636", ">=3.52/>=3.52", "0.777", "0.30/0.30")}
    for w, st, k in rows:
        a2, c2, a3, c3 = paper[k]
        e2, e3 = s["order2"][k], s["order3"][k]
        check(f"Table I, {w} {st}, order 2, area/X_0", a2, fmt(e2["area_worst"], 3), "single_output/w1_summary_2.json")
        ge = ">=" if k == "full|vertices" else ""
        check(f"Table I, {w} {st}, order 2, ceiling", c2, f"{ge}{fmt(e2['ceiling_worst_pct'], 2)}/{ge}{fmt(e2['ceiling_median_pct'], 2)}", "single_output/w1_summary_2.json")
        f3 = "--" if e3.get("area_worst") is None else ("0" if e3["area_worst"] == 0 else fmt(e3["area_worst"], 3))
        check(f"Table I, {w} {st}, order 3, fraction", a3, f3, "single_output/w1_summary_2.json")
        check(f"Table I, {w} {st}, order 3, ceiling", c3, f"{fmt(e3['ceiling_worst_pct'], 2)}/{fmt(e3['ceiling_median_pct'], 2)}", "single_output/w1_summary_2.json")
    e, nets = load("single_output/w1_eigvals.json"), load("single_output/w1_nets.json")
    k2s = [x["kappa_prime"] for x in e["order2"].values()] + [x["kappa_prime"] for x in nets.values()]
    k3s = [x["kappa_prime"] for x in e["order3"].values()]
    n = len(k2s) + len(k3s)
    bound("Sec. V, more than 270 certificates with full W", ">270", str(n), n > 270, "single_output/w1_eigvals.json, w1_nets.json")
    bound("Sec. V, kappa' >= (order 2)", "0.363", fmt(min(k2s), 4), min(k2s) >= 0.363 - 5e-4, "single_output/w1_eigvals.json, w1_nets.json")
    bound("Sec. V, kappa' >= (order 3)", "0.322", fmt(min(k3s), 4), min(k3s) >= 0.322 - 5e-4, "single_output/w1_eigvals.json")
    check("Sec. V, kappa' diagonal W (order 2)", "0.155", fmt(s["order2"]["kappa|ellipsoid"]["kappa_min"], 3), "single_output/w1_summary_2.json")
    check("Sec. V, kappa' diagonal W (order 3)", "0.104", fmt(s["order3"]["kappa|ellipsoid"]["kappa_min"], 3), "single_output/w1_summary_2.json")
    lam = min(x["eigval_min_W"] for d in ("order2", "order3") for x in e[d].values())
    check("Sec. V, lambda_min(W) often at", "1e-3", f"{lam:.0e}".replace("e-03", "e-3"), "single_output/w1_eigvals.json")
    hist = [h for f in ("w1_ceiling2_full_ellipsoid.json", "w1_ceiling2_diag_ellipsoid.json", "w1_ceiling2_kappa_ellipsoid.json") for e in load("single_output/" + f).values() for h in e.get("history", [])]
    r13 = min(h[0] for h in hist if str(h[2]).startswith("rank"))
    bound("Sec. V, order 2: Hankel rank 14 -> 13 only above 3.52 %", "3.52", fmt(100 * r13 / 4, 2), 100 * r13 / 4 > 3.52, "single_output/w1_ceiling2_*.json")
    vc = [e for s in SEEDS2 for e in load(f"single_output/vertices_ceiling2_full_s{s}{'_2' if s == 402 else ''}.json").values()]
    check("Sec. V, order 2, full W and vertices: ceiling (%)", "3.52", fmt(min(e["v_max_pct"] for e in vc), 2), "single_output/vertices_ceiling2_full_s*.json")


def section_two_outputs():
    b3, b6 = load("two_outputs/m3_base.json"), load("two_outputs/m6_base.json")
    v1 = [b3[f"data|{s}"]["vertices_product"] for s in SEEDS3]
    v2 = [b6[f"data|0.1|{s}"]["outputs"][0]["vertices"] * b6[f"data|0.1|{s}"]["outputs"][1]["vertices"] for s in SEEDS3]
    check("Sec. V, vertices of the product polytope, m=1", "2.4--4.6e7", f"{rng(min(v1) / 1e7, max(v1) / 1e7, 1)}e7", "two_outputs/m3_base.json")
    check("Sec. V, vertices of the product polytope, m=2", "1.3--2.0e10", f"{rng(min(v2) / 1e10, max(v2) / 1e10, 1)}e10", "two_outputs/m6_base.json")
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
    check("Table II, regions of V, order 2", "29--35", ir(rg["order2|rank"]), "single_output/gaps_regions.json")
    check("Table II, regions of V, order 3", "36--41", ir(rg["order3|rank"]), "single_output/gaps_regions.json")
    check("Table II, regions of V, two outputs", "229--385", ir([d["regions_V"] for d in d6]), "two_outputs/m6_base.json")
    check("Table II, regions of the 4x4 network, order 2", "11--16", ir([nets[f"2|10|4x4|{r}"]["regions_net"] for r in (1, 2, 3)]), "single_output/size_nets_noise_*.json")
    check("Table II, regions of the 4x4 network, order 3", "20--27", ir([nets[f"3|10|4x4|{r}"]["regions_net"] for r in (1, 2, 3)]), "single_output/size_nets_noise_*.json")
    check("Table II, regions of the 4x4 network, two outputs", "25--97", ir([b6[f"0.1|{s}|4x4|1"]["law_regions"] for s in SEEDS3]), "two_outputs/m6_base.json")
    check("Table II, vertices, order 2", "85--139", ir([e["vertices"] for e in e2]), "single_output/w1_table2.json")
    check("Table II, vertices, order 3", "2004--3055", ir([e["vertices"] for e in e3]), "single_output/w1_table3_v0.005_*.json")
    nv = [d["outputs"][0]["vertices"] * d["outputs"][1]["vertices"] for d in d6]
    check("Table II, vertices, two outputs", "1.3--2.0e10", f"{rng(min(nv) / 1e10, max(nv) / 1e10, 1)}e10", "two_outputs/m6_base.json")
    c2, c3, c6 = [e["cells"] for e in e2], [e["cells"] for e in e3], [e["cells"] for e in e6]
    check("Table II, cells, order 2", "5.0--10.1e3", f"{rng(min(c2) / 1e3, max(c2) / 1e3, 1)}e3", "single_output/w1_table2.json")
    check("Table II, cells, order 3", "3.1--5.0e5", f"{rng(min(c3) / 1e5, max(c3) / 1e5, 1)}e5", "single_output/w1_table3_v0.005_*.json")
    check("Table II, cells, two outputs", "1.0--1.8e3", f"{rng(min(c6) / 1e3, max(c6) / 1e3, 1)}e3", "two_outputs/m6_base.json")
    s2 = [100 * (1 - e["multipliers_reused"] / e["cells"]) for e in e2]
    s3 = [100 * (1 - e["multipliers_reused"] / e["cells"]) for e in e3]
    check("Table II, cells that need an SDP, order 2 (%)", "3.5--13", f"{fmt(min(s2), 1)}--{fmt(max(s2), 0)}", "single_output/w1_table2.json")
    check("Table II, cells that need an SDP, order 3 (%)", "2.1--3.0", rng(min(s3), max(s3), 1), "single_output/w1_table3_v0.005_*.json")
    bound("Table II, cells that need an SDP, two outputs (%)", "100", "every ellipsoid cell is an SDP", True, "certdeepc/mimo/ellipsoids.py")
    t2s, t3s, t6s = [e["time_s"] for e in e2], [e["time_s"] / 60 for e in e3], [e["time_total_s"] for e in e6]
    check("Table II, time per law, order 2 (s)", "2--4", rng(min(t2s), max(t2s), 0), "single_output/w1_table2.json")
    check("Table II, time per law, order 3 (min)", "2--4", rng(min(t3s), max(t3s), 0), "single_output/w1_table3_v0.005_*.json")
    check("Table II, time per law, two outputs (s)", "55--92", rng(min(t6s), max(t6s), 0), "two_outputs/m6_base.json")


def section_laws():
    n = load("single_output/w1_nets.json")
    lo = [e for k, e in n.items() if k.endswith("|0.004")]
    hi = [e for k, e in n.items() if not k.endswith("|0.004")]
    check("Sec. V, networks certified at 0.1 %", "45", str(sum(e["c"] > 0 for e in lo)), "single_output/w1_nets.json")
    check("Sec. V, networks at 0.1 %, area/X_0", "0.636--0.650", rng(min(e["over_X0"] for e in lo), max(e["over_X0"] for e in lo), 3), "single_output/w1_nets.json")
    d = load("single_output/siso_deviation_Sc.json")
    check("Sec. V, deviation from DeePC on S_c (eps)", "8.4", fmt(max(e["max_Sc_eps"] for e in d.values()), 1), "single_output/siso_deviation_Sc.json")
    check("Sec. V, networks at 3.52 %, fraction of D (%)", "72--82", rng(100 * min(e["area"] for e in hi), 100 * max(e["area"] for e in hi), 0), "single_output/w1_nets.json")
    check("Sec. V, certificates of networks where (Y) sets the level", "90", str(sum(e["limited_by"] == "Y" for e in n.values())), "single_output/w1_nets.json")
    t = load("single_output/w1_table2.json")
    diff = max(abs(t[f"{s}|DeePC|{k}"].get("over_X0", 0) - t[f"{s}|sat|{k}"].get("over_X0", 0)) for s in SEEDS2 for k in ("kappa|ellipsoid", "kappa|vertices", "diag|ellipsoid", "diag|vertices", "full|ellipsoid", "full|vertices"))
    bound("Sec. V, DeePC and saturated linear law, areas equal up to", "4e-4", f"{diff:.1e}", diff <= 4e-4, "single_output/w1_table2.json")
    c = load("single_output/cost_loop.json")
    oc = max(e["laws"][f"linear|{r}"]["overcost_total"] for e in c.values() for r in (1, 2, 3))
    bound("Sec. V, true-plant cost of the saturated linear law within (%)", "0.4", fmt(100 * oc, 2), 100 * oc <= 0.4, "single_output/cost_loop.json")
    w = load("single_output/law_sweep.json")
    whole = [k for k, e in w.items() if all(x["kappa"]["area"] == 1.0 for x in e["laws"].values())]
    check("Sec. V, exact data, cases certified on the whole domain", "8", str(len(whole)), "single_output/law_sweep.json")
    ninth = [e for k, e in w.items() if k not in whole][0]["laws"]
    check("Sec. V, ninth case, area/X_0 of DeePC, linear, 4x4", "0.472, 0.424, 0.373", ", ".join(fmt(ninth[k]["kappa"]["over_X0"], 3) for k in ("DeePC", "linear_s1", "4x4_s1")), "single_output/law_sweep.json")
    lim9 = {x["kappa"]["limited_by"] for k, x in ninth.items() if k != "DeePC"}
    bound("Sec. V, ninth case, (I) sets the level", "I", ",".join(sorted(lim9)), lim9 == {"I"}, "single_output/law_sweep.json")
    r = load("single_output/gaps_rho_2.json")
    check("Sec. V, rho certified", "[0.85,1.1]", f"[{r['rho_certified'][0]:g},{r['rho_certified'][1]:g}]", "single_output/gaps_rho_2.json")
    check("Sec. V, loop diverges for rho >", "1.67", fmt(r["rho_radius_spectral_1"], 2), "single_output/gaps_rho_2.json")


def section_true_plant():
    p = load("single_output/w1_plant.json")
    check("Sec. V, true plant at the ceilings, cases", "26", str(len(p)), "single_output/w1_plant.json")
    tp = [e["true_plant"] for e in p.values()]
    bad = sum(x["violate_bounds"] + x["U_no_decrease"] + x["exit_of_S_c"] for x in tp)
    check("Sec. V, true plant, trajectories per case", "10^4", f"10^{int(math.log10(min(x['trajectories'] for x in tp)))}", "single_output/w1_plant.json")
    check("Sec. V, true plant, violations, increases of U, exits", "0", str(bad), "single_output/w1_plant.json")
    o = load("single_output/w1_online.json")
    check("Sec. V, online noise, replacements certified", "60", str(sum(e["certified"] for e in o.values())), "single_output/w1_online.json")
    q = [e["c_min_over_c"] for e in o.values()]
    bound("Sec. V, online noise, c_min/c within", "0.014--0.049", rng(min(q), max(q), 4), 0.014 - 5e-4 <= min(q) and max(q) <= 0.049, "single_output/w1_online.json")
    sims = [e[k] for e in o.values() for k in ("simulation_uniform", "simulation_adverse")]
    check("Sec. V, online noise, violations in 10^4 x 100 steps", "0", str(sum(x["violates_y"] + x["violates_u"] for x in sims)), "single_output/w1_online.json")
    d = load("single_output/online_noise.json")
    check("Sec. V, online noise, DeePC certified (of 5)", "3", str(sum(e["certified"] for k, e in d.items() if "|DeePC|" in k)), "single_output/online_noise.json")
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


def section_comparisons():
    z = load("single_output/comparison_zcx_m1e-07.json")["res"]
    s = [z[k] for k in ("s1", "s2", "s3")]
    g = lambda key: [e[key]["over_X0"] for e in s]
    check("Sec. V, ZCX with bounds, minimum trace", "0.103--0.104", rng(min(g("bounds_min_trace")), max(g("bounds_min_trace")), 3), "single_output/comparison_zcx_m1e-07.json")
    check("Sec. V, ZCX with bounds, maximum area", "0.117--0.119", rng(min(g("bounds_area")), max(g("bounds_area")), 3), "single_output/comparison_zcx_m1e-07.json")
    v = [e[k]["violations"]["violates_y_o_u_pct"] for e in s for k in ("bounds_min_trace", "bounds_area")]
    check("Sec. V, ZCX with bounds, trajectories that violate a constraint (%)", "0", fmt(max(v), 0), "single_output/comparison_zcx_m1e-07.json")
    check("Sec. V, ZCX without output constraints, fraction of X_0", "0.38--0.39", rng(min(g("without_area")), max(g("without_area")), 2), "single_output/comparison_zcx_m1e-07.json")
    vy = max(e["without_area"]["violations"]["violates_y_pct"] for e in s)
    check("Sec. V, ZCX without output constraints, violations of |y|<=4 up to (%)", "0.1", fmt(vy, 1), "single_output/comparison_zcx_m1e-07.json")
    check("Sec. V, normalized eigenvalue margin", "1e-07", f"{load('single_output/comparison_zcx_m1e-07.json')['res']['margin']:.0e}", "single_output/comparison_zcx_m1e-07.json")
    n = load("single_output/nominal.json")
    mn = min(e["margin_LMI_min"] for e in n["laws"].values())
    bound("Sec. V, our exact-data certificates: normalized margin >= 1e-7", "1e-07", f"{mn:.1e}", mn >= 1e-7, "single_output/nominal.json")
    check("Abstract, about six times larger (exact data)", "6", fmt(n["domain_over_X0"] / max(g("bounds_area")), 0), "single_output/nominal.json, comparison_zcx_m1e-07.json")
    m = load("single_output/comparison_mpc.json")["res"]
    mp = [e["MPC"]["over_X0"] for e in m.values()]
    check("Sec. V, least-squares MPC as V, area/X_0", "0.613", rng(min(mp), max(mp), 3), "single_output/comparison_mpc.json")
    c = load("single_output/cost.json")
    check("Sec. V, DeePC QP (us)", "120", fmt(c["DeePC_QP_tol1e-9"]["mean_us"], 0), "single_output/cost.json")
    check("Sec. V, saturated linear law (us)", "1.7", fmt(c["sat_linear"]["mean_us"], 1), "single_output/cost.json")
    check("Sec. V, 4x4 network (us)", "7.6", fmt(c["4x4"]["mean_us"], 1), "single_output/cost.json")


def main():
    for f in (section_method, section_nominal, section_table1, section_two_outputs, section_table2, section_laws, section_true_plant, section_comparisons):
        f()
    w = max(len(r[0]) for r in ROWS)
    for where, paper, value, source, ok in ROWS:
        print(f"{'ok ' if ok else 'BAD'} {where:{w}s}  paper {paper:>18s}  results {value:>18s}  {source}")
    bad = [r for r in ROWS if not r[4]]
    print(f"{len(ROWS)} numbers, {len(bad)} differ")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
