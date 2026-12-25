"""Sensitivity of the certificates to the proposal of W: the W in force (rule of certdeepc.storage.proposals) against a new design of each one, with the same explicit laws and tests.
The new designs come from the same scripts run with CERTDEEPC_DESIGN=1 and are stored, with their W, in results/redesign.json.
Usage: python sensitivity_W.py                                    table of results/ against results/redesign.json (saved as w_sensitivity.json)
       python sensitivity_W.py collect <folder> <folder> [name]   gather the certificates of a run (results of one output, of two outputs) in results/<name>.json, default redesign
"""
import glob
import json
import os
import sys

from common import C, np, save

ROOT = os.path.join(C.ROOT, "results")
GROUPS = [("order 2, 0.1 %, diagonal and full W", "table2|", "area / X_0"), ("order 2, up to 3.52 %, full W, vertices", "ceiling2|", "area / D"), ("order 2, 3.52 %, saturated linear law", "ceiling2|*|sat|0.140926482", "area / D"),
          ("networks of order 2, 0.1 %", "nets|*|0.004", "area / X_0"), ("networks of order 2, 3.52 %", "nets|*|0.1409", "area / D"),
          ("order 3, 0.1 %, full W, ellipsoid", "table3|0.005|*|full|ellipsoid", "fraction of D"), ("order 3, 0.1 %, full W, vertices", "table3|0.005|*|full|vertices", "fraction of D"),
          ("order 3, 0.30 %, full W, ellipsoid", "table3|0.015|*|full|ellipsoid", "fraction of D"), ("order 3, 0.30 %, full W, vertices", "vertices3|full|0.015|", "fraction of D"),
          ("two outputs, m = 1, 0.1 %", "m3|0.1|", "fraction of D"), ("two outputs, m = 1, 0.9 %", "m3|0.9|", "fraction of D"),
          ("two outputs, m = 2, 0.1 %", "m6|0.1|", "fraction of D"), ("two outputs, m = 2, 0.6 %", "m6|0.6|", "fraction of D"), ("two outputs, m = 2, 1.1 %", "m6|1.1|", "fraction of D"),
          ("order 2, online noise", "online|", "c_min / c"), ("two outputs, online noise", "m7|", "c_min / c")]


def collect(one, two, designs=True):
    """{name of the certificate, as in results/W_published.json: {"c", "size", "limited_by", "W", "t"}}; size: area, fraction of the domain or c_min / c, 0 without a certificate. designs: include the files of new designs (*_design.json)."""
    out = {}

    def files(folder, pattern):
        for p in sorted(glob.glob(os.path.join(folder, pattern))):
            if p.endswith("_design.json") and not designs:
                continue
            with open(p, encoding="utf-8") as f:
                yield os.path.basename(p)[:-5], json.load(f)

    def put(key, e, size):
        out[key] = {"c": e.get("c") or 0.0, "size": e.get(size) or 0.0, "limited_by": e.get("limited_by"), "W": e.get("W"), "t": e.get("t")}
    for _, d in files(one, "w1_table2.json"):
        for k, e in d.items():
            if "|kappa|" not in k:
                put("table2|" + k, e, "over_X0")
    for n, d in files(one, "w1_table3_v*.json"):
        for k, e in d.items():
            if "|kappa|" not in k:
                put(f"table3|{float(n.split('_v')[1].split('_')[0]):g}|{k}", e, "window_fraction")
    for _, d in [x for q in ("full", "lp") for x in files(one, f"vertices3_{q}_v*.json")]:
        for nb in ("DeePC", "s1"):
            if nb in d:
                put(f"vertices3|{d['mode']}|{d['v']:g}|{d['rng_seed']}|{nb}", d[nb], "window_fraction")
    for n, d in files(one, "vertices_ceiling2_full_s*.json"):
        for nb, x in d.items():
            for h in x["history"]:
                q = x.get("certificates", {}).get(repr(float(h[0]))) or (x.get("certificate") if h[0] == x["v_max"] else {}) or {}
                out[f"ceiling2|{n.split('_s')[1][:3]}|{nb}|{h[0]:.9g}"] = {"c": h[3], "size": h[1], "limited_by": h[2], "W": q.get("W"), "t": q.get("t")}
    for _, d in files(one, "w1_eigvals.json"):
        for k, e in d["order2"].items():
            k = "ceiling2|" + "|".join(k.split("|")[:2]) + f"|{float(k.split('|')[2]):.9g}"
            if k in out and out[k]["W"] is None:
                out[k].update(W=e["W"], t=e.get("t"))
    for name in ("w1_nets.json", "w1_nets_design.json"):
        for _, d in files(one, name):
            for k, e in d.items():
                put("nets|" + k, e, "over_X0" if k.endswith("|0.004") else "area")
    for _, d in files(one, "w1_online.json"):
        for k, e in d.items():
            put("online|" + k, e, "c_min_over_c")
    for _, d in files(one, "law_sweep.json"):
        for k, x in d.items():
            for nb, e in x["laws"].items():
                put(f"law_sweep|{k}|{nb}", e["full"], "over_X0")
    for _, d in files(two, "m3_base.json"):
        for k, e in d.items():
            if not k.startswith("data"):
                put("m3|0.1|" + k, e, "fraction")
    for _, d in files(two, "m3_ceiling*.json"):
        for k, x in d.items():
            for nb, r in (("DeePC", 0), ("linear", 1), ("4x4", 1)):
                if nb in x and f"m3|{float(k.split('|')[0]):g}|{k.split('|')[1]}|{nb}|{r}" not in out:
                    put(f"m3|{float(k.split('|')[0]):g}|{k.split('|')[1]}|{nb}|{r}", x[nb], "fraction")
    for _, d in files(two, "m6_*.json"):
        for k, e in d.items():
            if not k.startswith("data"):
                put("m6|" + k, e, "fraction")
    for m in (1, 2):
        for _, d in files(two, f"m7_online_m{m}.json"):
            for k, e in d.items():
                put(f"m7|{m}|{k}", e, "c_min_over_c")
    return out


def matches(key, pattern):
    """True if the key contains the parts of the pattern (separated by *) at its start and at its end."""
    a, *b = pattern.split("*")
    return key.startswith(a) and (not b or key.endswith(b[-1])) and all(x in key for x in b)


def table():
    """Certificates, certified ones and range of the size with the W in force and with the new design, by group."""
    with open(os.path.join(ROOT, "redesign.json"), encoding="utf-8") as f:
        new = json.load(f)
    with open(os.path.join(ROOT, "W_published.json"), encoding="utf-8") as f:
        kept = json.load(f)
    old, result = collect(os.path.join(ROOT, "single_output"), os.path.join(ROOT, "two_outputs"), designs=False), {}
    for name, pattern, measure in GROUPS:
        ks = [k for k in new if matches(k, pattern) and k in kept and k in old]
        if not ks:
            continue
        a, b = [old[k]["size"] for k in ks], [new[k]["size"] for k in ks]
        w = [np.linalg.norm(np.array(new[k]["W"]) - np.array(kept[k]["W"])) / np.linalg.norm(kept[k]["W"]) for k in ks if new[k]["W"] is not None]
        result[name] = {"measure": measure, "certificates": len(ks), "certified": sum(old[k]["c"] > 0 for k in ks), "certified_new": sum(new[k]["c"] > 0 for k in ks), "size": [min(a), max(a)], "size_new": [min(b), max(b)],
                        "larger": sum(y > x + 1e-3 for x, y in zip(a, b)), "smaller": sum(y < x - 1e-3 for x, y in zip(a, b)), "largest_difference": max(abs(x - y) for x, y in zip(a, b)), "difference_W": [min(w), max(w)] if w else None}
        print(f"{name}: {len(ks)} certificates, {measure} {min(a):.3f}-{max(a):.3f} -> {min(b):.3f}-{max(b):.3f}, larger {result[name]['larger']}, smaller {result[name]['smaller']}, without certificate {len(ks) - result[name]['certified_new']}", flush=True)
    save("w_sensitivity", result)


if __name__ == "__main__":
    if sys.argv[1:2] == ["collect"]:
        q = collect(*sys.argv[2:4])
        with open(os.path.join(ROOT, (sys.argv[4] if len(sys.argv) > 4 else "redesign") + ".json"), "w", encoding="utf-8", newline="\n") as f:
            f.write("{\n" + ",\n".join(json.dumps(k) + ": " + json.dumps(e) for k, e in sorted(q.items())) + "\n}\n")
        print(len(q), "certificates")
    else:
        table()
