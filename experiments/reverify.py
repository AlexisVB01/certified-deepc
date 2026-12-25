"""Level-2 reproduction: re-run the certificates from the stored laws (results/laws) and the stored W (results/W_published.json) and compare them with the stored results.

Usage: python reverify.py order2|order3|two_outputs|tanks
The parts with two outputs run with one BLAS thread, as in the paper.
"""
import json
import multiprocessing as mp
import os
import sys
import time

if sys.argv[1:] in (["two_outputs"], ["tanks"]):
    for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[_v] = "1"
from common import C, ORDER2, ORDER3, case, net, pool, predictor_set_of
from certdeepc.deepc import area_X0, mesh
from memory_matrix import KINDS, measure, net2
from vertex_checks import vertices_cert

TOL = 1e-3
KEYS = ("c", "c_cert", "area", "over_X0", "window_fraction", "kappa_prime", "fraction")


def compare(name, new, ref, report):
    """Relative difference of the reported quantities of one certificate; appends a row to report."""
    worst = 0.0
    for k in KEYS:
        if k in ref and isinstance(ref[k], (int, float)) and ref[k] is not None:
            a, b = float(new.get(k, 0.0) or 0.0), float(ref[k])
            worst = max(worst, abs(a - b) / max(abs(b), 1e-9))
    report.append({"cell": name, "rel_diff": worst, "ok": worst <= TOL})
    print(f"{name:42s} rel_diff {worst:.2e} {'ok' if worst <= TOL else 'MISMATCH'}", flush=True)


def stored(folder, name):
    with open(os.path.join(C.ROOT, "results", folder, name), encoding="utf-8") as f:
        return json.load(f)


def order2(report):
    """All cells of Table I (order 2, 0.1 % noise, five realizations, DeePC and saturated linear law, three kinds of W, two predictor sets)."""
    cfg, ref = ORDER2(), stored("single_output", "w1_table2.json")
    a0 = area_X0(cfg)[0]
    with pool() as p:
        for s in C.REALIZATIONS:
            cs, law = case(cfg, 0.004, s)
            tb, M = predictor_set_of(cfg, 0.004, s), mesh(law)
            Fv = vertices_cert(cfg, tb)
            for nb in ("DeePC", "sat"):
                for kind, set_kind in KINDS:
                    k = f"{s}|{nb}|{kind}|{set_kind}"
                    compare("order2 " + k, measure(p, cfg, cs, law, tb, Fv, net2(cfg, s, nb), kind, set_kind, M, a0, key="table2|" + k), ref[k], report)


def order3(report, s=401, v=0.005):
    """Order 3, one realization at 0.1 % noise: DeePC and the linear law s1 with every kind of W and predictor set in Table I."""
    cfg, ref = ORDER3(), stored("single_output", "w1_table3_v0.005_diage_kappae_kappav_fulle_fullv.json")
    with pool() as p:
        cs, law = case(cfg, v, s, use_hull=False)
        tb = predictor_set_of(cfg, v, s)
        Fv = vertices_cert(cfg, tb)
        for nb in ("DeePC", "s1"):
            R = None if nb == "DeePC" else net(cfg, v, s, (), 1, use_hull=False)
            for kind, set_kind in (("diag", "ellipsoid"), ("kappa", "ellipsoid"), ("kappa", "vertices"), ("full", "ellipsoid"), ("full", "vertices")):
                k = f"{s}|{nb}|{kind}|{set_kind}"
                compare("order3 " + k, measure(p, cfg, cs, law, tb, Fv, R, kind, set_kind, n=100000, key=f"table3|{v:g}|{k}"), ref[k], report)


def two_outputs(report, s=401):
    """Two outputs, one realization at 0.1 % noise: DeePC, linear and 4x4 laws (first training seed)."""
    from mimo_laws import certified
    from mimo_laws import net as net_m
    from mimo_minimal import case as case_m
    from certdeepc.mimo.core import ConfigM
    ref = stored("two_outputs", "m3_base.json")
    with mp.Pool(10) as p:
        cs, law, sets = case_m(ConfigM(), s, p)
        for nb, widths, r in (("DeePC", None, 0), ("linear", (), 1), ("4x4", (4, 4), 1)):
            R = None if widths is None else net_m((s, nb, widths, r))
            e = certified(cs, law, sets, R, p, key=f"m3|0.1|{s}|{nb}|{r}")[1]
            compare(f"two_outputs {s}|{nb}|{r}", e, ref[f"{s}|{nb}|{r}"], report)


def tanks(report, s=401):
    """Quadruple tank at its minimum-phase point, one realization at 0.1 % noise: DeePC, saturated linear law and 4x4 network."""
    import four_tanks as ft
    ref = stored("two_outputs", f"tanks_minus_Ts{ft.TS:g}_N{ft.HORIZON}_0.1.json")
    with mp.Pool(8) as p:
        for nb in ft.laws_of("P-", 0.1):
            compare(f"tanks {s}|{nb}", ft.certified("P-", 0.1, s, nb, p), ref[f"{s}|{nb}"], report)


if __name__ == "__main__":
    if not os.path.isdir(os.path.join(C.ROOT, "results", "laws")) or os.environ.get("CERTDEEPC_RECOMPUTE") == "1":
        sys.exit("reverify.py needs the stored laws in results/laws (and CERTDEEPC_RECOMPUTE unset)")
    report, t0 = [], time.time()
    {"order2": order2, "order3": order3, "two_outputs": two_outputs, "tanks": tanks}[sys.argv[1]](report)
    bad = [r for r in report if not r["ok"]]
    print(f"{len(report)} certificates, {len(bad)} mismatches, max rel_diff {max(r['rel_diff'] for r in report):.2e}, {time.time() - t0:.0f} s")
    sys.exit(1 if bad else 0)
