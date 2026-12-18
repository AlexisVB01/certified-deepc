"""Two outputs, m = 1: timed minimal run (one realization, DeePC, 0.1 % noise). Usage: python mimo_minimal.py [seed]"""
import multiprocessing as mp
import os
from certdeepc.storage import load_case, save_case
import sys
import time

from certdeepc.mimo.core import CACHE, LAWS, RECOMPUTE, CaseM, ConfigM, predictor_set, experiments, np, noise
from certdeepc.deepc import diagnosis, explicit_law
from certdeepc.laws import law_regions
from certdeepc.mimo.ellipsoids import DomainE, design_W, evaluate, fraction


def case(cfg, s, pool):
    """(case, law, predictor sets) of one realization: from results/laws or zenodo/laws if stored there, else from the local cache, else computed and cached."""
    key = f"m{cfg.m}p{cfg.p}_N{cfg.N}_y{'_'.join('%g' % y for y in cfg.yb)}_v{100 * cfg.vb[0] / cfg.yb[0]:.4g}_s{s}"
    build = lambda U, Y, v, rel: CaseM(cfg, U, Y)
    for d in ((CACHE,) if RECOMPUTE else LAWS + (CACHE,)):
        p = os.path.join(d, key + ".npz")
        if os.path.exists(p):
            return load_case(p, cfg, build)
    U, Y = experiments(cfg)
    Yn = noise(cfg, Y, s)
    cs = CaseM(cfg, U, Yn)
    r = (cs, explicit_law(cs, n_seed=4000, use_hull=False, limit=3600), predictor_set(cfg, U, Yn, pool))
    save_case(os.path.join(CACHE, key + ".npz"), U, Yn, float(np.mean(cfg.vb)), 0.0, r[1], r[2])
    return r


if __name__ == "__main__":
    s = int(sys.argv[1]) if len(sys.argv) > 1 else 401
    cfg, t0 = ConfigM(), time.time()
    with mp.Pool(10) as p:
        cs, law, set_kind = case(cfg, s, p)
        g = law["regions"]
        print("law: regions", len(g), "facets X_d", len(law["hk"]), "complete", law["complete"], "gaps", law["gaps"], law["V_min_gaps"], "t", law["time_s"], flush=True)
        print(diagnosis(cs, law, 2000), "radii", np.sort([x["rad"] if "rad" in x else 0 for x in g])[:1], round(time.time() - t0, 1), flush=True)
        t1 = time.time()
        W, t, cv = design_W(law, set_kind, None, n=60000)
        print("W: t", t, "level", cv, "eigvals", None if W is None else np.linalg.eigvalsh(W), round(time.time() - t1, 1), flush=True)
        if W is None:
            raise SystemExit
        e = evaluate(law, law_regions(law), DomainE(cfg, set_kind, W, cs), p, report=True)
        print(e, flush=True)
        print("fraction of D", fraction(law, e["c_cert"], W), "total", round(time.time() - t0, 1))
