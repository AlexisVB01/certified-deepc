"""Exact coverage of the stored explicit laws: every law of results/laws and zenodo/laws is closed by adjacency (see certdeepc.closure) and written back with
the same data, predictor sets and region order; new regions go at the end. The counts of the criterion are saved for every law.
Usage: python complete_laws.py [filter]         close the stored laws whose name contains the filter
       python complete_laws.py fresh [name ...]  compute the laws again from their data and compare the active sets with the stored ones
"""
import glob
import os
import sys
import time
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from common import C, np, pool, save
from certdeepc.closure import close
from certdeepc.deepc import explicit_law
from certdeepc.storage import load_case, save_case
from coverage_checks import config_of


def files():
    """Paths of the stored laws."""
    return sorted(f for d in ("results", "zenodo") for k in ("single_output", "two_outputs") for f in glob.glob(os.path.join(C.ROOT, d, "laws", k, "*.npz")))


def load(f):
    """(case, law, predictor sets) of a stored law, given its path or its name."""
    f = f if os.path.exists(f) else next(p for p in files() if os.path.basename(p)[:-4] == f)
    return load_case(f, *config_of(os.path.basename(f)[:-4]))


def t_close(f):
    """Worker: close one stored law and write it back if it changes."""
    cs, law, sets = load(f)
    if "closure" in law:
        return f, law["closure"], None
    new = close(cs, law)
    keep = [(tuple(g["active"]), g) for g in new["regions"][:len(law["regions"])]]
    d = max((float(np.max(np.abs(np.asarray(g[k]) - np.asarray(h[k])))) / max(1.0, float(np.max(np.abs(np.asarray(h[k]))))) for (_, g), h in zip(keep, law["regions"]) for k in ("Ku", "ku", "H", "h", "c")), default=0.0)
    with np.load(f) as z:
        v, rel = float(z["v"]), float(z["rel"])
    save_case(f, cs.U, cs.Y, v, rel, new, sets)
    return f, new["closure"], d


def t_fresh(name):
    """Worker: the law computed from the data alone has the regions of the stored one."""
    cs, law, _ = load(name)
    t0 = time.time()
    new = explicit_law(cs, vertices=False)
    a, b = ({tuple(sorted(int(i) for i in g["active"])) for g in q["regions"]} for q in (law, new))
    return name, {"stored": len(a), "fresh": len(b), "same_regions": a == b, "volume_error_rel": new["closure"]["volume_error_rel"], "time_s": round(time.time() - t0, 1)}


if __name__ == "__main__":
    a = sys.argv[1:]
    with pool() as p:
        if a[:1] == ["fresh"]:
            r = {}
            for n, x in p.imap_unordered(t_fresh, a[1:] or [os.path.basename(f)[:-4] for f in files() if "m2p2" not in f and "tanks" not in f], chunksize=1):
                r[n] = x
                print(n, x, flush=True)
            print("same regions in", sum(x["same_regions"] for x in r.values()), "of", len(r))
            save("laws_fresh", r)
        else:
            r = {}
            for f, x, d in p.imap_unordered(t_close, [f for f in files() if not a or a[0] in f], chunksize=1):
                r[os.path.basename(f)[:-4]] = {**x, "change_of_previous_regions_rel": d}
                print(os.path.basename(f)[:-4], r[os.path.basename(f)[:-4]], flush=True)
            print("laws", len(r), "open facets", sum(x["open"] for x in r.values()), "regions added", sum(x["added"] for x in r.values()), "largest volume error", max(abs(x["volume_error_rel"]) for x in r.values()))
            save("laws_coverage" + ("_" + a[0] if a else ""), r)
