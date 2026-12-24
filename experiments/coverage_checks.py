"""Coverage of X by the critical regions of every stored explicit law, by LPs on the facets (Sec. IV-D), and V and u of each region against the QP.
Usage: python coverage_checks.py laws [name filter]      explicit laws
       python coverage_checks.py networks [name filter]  activation and saturation regions of every stored network, which must cover the window box
"""
import glob
import json
import os
import re
import sys
import time
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from common import C, ORDER2, ORDER3, LAWS, np, pool, save
from certdeepc.coverage import check
from certdeepc.deepc import Case
from certdeepc.mimo.core import CaseM, ConfigM
from certdeepc.laws import from_json
from certdeepc.laws import regions
from certdeepc.mimo.two_inputs import CaseM2, config2, regs_of
from certdeepc.storage import load_case


def config_of(name):
    """Configuration encoded in the file name of a stored law, and the class of its DeePC problem."""
    if name.startswith("m1p2"):
        b, pct = ConfigM(), float(re.search(r"_v([\d.]+)_s", name)[1])
        cfg = b.updated(vb=tuple(pct / 100 * y for y in b.yb))
        return cfg, lambda U, Y, v, rel: CaseM(cfg, U, Y)
    if name.startswith("m2p2"):
        cfg = config2(float(re.search(r"_v([\d.]+)_s", name)[1]))
        return cfg, lambda U, Y, v, rel: CaseM2(cfg, U, Y)
    if name.startswith("tanks"):
        from four_tanks import config
        point, Ts, pct = re.search(r"tanks_(minus|plus)_Ts([\d.]+)_N\d+_v([\d.]+)_s", name).groups()
        cfg = config("P-" if point == "minus" else "P+", float(pct), float(Ts))
        return cfg, lambda U, Y, v, rel: CaseM2(cfg, U, Y)
    lo, hi, u = (float(x) for x in re.search(r"_y(-?[\d.]+)_([\d.]+)_u([\d.]+)_", name).groups())
    k = {"y_max": hi, "u_max": u, "y_min": None if lo == -hi else lo}
    if (q := re.search(r"_N(\d+)", name)):
        k["N"] = int(q[1])
    if (q := re.search(r"_p([\d.]+)_", name)):
        k["A"] = np.array([[float(q[1]), 1.0], [0.0, 0.7]])
    cfg = (ORDER3 if name.startswith("o3") else ORDER2)(**k)
    return cfg, lambda U, Y, v, rel: Case(cfg, U, Y, v, None, rel)


def against_qp(cs, law, n=5):
    """Largest relative error of V and error of u (first input) of every region against the QP, at its center and at n points towards its facets."""
    rng, eV, eu, no = np.random.default_rng(5), 0.0, 0.0, 0
    for g in law["regions"]:
        x0 = g["center"]
        for k in range(n + 1):
            d = rng.standard_normal(len(x0)) if k else np.zeros(len(x0))
            a = g["Fall"] @ d
            t = np.min(np.where(a > 1e-12, (g["ball"] - g["Fall"] @ x0) / np.where(a > 1e-12, a, 1.0), np.inf)) if k else 0.0
            x = x0 + 0.9 * t * d
            r = cs.qp(x)
            if r is None:
                no += 1
                continue
            V = x @ g["H"] @ x + g["h"] @ x + g["c"]
            eV = max(eV, abs(V - r[1]) / max(r[1], 1e-2))
            eu = max(eu, float(abs((np.atleast_2d(g["Ku"]) @ x + g["ku"])[0] - r[2])))
    return {"err_V_rel": eV, "err_u": eu, "points_without_qp": no}


def laws(flt=""):
    """All stored laws whose file name contains the filter."""
    fs = sorted(glob.glob(os.path.join(LAWS, "*.npz"))) + sorted(p for d in ("results", "zenodo") for p in glob.glob(os.path.join(C.ROOT, d, "laws", "two_outputs", "*.npz")))
    result = {}
    with pool() as p:
        for f in fs:
            name = os.path.basename(f)[:-4]
            if flt not in name:
                continue
            t0 = time.time()
            cfg, build = config_of(name)
            cs, law, _ = load_case(f, cfg, build)
            r = check([(g["Fall"], g["ball"]) for g in law["regions"]], np.vstack([law["hk"], cfg.F_box]), np.r_[law["dk"], cfg.b_box], p, [(g["H"], g["h"], g["c"]) for g in law["regions"]])
            if "volume" in law:
                r["volume_missing_rel"] = 1 - law["volume_sum"] / law["volume"]
            r.update(against_qp(cs, law))
            r["time_s"] = round(time.time() - t0, 1)
            result[name] = r
            print(name, {k: (len(x) if k == "gaps" else x) for k, x in r.items()}, "largest", max((g["radius"] for g in r["gaps"]), default=0.0), flush=True)
    return result


def networks(flt=""):
    """All stored networks whose file name contains the filter."""
    result = {}
    with pool() as p:
        for f in sorted(glob.glob(os.path.join(LAWS, "*_net_*.json"))) + sorted(glob.glob(os.path.join(C.ROOT, "results", "laws", "two_outputs", "*.json"))):
            name = os.path.basename(f)[:-5]
            if flt not in name:
                continue
            t0 = time.time()
            with open(f, encoding="utf-8") as g:
                R = json.load(g)
            if name.startswith("o"):
                cfg = config_of(name)[0]
                rg = regions(from_json(R), cfg)
            else:
                cfg = config_of(name)[0] if name.startswith("tanks") else config2(0.1) if name.startswith("m2") else ConfigM()
                R = {**R, "layers": [(np.array(W), np.array(b)) for W, b in R["layers"]], **{k: np.array(R[k]) for k in ("w", "a", "c")}}
                rg = regs_of(R, {"cfg": cfg})
            r = check([(g["F"], g["b"]) for g in rg], cfg.F_box, cfg.b_box, p)
            r["time_s"] = round(time.time() - t0, 1)
            result[name] = r
            print(name, r["regions"], "regions", r["interior_facets"], "facets", len(r["gaps"]), "gaps, largest", max((g["radius"] for g in r["gaps"]), default=0.0), r["time_s"], "s", flush=True)
    return result


if __name__ == "__main__":
    flt = sys.argv[2] if len(sys.argv) > 2 else ""
    save("coverage_" + sys.argv[1] + ("_" + flt if flt else ""), {"laws": laws, "networks": networks}[sys.argv[1]](flt))
