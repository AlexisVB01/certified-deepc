"""Two-output numbers of the paper (coupled plant, m = 1 and m = 2): rank test on a noise grid and largest noise with T = 2 (bisection);
status of the L* LPs per output at the noise levels used (T = 2); T = 3 LPs at 0.1 % (unbounded expected).
Usage: python mimo_audit_checks.py
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import json
import multiprocessing as mp


from certdeepc.mimo.core import RES, ConfigM, predictor_set, experiments, rank_test, noise
from certdeepc.mimo.two_inputs import config2

REAL = (401, 402, 403)
GRID = (0.1, 0.2, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0)
LEVELS = {1: (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 0.9, 1.0, 1.2, 1.35), 2: (0.1, 0.3, 0.6, 1.0, 1.1, 1.2)}


def cfg_of(m, pct):
    """Configuration with m inputs and noise pct %."""
    if m == 2:
        return config2(pct)
    b = ConfigM()
    return b.updated(vb=tuple(pct / 100 * y for y in b.yb))


def T_est(m, pct, s, U, Y):
    """T returned by the rank test."""
    cfg = cfg_of(m, pct)
    return rank_test(cfg, U, noise(cfg, Y, s))[0]


def main():
    """Run all checks and write m8_gaps.json."""
    result = {}
    with mp.Pool(8) as p:
        for m in (1, 2):
            U, Y = experiments(cfg_of(m, 0.1))
            for s in REAL:
                mesh = {f"{q:g}": T_est(m, q, s, U, Y) for q in GRID}
                lo = max([q for q in GRID if all(mesh[f"{r:g}"] == 2 for r in GRID if r <= q)], default=0.0)
                hi = min([q for q in GRID if q > lo], default=None)
                while hi is not None and hi - lo > 0.01:
                    md = 0.5 * (lo + hi)
                    lo, hi = (md, hi) if T_est(m, md, s, U, Y) == 2 else (lo, md)
                result[f"rank|m{m}|{s}"] = {"T_by_level_pct": mesh, "max_pct_with_T2": lo}
                print("rank", m, s, mesh, round(lo, 3), flush=True)
            result[f"rank|m{m}|worst_pct"] = min(result[f"rank|m{m}|{s}"]["max_pct_with_T2"] for s in REAL)
            for pct in LEVELS[m]:
                cfg = cfg_of(m, pct)
                for s in REAL:
                    c = predictor_set(cfg, U, noise(cfg, Y, s), p, only_lp=True)
                    result[f"orthants|m{m}|{pct:g}|{s}"] = [{"status": q["status"], "bounded": q["bounded"]} for q in c]
                    print("orthants", m, pct, s, [q["status"] for q in c], flush=True)
            cfg = cfg_of(m, 0.1)
            for s in REAL:
                c = predictor_set(cfg, U, noise(cfg, Y, s), p, T=3, only_lp=True)
                result[f"T3|m{m}|{s}"] = [{"status": q["status"], "bounded": q["bounded"]} for q in c]
                print("T3", m, s, [q["status"] for q in c], flush=True)
    o = [q for k, v in result.items() if k.startswith("orthants") for q in v]
    result["a_only_orthant_in_all"] = all(q["status"].get("optimal") == 1 and set(q["status"]) <= {"optimal", "empty"} for q in o)
    result["T3_no_bounded_in_all"] = all(not q["bounded"] for k, v in result.items() if k.startswith("T3") for q in v)
    os.makedirs(RES, exist_ok=True)
    file_path, k = os.path.join(RES, "m8_gaps.json"), 1
    while os.path.exists(file_path):
        k += 1
        file_path = os.path.join(RES, f"m8_gaps_{k}.json")
    with open(file_path, "x", encoding="utf-8") as f:
        json.dump(result, f, indent=1)
    print("saved", file_path, result["a_only_orthant_in_all"], result["T3_no_bounded_in_all"], result["rank|m1|worst_pct"], result["rank|m2|worst_pct"], flush=True)


if __name__ == "__main__":
    main()
