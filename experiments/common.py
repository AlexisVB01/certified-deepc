"""Shared helpers of the experiments: results written without overwriting, stored laws (results/laws) and a local cache of cases and networks per realization."""
import json
import multiprocessing as mp
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "16")
import numpy as np

from certdeepc import config as C
from certdeepc.config import ORDER2, ORDER3
from certdeepc.data import experiments, noise
from certdeepc.deepc import Case, explicit_law, prepare
from certdeepc.laws import from_json, train
from certdeepc.predictor_set import predictor_set
from certdeepc.storage import load_case, save_case, save_matrices

CACHE = os.path.join(C.CACHE, "single_output")
LAWS = os.path.join(C.ROOT, "results", "laws", "single_output")
RECOMPUTE = os.environ.get("CERTDEEPC_RECOMPUTE", "0") == "1"


def _j(o):
    return o.tolist() if hasattr(o, "tolist") else str(o)


def save(name, d):
    """Write results/<name>.json; if it exists, <name>_2.json, ..."""
    os.makedirs(C.RESULTS, exist_ok=True)
    k, file_path = 1, os.path.join(C.RESULTS, name + ".json")
    while os.path.exists(file_path):
        k += 1
        file_path = os.path.join(C.RESULTS, f"{name}_{k}.json")
    with open(file_path, "x", encoding="utf-8") as f:
        json.dump(d, f, indent=1, default=_j)
    save_matrices(file_path, d)
    print("saved", os.path.basename(file_path), flush=True)
    return file_path


def read(name):
    """Latest version of a result."""
    k, file_path = 1, os.path.join(C.RESULTS, name + ".json")
    while os.path.exists(os.path.join(C.RESULTS, f"{name}_{k + 1}.json")):
        k += 1
        file_path = os.path.join(C.RESULTS, f"{name}_{k}.json")
    with open(file_path, encoding="utf-8") as f:
        return json.load(f)


def cache_key(cfg, v, seed, extra=""):
    """Cache file name of a configuration, noise level and realization."""
    b = ("o3" if cfg.T == 3 else "o2") + f"_y{cfg.y_inf:g}_{cfg.y_max:g}_u{cfg.u_max:g}_q{cfg.q_e}" + ("_nobounds" if cfg.without_y_bounds else "")
    b += (f"_p{cfg.A[0, 0]:g}" if cfg.A[0, 0] != 1.2 else "") + (f"_N{cfg.N}" if cfg.N != 10 else "")
    return b + (f"_v{v:g}_s{seed}" if v > 0 else "_exact") + extra


def case(cfg, v=0.0, seed=None, q_e=None, use_hull=True):
    """(case, explicit law): from results/laws if stored there (unless CERTDEEPC_RECOMPUTE=1), else from the local cache, else computed and cached. use_hull=False: laws stored without the vertices of the regions (file names ending in _sc)."""
    key = cache_key(cfg, v, seed, "" if use_hull else "_sc")
    build = lambda U, Y, v_, rel: Case(cfg, U, Y, v_, None, rel)
    for d in ((CACHE,) if RECOMPUTE else (LAWS, CACHE)):
        p = os.path.join(d, key + ".npz")
        if os.path.exists(p):
            return load_case(p, cfg, build)[:2]
    cs = prepare(cfg, v, seed, None, q_e or ((12 if cfg.T == 2 else 24) if v == 0 else None))
    law = explicit_law(cs, vertices=use_hull)
    save_case(os.path.join(CACHE, key + ".npz"), cs.U, cs.Y, v, cfg.lambda_rel if v > 0 else 0.0, law)
    return cs, law


def net(cfg, v=0.0, seed=None, widths=(), rng_seed=1, q_e=None, use_hull=True):
    """Trained network: from results/laws if stored there (unless CERTDEEPC_RECOMPUTE=1), else trained and cached as JSON."""
    name = cache_key(cfg, v, seed, "" if use_hull else "_sc") + "_net_" + ("x".join(map(str, widths)) or "sat") + f"_s{rng_seed}.json"
    file_path = os.path.join(LAWS, name)
    if RECOMPUTE or not os.path.exists(file_path):
        file_path = os.path.join(CACHE, name)
        if not os.path.exists(file_path):
            os.makedirs(CACHE, exist_ok=True)
            cs, law = case(cfg, v, seed, q_e, use_hull)
            R = train(cs, law, widths, rng_seed)
            with open(file_path, "w", encoding="utf-8") as f:
                json.dump(R, f, default=_j)
    with open(file_path, encoding="utf-8") as f:
        return from_json(json.load(f))


def t_case(a):
    """Worker: build one case."""
    case(*a[:3], **(a[3] if len(a) > 3 else {}))
    return a[1:3]


def t_net(a):
    """Worker: train one network."""
    net(*a[:5], **(a[5] if len(a) > 5 else {}))
    return a[1:5]


def prepare_all(cases, nets, processes=7):
    """Build the cases in parallel, then train the missing networks."""
    with mp.Pool(min(processes, max(len(cases), 1))) as p:
        for r in p.imap_unordered(t_case, cases, chunksize=1):
            print("case", r, flush=True)
    if nets:
        with mp.Pool(min(processes, len(nets))) as p:
            for r in p.imap_unordered(t_net, nets, chunksize=1):
                print("net", r, flush=True)


def predictor_set_of(cfg, v, seed):
    """Predictor set of a realization at noise level v."""
    U, Y = experiments(cfg)
    return predictor_set(cfg, U, noise(Y, v, seed), v, cfg.f_true)


def thread1():
    """Pool initializer: one BLAS thread per worker."""
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = "1"


def pool(n=None):
    """Process pool with the configured number of workers."""
    return mp.Pool(n or C.PROCESSES)


def short(d, keys):
    """Subset of a result dict for printing."""
    return {k: (round(d[k], 5) if isinstance(d.get(k), float) else d.get(k)) for k in keys if k in d}


__all__ = ["np", "C", "ORDER2", "ORDER3", "save", "read", "case", "net", "prepare_all", "predictor_set_of", "pool", "short", "thread1", "experiments", "noise", "predictor_set"]
