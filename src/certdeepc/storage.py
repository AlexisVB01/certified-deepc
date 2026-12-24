"""Storage of data, explicit laws and predictor sets in npz files (no pickles), and the memory matrices W of the published certificates."""
import functools
import json
import os

import numpy as np


def _json(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return o.item()
    return str(o)


def save_case(path, U, Y, v, rel, law, sets=None):
    """Write the data U, Y (noisy outputs), noise level v, regularization rel, explicit law and, optionally, the per-output predictor sets to an npz file."""
    out = {"U": np.asarray(U), "Y": np.asarray(Y), "v": np.float64(v), "rel": np.float64(rel)}
    meta = {"law": {}, "regions": [], "sets": []}
    for k, x in law.items():
        if k in ("cfg", "regions", "case"):
            continue
        if isinstance(x, np.ndarray):
            out["law_" + k] = x
        else:
            meta["law"][k] = x
    for i, g in enumerate(law["regions"]):
        m = {}
        for k, x in g.items():
            if k == "V":
                continue
            if isinstance(x, np.ndarray):
                out[f"region{i}_{k}"] = x
            else:
                m[k] = x
        meta["regions"].append(m)
    for i, s in enumerate(sets or []):
        m = {}
        for k, x in s.items():
            if isinstance(x, np.ndarray):
                out[f"set{i}_{k}"] = x
            else:
                m[k] = x
        meta["sets"].append(m)
    out["meta_json"] = np.array(json.dumps(meta, default=_json))
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = f"{path}.{os.getpid()}.npz"
    np.savez_compressed(tmp, **out)
    os.replace(tmp, path)


def load_case(path, cfg, build):
    """Case, explicit law and predictor sets (or None) from an npz file written by save_case; build(U, Y, v, rel) returns the case object."""
    d = np.load(path)
    meta = json.loads(str(d["meta_json"]))
    cs = build(d["U"], d["Y"], float(d["v"]), float(d["rel"]))
    law = {"cfg": cfg, **meta["law"], "case": cs}
    regs = [dict(m) for m in meta["regions"]]
    sets = [dict(m) for m in meta["sets"]]
    for k in d.files:
        if k.startswith("law_"):
            law[k[4:]] = d[k]
        elif k.startswith("region"):
            i, key = k[6:].split("_", 1)
            regs[int(i)][key] = d[k]
        elif k.startswith("set"):
            i, key = k[3:].split("_", 1)
            sets[int(i)][key] = d[k]
    for g in regs:
        if "active" in g:
            g["active"] = tuple(int(a) for a in g["active"])
    law["regions"] = regs
    return cs, law, (sets or None)


@functools.lru_cache(maxsize=1)
def _published():
    from .config import ROOT
    with open(os.path.join(ROOT, "results", "W_published.json"), encoding="utf-8") as f:
        return json.load(f)


def published_W(key):
    """{"W", "t"} of a certificate that was published with its W (results/W_published.json), or None. With CERTDEEPC_DESIGN=1 (or CERTDEEPC_RECOMPUTE=1) always None: every W is proposed again."""
    if "1" in (os.environ.get("CERTDEEPC_DESIGN"), os.environ.get("CERTDEEPC_RECOMPUTE")):
        return None
    return _published().get(key)


def proposals(key, design):
    """The single rule for W in this repository: (W, t, origin) to verify, in this order. A certificate published with its W keeps it while it is valid; W is designed by eq. (8) only
    if none was published, or if the published one gives no certificate (the caller stops at the first W that gives one). design() returns (W or None, t, ...)."""
    q = published_W(key) if key else None
    if q:
        yield np.array(q["W"]), q["t"], "published"
    yield (*design()[:2], "design")


def matrices(d, key=""):
    """Memory matrices W and Lyapunov matrices P of a nested result, {path of keys: array}. The levels of the path are joined by '/'."""
    out = {}
    for k, x in (d.items() if isinstance(d, dict) else enumerate(d) if isinstance(d, (list, tuple)) else ()):
        q = f"{key}/{k}" if key else str(k)
        if k == "W" and x is not None and not isinstance(x, dict):
            out[q] = np.array(x, dtype=float)
        elif k == "P" and isinstance(x, (list, tuple)) and len(x) and np.ndim(x[0]) == 2:
            out.update({f"{q}/{i}": np.array(y, dtype=float) for i, y in enumerate(x)})
        elif isinstance(x, (dict, list, tuple)):
            out.update(matrices(x, q))
    return out


def save_matrices(json_path, d):
    """W (or P) of every certificate of results/.../<name>.json in results/.../matrices/<name>.npz, so that each printed number can be verified without repeating the design."""
    m = matrices(d)
    if m:
        folder = os.path.join(os.path.dirname(json_path), "matrices")
        os.makedirs(folder, exist_ok=True)
        np.savez_compressed(os.path.join(folder, os.path.basename(json_path)[:-5] + ".npz"), **m)
    return len(m)
