"""Storage of data, explicit laws and predictor sets in npz files (no pickles)."""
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
        if k in ("cfg", "regions"):
            continue
        if isinstance(x, np.ndarray):
            out["law_" + k] = x
        else:
            meta["law"][k] = x
    for i, g in enumerate(law["regions"]):
        m = {}
        for k, x in g.items():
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
    law = {"cfg": cfg, **meta["law"]}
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
