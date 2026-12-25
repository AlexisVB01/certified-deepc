"""Compares the certificates of a repeated run with the stored ones: level c, certified set, ultimate level and noise ceiling, by file and certificate.
Usage: python compare_runs.py <name> <folder of the reference> <folder of the repeated run> [<reference> <repeated> ...]
Writes results/<name>.json: {file: {certificate: [reference, repeated]}}. The published sets are {U <= 0.995 c}: a certificate is reproduced if the new c is at least 0.995 times the reference.
The repeated run is made with CERTDEEPC_RESULTS (one output) or CERTDEEPC_RESULTS_MIMO (two outputs) set to an empty folder, and with CERTDEEPC_MARGIN=1e-6 for strict_threshold.json.
"""
import glob
import json
import os
import sys

from certdeepc.config import ROOT

VALUES = ("c", "certified", "area", "over_X0", "window_fraction", "fraction", "c_min_over_c", "v_max")


def values(d, path=""):
    """(certificate/quantity, value) of a nested result; the levels tried in the search of a ceiling are in its history."""
    if isinstance(d, dict):
        for k, x in d.items():
            if k in VALUES and isinstance(x, (int, float)):
                yield f"{path}/{k}"[1:], float(x)
            else:
                yield from values(x, f"{path}/{k}")
    elif isinstance(d, list) and path.endswith("history"):
        for h in d:
            if len(h) > 3 and isinstance(h[3], (int, float)):
                yield f"{path}/{h[0]:.6g}/c"[1:], float(h[3])


def files(folder):
    """{name without the order of its parts: path} of the results of a folder."""
    return {"_".join(sorted(os.path.basename(p)[:-5].split("_"))): p for p in glob.glob(os.path.join(folder, "*.json"))}


def load(path):
    """Quantities of a result file."""
    with open(path, encoding="utf-8") as f:
        return dict(values(json.load(f)))


def compare(reference, repeated):
    """{file: {certificate: [reference, repeated]}} for the files that both folders have."""
    a, b, out = files(reference), files(repeated), {}
    for k in sorted(set(a) & set(b)):
        x, y = load(a[k]), load(b[k])
        q = {i: [x[i], y[i]] for i in y if i in x}
        if q:
            out[os.path.basename(a[k])[:-5]] = q
    return out


def summary(result):
    """Certificates compared, the lost ones and the largest relative change of c."""
    c = [(f, k, *v) for f, q in result.items() for k, v in q.items() if k == "c" or k.endswith("/c")]
    lost = [x for x in c if x[3] < 0.995 * x[2]]
    return len(c), lost, max(c, key=lambda x: abs(x[3] - x[2]) / max(abs(x[2]), 1e-9))


if __name__ == "__main__":
    name, folders, result = sys.argv[1], sys.argv[2:], {}
    for i in range(0, len(folders), 2):
        result.update(compare(folders[i], folders[i + 1]))
    n, lost, worst = summary(result)
    print(f"{sum(len(q) for q in result.values())} quantities, {n} levels c, {len(lost)} below 0.995 times the reference; largest change of c: {worst}")
    for x in lost:
        print("below the margin:", *x)
    with open(os.path.join(ROOT, "results", name + ".json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(result, f, indent=1)
