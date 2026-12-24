"""Figure of the certified fraction of the domain against the noise bound, from stored results: order 2 and order 3 (full W, vertices), two outputs m = 2 and m = 1 (full W, ellipsoids); DeePC and the saturated linear law.
Usage: python fig_curves.py
"""
import glob
import json
import os
import re

import numpy as np

from certdeepc.config import RESULTS
from certdeepc.plotting import AQUA, BLUE, COL, INK_2, ORANGE, add_grid, plt_, save_figure

MIMO = os.environ.get("CERTDEEPC_RESULTS_MIMO", os.path.join(os.path.dirname(RESULTS), "two_outputs"))


def load(path):
    """Content of a result file."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def curves():
    """{example: {noise in %: [fraction of every law and realization]}}; 0 where there is no certificate."""
    r = {"order 2": {}, "order 3": {}, "two outputs, $m=2$": {}, "two outputs, $m=1$": {}}
    add = lambda n, v, x: r[n].setdefault(round(float(v), 3), []).append(float(x or 0.0))
    for k, e in load(os.path.join(RESULTS, "curve_order2.json")).items():
        add("order 2", k.split("|")[0], e.get("window_fraction", 0.0) if e["c"] > 0 else 0.0)
    for f in glob.glob(os.path.join(RESULTS, "vertices3_full_v*_q768.json")):
        d = load(f)
        for nb in ("DeePC", "s1"):
            add("order 3", d["v_pct"], d[nb].get("window_fraction", 0.0) if d[nb]["c"] > 0 else 0.0)
    for k, e in load(glob.glob(os.path.join(RESULTS, "w1_table3_v0.005_*fullv*.json"))[0]).items():
        if k.endswith("full|vertices"):
            add("order 3", 0.1, e.get("window_fraction", 0.0))
    for k, e in load(os.path.join(RESULTS, "curve_order3.json")).items():
        add("order 3", k.split("|")[0], e.get("window_fraction", 0.0) if e["c"] > 0 else 0.0)
    for f in glob.glob(os.path.join(MIMO, "m6_base.json")) + glob.glob(os.path.join(MIMO, "m6_ceiling_*.json")):
        for k, e in load(f).items():
            if re.match(r"[\d.]+\|\d+\|(DeePC|linear)\|", k):
                add("two outputs, $m=2$", k.split("|")[0], e.get("fraction", 0.0))
    for f in glob.glob(os.path.join(MIMO, "m3_ceiling*.json")):
        for k, e in load(f).items():
            for nb in ("DeePC", "linear"):
                if isinstance(e.get(nb), dict):
                    add("two outputs, $m=1$", k.split("|")[0], e[nb].get("fraction", 0.0))
    return r


if __name__ == "__main__":
    plt, r = plt_(), curves()
    fig, ax = plt.subplots(figsize=(COL, 2.35), layout="constrained")
    for (n, d), c, m in zip(r.items(), (BLUE, ORANGE, AQUA, INK_2), "os^D"):
        x = sorted(d)
        lo, md, hi = ([100 * f(d[v]) for v in x] for f in (min, np.median, max))
        ax.fill_between(x, lo, hi, color=c, alpha=0.18, lw=0)
        ax.plot(x, md, color=c, marker=m, ms=3.2, lw=1.3, label=n)
        print(n, {v: (round(min(d[v]), 3), round(float(np.median(d[v])), 3), round(max(d[v]), 3), len(d[v])) for v in x})
    ax.axhline(30, color=INK_2, lw=0.8, ls=":")
    ax.set_xscale("log")
    ax.set_xticks([0.05, 0.1, 0.2, 0.5, 1, 2, 3.5], ["0.05", "0.1", "0.2", "0.5", "1", "2", "3.5"])
    ax.minorticks_off()
    ax.set_xlabel(r"noise bound $\bar v$ (% of $\bar y$)")
    ax.set_ylabel(r"certified fraction (%)")
    ax.set_ylim(0, 100)
    add_grid(ax)
    fig.legend(ncol=2, frameon=False, loc="outside upper center", handlelength=1.6, columnspacing=1.6)
    save_figure(fig, "curves")
