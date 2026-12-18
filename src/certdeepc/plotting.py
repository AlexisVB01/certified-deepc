"""Figure style (IEEE column width) and helpers."""
import os

import numpy as np
from scipy.spatial import ConvexHull

from .config import ROOT

BLUE, ORANGE, AQUA, INK, INK_2, GRAY = "#2a78d6", "#d97706", "#0f9d8a", "#1a1a1a", "#555555", "#b9b9b9"
COL, DOUBLE = 3.5, 7.16
FOLDER = os.path.join(ROOT, "results", "figures")


def plt_():
    """matplotlib.pyplot with the Agg backend and the paper style."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
                         "legend.fontsize": 7.5, "axes.titlelocation": "left", "lines.linewidth": 1.1, "axes.spines.top": False, "axes.spines.right": False})
    return plt


def add_grid(ax):
    """Light grid behind the data."""
    ax.grid(True, color="#e6e6e6", lw=0.6)
    ax.set_axisbelow(True)


def save_figure(fig, name):
    """Save a figure as PDF and PNG in results/figures."""
    os.makedirs(FOLDER, exist_ok=True)
    for e in ("pdf", "png"):
        fig.savefig(os.path.join(FOLDER, f"{name}.{e}"), dpi=200)


def closed(p):
    """Closed convex polygon through the points p (n, 2)."""
    p = np.array(p)
    v = p[ConvexHull(p, qhull_options="QJ").vertices]
    return np.vstack([v, v[:1]])


def ellipse(cfg, P):
    """Boundary (300, 2) of the projection of {xi'P xi <= 1} to the state plane."""
    th = np.linspace(0, 2 * np.pi, 300)
    return (np.linalg.cholesky(cfg.S_x @ np.linalg.inv(np.array(P)) @ cfg.S_x.T) @ np.array([np.cos(th), np.sin(th)])).T
