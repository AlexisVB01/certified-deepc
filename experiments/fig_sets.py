"""Figure of the certified sets in the state plane, order 2, from stored certificates: X_0; exact data with diagonal W; 0.1 % noise (saturated linear law, full W, vertices,
realization 401); ellipse of the certificate of [ZCX] with our bounds (maximum area, margin 1e-7); true-plant trajectories from the edge of the noisy-data set.
Usage: python fig_sets.py
"""
import json
import os

from common import ORDER2, case, np, net
from certdeepc.config import RESULTS
from certdeepc.deepc import U_fun, area_X0, state_area
from certdeepc.plotting import AQUA, BLUE, COL, GRAY, INK, INK_2, closed, plt_, add_grid
from certdeepc.plant import step_windows
from certdeepc.laws import law_of
from memory_matrix import samples_Sc

plt = plt_()
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
                     "pdf.fonttype": 42, "ps.fonttype": 42})
OUT = os.path.join(os.path.dirname(RESULTS), "figures")
V = 0.004


def ellipse(P, S):
    """Projection to the state plane of {xi'P xi <= 1}."""
    Q = S @ np.linalg.inv(P) @ S.T
    th = np.linspace(0, 2 * np.pi, 300)
    return (np.linalg.cholesky(Q) @ np.array([np.cos(th), np.sin(th)])).T


if __name__ == "__main__":
    cfg = ORDER2()
    a0, p0 = area_X0(cfg)
    cs0, _ = case(cfg)
    a_ex, p_ex = state_area(cs0, 1e4)
    cs, law = case(cfg, V, 401)
    e = json.load(open(os.path.join(RESULTS, "w1_table2.json"), encoding="utf-8"))["401|sat|full|vertices"]
    W = np.array(e["W"])
    a_r, p_r = state_area(cs, e["c_cert"], W)
    z = json.load(open(os.path.join(RESULTS, "comparison_zcx_m1e-07.json"), encoding="utf-8"))["res"]["s1"]["bounds_area"]
    p_z = ellipse(np.array(z["P"]), cfg.S_x)

    R = net(cfg, V, 401, (), 1)
    X = samples_Sc(law, e["c_cert"], W, 4000)
    Uw = U_fun(law, W)(X)
    X = X[np.argsort(-Uw)]
    x0 = X @ cfg.S_x.T
    chosen = [int(np.argmax(x0 @ np.array([np.cos(a), np.sin(a)]))) for a in np.deg2rad([20, 110, 200, 290])]
    X = X[chosen].copy()
    pol, x, xs = law_of(R, law), X @ cfg.S_x.T, []
    for _ in range(40):
        xs.append(x.copy())
        x, X, _ = step_windows(cfg, x, X, pol(X))
    xs = np.array(xs)

    fig, ax = plt.subplots(figsize=(COL, 1.5), layout="constrained")
    h = [ax.fill(*closed(p0).T, color="#ececec", lw=0)[0]]
    h += ax.plot(*closed(p_ex).T, color=INK_2, lw=1.1, ls=":")
    h += ax.plot(*closed(p_r).T, color=BLUE, lw=1.5)
    h += ax.plot(*np.vstack([p_z, p_z[:1]]).T, color=AQUA, lw=1.2, ls="-.")
    for i in range(xs.shape[1]):
        q = ax.plot(xs[:, i, 0], xs[:, i, 1], color=GRAY, lw=0.8, marker="o", ms=1.6, zorder=1)
        ax.plot(xs[0, i, 0], xs[0, i, 1], "o", color=INK, ms=3.2, zorder=5)
    h += q
    for s in (-cfg.y_max, cfg.y_max):
        b = ax.axvline(s, color=INK, ls="-", lw=0.6)
    h.append(b)
    ax.set_xlabel(r"$x_1=y$")
    ax.set_ylabel(r"$x_2$")
    ax.set_xlim(-4.6, 4.6)
    ax.set_ylim(-3.0, 3.0)
    ax.set_yticks([-2, 0, 2])
    add_grid(ax)
    et = [r"$\mathcal{X}_0$", "exact data,\n" + rf"diag. $W$ ({a_ex / a0:.2f})", r"$\bar v=0.1\,\%$," + "\n" + rf"full $W$ ({a_r / a0:.2f})",
          f"ZCX, exact\ndata ({z['over_X0']:.2f})", "true plant", r"$|y|\leq 4$"]
    fig.legend(h, et, loc="outside right center", ncol=1, frameon=False, handlelength=1.8, handletextpad=0.5, labelspacing=0.45, borderaxespad=0.1)
    os.makedirs(OUT, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"certified_sets.{ext}"), dpi=250)
    print("areas / X0: exact", a_ex / a0, "noise", a_r / a0, "(JSON", e["over_X0"], ") ZCX", z["over_X0"], "| |y|max traj", np.abs(xs[:, :, 0]).max())
