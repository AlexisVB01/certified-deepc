"""Online measurement noise (Proposition 1) with p outputs and m inputs: vb = v_on = 0.1 % per channel; dbar_j capped at 2 ubar_j.
Cells in (xi, y', d'), one multiplier per output and per input; U+ <= U - alpha |xi|^2 + mu |dbar|^2.
Usage: python mimo_online.py 1 | 2 [seeds]
"""
import os
import sys
import time

from certdeepc.mimo.two_inputs import case2, saved, np, pi_of, net2, regs_of
from certdeepc.storage import proposals
import mimo_laws as m3
import multiprocessing as mp
from certdeepc.deepc import U_fun, samples
from certdeepc.optim import cheb_solid, row_norm
from certdeepc.online_noise import _DomXi, t_mar, t_mu, t_last
from certdeepc.forms import exact_forms, form_U
from certdeepc.verification import origin_margin
from certdeepc.mimo.ellipsoids import MARGIN_MIN, DomainE, bound, design_W, fraction, pieces, t_bound
from mimo_minimal import case
from mimo_laws import save
from certdeepc.mimo.core import ConfigM

ALPHAS = (0.1, 0.25, 0.4, 0.55, 0.7, 0.85)


def t_dom(a):
    """DeePC law: smallest U on region g where a measured window can leave facet h of X_d."""
    h, d, slack, g, cfg, DW = a
    D, dx = cfg.D, _DomXi(cfg)
    dx.cfg, dx.DW = cfg, DW
    F, b = row_norm(np.vstack([g["F"], cfg.F_box, -h]), np.r_[g["b"], cfg.b_box, slack - d])
    _, rad, b = cheb_solid(F, b)
    if rad <= 0:
        return np.inf
    return bound(dx, form_U(g, DW, D), F, b)


def certify(pool, cs, law, set_kind, R, W, von):
    """Certificate with online noise for one law."""
    t0, cfg, regs = time.time(), cs.cfg, regs_of(R, exact_forms(law))
    om, nu = np.tile(von, cfg.T), cfg.nu
    dbar = np.max([np.abs(np.atleast_2d(g["k"])[:, nu:]) @ om for g in regs], axis=0)
    gains, dbar = dbar, np.minimum(dbar, 2 * np.array(cfg.ub))
    cd = np.inf
    if R is None:
        ts = [(h, d, float(np.abs(h[nu:]) @ om), g, cfg, W) for h, d in zip(law["hk"], law["dk"]) if np.abs(h[nu:]) @ om > 1e-12 and not np.any(np.all(np.abs(cfg.F_box - h / np.linalg.norm(h)) < 1e-6, axis=1)) for g in law["regions"]]
        cd = min(pool.map(t_dom, ts, chunksize=20))
    dm0, dm = DomainE(cfg, set_kind, W, cs), DomainE(cfg, set_kind, W, cs, dbar=dbar)
    rs = pieces(law, regs, dm, diagonal=R is None)
    cell_list = [c for r in rs for c in r["cell_list"]]
    a_or = min(origin_margin(dm0, c["M0"]) for r in pieces(law, regs, dm0, diagonal=R is None) for c in r["cell_list"] if c["orig"])
    cY, cI = min(r["c_Y"] for r in rs), min(r["c_I"] for r in rs)
    c = 0.995 * min(cY, cI, cd)
    result = {"v_on": von, "dbar": dbar, "dbar_by_gains": gains, "cells": len(cell_list), "alpha_origin_without_d": a_or, "c_Y": cY, "c_I": cI, "c_by_domain_of_law": cd}
    cu, best_q, den = np.array(pool.map(t_bound, [(x, dm) for x in cell_list], chunksize=2)), None, []
    hist = []
    for _ in range(12):
        den, best_q = [x for x, q in zip(cell_list, cu) if q <= c], None
        if not den:
            return {**result, "certified": False, "c": c, "reason": "no cell in {U <= c}", "history": hist, "time_s": round(time.time() - t0, 1)}
        for fr in ALPHAS:
            al = fr * a_or
            mus = pool.map(t_mu, [(x, dm, c, al) for x in den], chunksize=1)
            if not np.all(np.isfinite(mus)):
                hist.append((c, fr, "without mu", int(np.sum(~np.isfinite(mus)))))
                continue
            mu_d2 = 1.25 * max(mus) + 1e-8
            ci = max(pool.map(t_last, [(g, cfg, dm.DW, al, mu_d2) for g in law["regions"]], chunksize=2))
            hist.append((c, fr, float(mu_d2), float(ci)))
            if best_q is None or ci < best_q["c_inv"]:
                best_q = {"alpha": al, "fraction_alpha": fr, "mu_dbar2": mu_d2, "mu": mu_d2 / float(dbar @ dbar), "c_inv": ci}
        if best_q is not None and best_q["c_inv"] < 0.9 * c:
            break
        c *= 0.8
    else:
        return {**result, "certified": False, "c": c, "best_q": best_q, "history": hist, "time_s": round(time.time() - t0, 1)}
    mg = np.array(pool.map(t_mar, [(x, dm, c, best_q["alpha"], best_q["mu_dbar2"]) for x in den], chunksize=1))
    cmin = 1.001 * best_q["c_inv"]
    result.update({"certified": bool(mg.min() > MARGIN_MIN and cmin < c), "c": c, "c_min": cmin, "c_min_over_c": cmin / c, **best_q, "cells_inside": len(den), "margin_LMI_min": float(mg.min()), "fraction": fraction(law, c, W)[0], "history": hist, "time_s": round(time.time() - t0, 1)})
    return result


def simulate(cfg, law, R, W, c, cmin, von, mode, n=10000, steps=100):
    """True plant; a measurement keeps its noise while it is in the window. uniform: U(-v_on, v_on). adverse: +-v_on with, per output, the sign that
    most increases U at the first step where that measurement acts, chosen among the 2^p combinations.
    """
    rng, UU, pol, von = np.random.default_rng(401), U_fun(law, W), pi_of(R, law), np.array(von)
    X = samples(law, 80000, np.random.default_rng(301), 0.3)
    X = X[UU(X) <= c][:n]
    n, m, p, nu = len(X), cfg.m, cfg.p, cfg.nu
    uni = lambda: rng.uniform(-1, 1, (n, p)) * von
    signs = np.array(np.meshgrid(*[(1.0, -1.0)] * p)).reshape(p, -1).T
    E = np.hstack([uni() if mode == "uniform" else von * rng.choice([-1.0, 1.0], (n, p)) for _ in range(cfg.T)])
    x, ymax, F0 = X @ cfg.S_x.T, np.tile(cfg.yb, cfg.T), cfg.F_true
    vy, vu, sc, sm, inside, outside = (np.zeros(n, bool) for _ in range(6))
    t_in, nodef, errmax = np.full(n, -1), 0, np.zeros(m)

    def measure(X, E):
        return np.hstack([X[:, :nu], np.clip(X[:, nu:] + E, -ymax, ymax)])
    for k in range(steps):
        u = pol(measure(X, E))
        nodef += int(np.isnan(u).sum())
        u = np.nan_to_num(u)
        errmax = np.maximum(errmax, np.nanmax(np.abs(u - pol(X)), 0))
        y = x @ cfg.C.T
        x, X = x @ cfg.A.T + u @ cfg.B.T, X @ cfg.SH.T + u @ cfg.EU.T + y @ cfg.EY.T
        if mode == "uniform":
            e = uni()
        else:
            best_q, e = np.full(n, -np.inf), np.zeros((n, p))
            for s in signs:
                es = np.tile(s * von, (n, 1))
                us = np.nan_to_num(pol(measure(X, np.hstack([E[:, p:], es]))))
                v = UU(X @ cfg.SH.T + us @ cfg.EU.T + (X @ F0.T) @ cfg.EY.T)
                g = v > best_q
                best_q[g], e[g] = v[g], es[g]
        E = np.hstack([E[:, p:], e])
        Un = UU(X)
        vy |= np.any(np.abs(y) > np.array(cfg.yb) + 1e-9, axis=1)
        vu |= np.any(np.abs(u) > np.array(cfg.ub) + 1e-9, axis=1)
        sc |= ~(Un <= c + 1e-9)
        sm |= inside & ~(Un <= cmin + 1e-9)
        new = ~inside & (Un <= cmin)
        t_in[new] = k + 1
        inside |= new
    del outside
    return {"trajectories": n, "steps": steps, "violates_y": int(vy.sum()), "violates_u": int(vu.sum()), "exits_of_c": int(sc.sum()), "exits_of_c_min_after_enter": int(sm.sum()), "no_enter": int(np.sum(~inside)), "step_of_input_max": int(t_in.max()), "U_max_final": float(Un.max()), "law_undefined": nodef, "error_u_max": errmax}


def online_case(p, cs, law, set_kind, R, key=None):
    """Certificate and simulations of one law."""
    for W, t, origin in proposals(key, lambda: design_W(law, set_kind, R, n=60000)):
        e = certify(p, cs, law, set_kind, R, W, cs.cfg.vb)
        if e["certified"]:
            break
    e.update({"W": W, "t": t, "W_from": origin})
    if e["certified"]:
        for md in ("uniform", "adverse"):
            e[md] = simulate(cs.cfg, law, R, W, e["c"], e["c_min"], cs.cfg.vb, md)
    return e


if __name__ == "__main__":
    m, ss, result = int(sys.argv[1]), [int(x) for x in sys.argv[2:]] or [401, 402, 403], {}
    m3.law_of = pi_of
    with mp.Pool(8) as p:
        LAW = [("DeePC", None, 0), ("linear", (), 1), ("4x4", (4, 4), 1)]
        for group in ([LAW] if m == 1 else [LAW[1:], LAW[:1]]):
          for s in ss:
            cs, law, set_kind = case(ConfigM(), s, None) if m == 1 else case2(0.1, s)
            for nb, a, r in group:
                file_path = f"m7_m{m}_{s}_{nb}_{r}" + "_design" * (os.environ.get("CERTDEEPC_DESIGN") == "1")
                R = None if r == 0 else (m3.net((s, nb, a, r)) if m == 1 else net2((s, nb, a, r)))
                e = saved(file_path, online_case, p, cs, law, set_kind, R, f"m7|{m}|{s}|{nb}|{r}")
                result[f"{s}|{nb}|{r}"] = e
                print(s, nb, r, {k: e.get(k) for k in ("certified", "dbar", "cells", "cells_inside", "c_Y", "c_by_domain_of_law", "c", "c_min", "c_min_over_c", "fraction", "alpha", "margin_LMI_min", "time_s", "uniform", "adverse")}, e["history"][-6:] if not e["certified"] else "", flush=True)
                if e["time_s"] > 3600:
                    print("critical check: more than 1 h")
                    raise SystemExit
    save(f"m7_online_m{m}", result)
