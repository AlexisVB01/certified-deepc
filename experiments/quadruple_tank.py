"""Quadruple-tank process (Johansson, 2000): linearized and ZOH-discretized model, observability indices and per-channel bounds.

Writes quadruple_tank.json next to this file. Needs only numpy and scipy.

    python quadruple_tank.py            # Ts = 5 s
    python quadruple_tank.py --Ts 3     # another sampling period

States are level deviations dh (cm), inputs pump-voltage deviations dv (V), outputs y = kc dh1, kc dh2 (V).
No certification is done here.
"""
import argparse
import datetime
import json
import os
import platform

import numpy as np
import scipy
from scipy.integrate import solve_ivp
from scipy.linalg import expm

SRC = {
    "johansson2000": "K. H. Johansson, 'The quadruple-tank process: a multivariable laboratory process with an adjustable zero', "
                     "IEEE Trans. Control Syst. Technol., 8(3):456-465, 2000, doi:10.1109/87.845876. Original tables not read here "
                     "(paywalled); values taken from the reproductions below.",
    "wafi2023": "Wafi and Widjiantoro, 'Distributed estimation with decentralized control for quadruple-tank process', "
                "arXiv:2304.04763v2, Tables 1-3 (parameters, operating points P-/P+, time constants), citing Johansson (2000).",
    "roinila2008": "T. Roinila, M. Vilkko, A. Jaatinen, 'Corrected mathematical model of quadruple tank process', 17th IFAC World Congress, "
                   "Seoul, 2008, p. 11678 ff., doi:10.3182/20080706-5-KR-1001.01979. Eqs. (1)-(6): nonlinear and linearized model. The error it "
                   "corrects is in Johansson's transfer matrix (k1, k2 swapped off the diagonal), not in the state-space model used here.",
    "johansson2000_text": "Johansson (2000), process description: 'The height of each tank is 20 cm and the diameter is about 6 cm' "
                          "(quoted from a search-engine excerpt of the paper, not read in the original).",
    "berberich2021": "J. Berberich, J. Koehler, M. A. Mueller, F. Allgoewer, 'Data-driven model predictive control with stability and robustness "
                     "guarantees', IEEE Trans. Autom. Control, 66(4):1702-1717, 2021, Sec. V (arXiv:1906.04679v3). Model: 'a linearized version "
                     "of the system from' T. Raff, S. Huber, Z. K. Nagy, F. Allgoewer, 'Nonlinear model predictive control of a four tank system: "
                     "an experimental stability study', IEEE CCA 2006, pp. 237-242. Sampling time not stated.",
    "this_script": "Computed by quadruple_tank.py from the values above.",
}

# Table 1 of wafi2023 (= Table I of Johansson 2000)
GEOM = dict(A1=28.0, A2=32.0, A3=28.0, A4=32.0, a1=0.071, a2=0.057, a3=0.071, a4=0.057, kc=0.50, g=981.0)
UNITS = dict(A1="cm^2", A2="cm^2", A3="cm^2", A4="cm^2", a1="cm^2", a2="cm^2", a3="cm^2", a4="cm^2", kc="V/cm", g="cm/s^2")
# Table 2 of wafi2023 (= Table II of Johansson 2000); T_pub from Table 3
OP = {
    "P-": dict(h=[12.4, 12.7, 1.8, 1.4], v=[3.00, 3.00], k=[3.33, 3.35], gamma=[0.70, 0.60], T_pub=[62, 90, 23, 30],
               phase="minimum phase (gamma1 + gamma2 = 1.30 > 1)"),
    "P+": dict(h=[12.6, 13.0, 4.8, 4.9], v=[3.15, 3.15], k=[3.14, 3.29], gamma=[0.43, 0.34], T_pub=[63, 91, 39, 56],
               phase="non-minimum phase (gamma1 + gamma2 = 0.77 < 1)"),
}
H_TANK = 20.0  # cm, johansson2000_text
# Berberich et al. (2021), Sec. V, discrete time, as printed
BERB = dict(A=[[0.921, 0, 0.041, 0], [0, 0.918, 0, 0.033], [0, 0, 0.924, 0], [0, 0, 0, 0.937]],
            B=[[0.017, 0.001], [0.001, 0.023], [0, 0.061], [0.072, 0]], C=[[1, 0, 0, 0], [0, 1, 0, 0]])


def continuous(op):
    """Johansson's linearization: A, B, C, D and the time constants T_i = (A_i/a_i) sqrt(2 h_i^0 / g)."""
    G = GEOM
    Ar = [G["A1"], G["A2"], G["A3"], G["A4"]]
    ar = [G["a1"], G["a2"], G["a3"], G["a4"]]
    T = [Ar[i] / ar[i] * np.sqrt(2 * op["h"][i] / G["g"]) for i in range(4)]
    (k1, k2), (g1, g2) = op["k"], op["gamma"]
    A = np.array([[-1 / T[0], 0, Ar[2] / (Ar[0] * T[2]), 0],
                  [0, -1 / T[1], 0, Ar[3] / (Ar[1] * T[3])],
                  [0, 0, -1 / T[2], 0],
                  [0, 0, 0, -1 / T[3]]])
    B = np.array([[g1 * k1 / Ar[0], 0], [0, g2 * k2 / Ar[1]], [0, (1 - g2) * k2 / Ar[2]], [(1 - g1) * k1 / Ar[3], 0]])
    C = np.array([[G["kc"], 0, 0, 0], [0, G["kc"], 0, 0]])
    return A, B, C, np.zeros((2, 2)), np.array(T)


def zoh(A, B, Ts):
    """Exact zero-order-hold discretization."""
    n, m = B.shape
    M = expm(np.block([[A, B], [np.zeros((m, n + m))]]) * Ts)
    return M[:n, :n], M[:n, n:]


def obs_indices(A, C, tol=1e-9):
    """Observability indices by scanning c1, c2, c1 A, c2 A, ... and keeping independent rows; also the singular values of [C; C A]."""
    p, n = C.shape
    rows, nu = np.zeros((0, n)), [0] * p
    for k in range(n):
        for i in range(p):
            if k > 0 and nu[i] < k:
                continue
            r = C[i] @ np.linalg.matrix_power(A, k)
            cand = np.vstack([rows, r])
            if np.linalg.matrix_rank(cand, tol=tol * max(1.0, np.linalg.norm(cand))) > rows.shape[0]:
                rows, nu[i] = cand, nu[i] + 1
    O2 = np.vstack([C, C @ A])
    sv = np.linalg.svd(O2, compute_uv=False)
    return nu, int(np.linalg.matrix_rank(O2)), sv


def f_nl(t, h, v, op):
    """Nonlinear model, Eqs. (1)-(4) of roinila2008 (Bernoulli outflows)."""
    G = GEOM
    (k1, k2), (g1, g2) = op["k"], op["gamma"]
    q = [G[f"a{i + 1}"] * np.sqrt(2 * G["g"] * max(h[i], 0.0)) for i in range(4)]
    return [(-q[0] + q[2] + g1 * k1 * v[0]) / G["A1"], (-q[1] + q[3] + g2 * k2 * v[1]) / G["A2"],
            (-q[2] + (1 - g2) * k2 * v[1]) / G["A3"], (-q[3] + (1 - g1) * k1 * v[0]) / G["A4"]]


def equilibrium(op):
    """Exact equilibrium of the nonlinear model at v = v^0 (the published h^0 is a measured point, not an exact equilibrium)."""
    G = GEOM
    (k1, k2), (g1, g2), (v1, v2) = op["k"], op["gamma"], op["v"]
    lev = lambda q, a: (q / a) ** 2 / (2 * G["g"])
    h3, h4 = lev((1 - g2) * k2 * v2, G["a3"]), lev((1 - g1) * k1 * v1, G["a4"])
    h1 = lev(g1 * k1 * v1 + (1 - g2) * k2 * v2, G["a1"])
    h2 = lev(g2 * k2 * v2 + (1 - g1) * k1 * v1, G["a2"])
    return np.array([h1, h2, h3, h4])


def model_error(op, Ad, Bd, Ts, ubar, runs=50, steps=60, seed=0):
    """Nonlinear plant (from its own equilibrium) against the discrete linear model, max |error| and max |dh| (cm) of the lower tanks.
    Inputs: the four corner steps of |dv| <= ubar held for 600 s, then `runs` random ZOH sequences of `steps` samples."""
    rng = np.random.default_rng(seed)
    he = equilibrium(op)
    err, peak = 0.0, 0.0
    corners = [np.tile([s1 * ubar, s2 * ubar], (int(np.ceil(600 / Ts)), 1)) for s1 in (-1, 1) for s2 in (-1, 1)]
    for U in corners + [rng.uniform(-ubar, ubar, (steps, 2)) for _ in range(runs)]:
        h, x = he.copy(), np.zeros(4)
        for k in range(len(U)):
            v = np.array(op["v"]) + U[k]
            h = solve_ivp(f_nl, (0, Ts), h, args=(v, op), rtol=1e-9, atol=1e-11).y[:, -1]
            x = Ad @ x + Bd @ U[k]
            err, peak = max(err, np.max(np.abs((h - he)[:2] - x[:2]))), max(peak, np.max(np.abs((h - he)[:2])))
    return err, peak


def build(Ts, ubar, ybar_cm, Ts_grid):
    out = {
        "description": "Quadruple-tank process (Johansson 2000), Johansson's linearization around P- and P+, ZOH-discretized. "
                       "x = deviations of the four levels from h^0 (cm), u = deviations of the two pump voltages from v^0 (V), "
                       "y = kc * (dh1, dh2) (V), D = 0. Flows: q_i = k_i v_i (cm^3/s).",
        "sources": SRC,
        "parameters": {k: {"value": v, "unit": UNITS[k], "source": "wafi2023 Table 1 (Johansson 2000 Table I)"} for k, v in GEOM.items()},
        "tank_height": {"value": H_TANK, "unit": "cm", "source": "johansson2000_text"},
        "operating_points": {}, "continuous": {}, "discrete": {"Ts": Ts, "unit": "s", "method": "zero-order hold, exact (matrix exponential)"},
        "observability": {}, "bounds": {}, "checks": {}, "sampling_period_scan": {},
    }
    for name, op in OP.items():
        A, B, C, D, T = continuous(op)
        Ad, Bd = zoh(A, B, Ts)
        out["operating_points"][name] = {
            "phase": op["phase"],
            "h0": {"value": op["h"], "unit": "cm", "source": "wafi2023 Table 2"},
            "v0": {"value": op["v"], "unit": "V", "source": "wafi2023 Table 2"},
            "k": {"value": op["k"], "unit": "cm^3/(V s)", "source": "wafi2023 Table 2"},
            "gamma": {"value": op["gamma"], "unit": "-", "source": "wafi2023 Table 2"},
            "q0": {"value": [round(op["k"][i] * op["v"][i], 4) for i in range(2)], "unit": "cm^3/s", "source": "this_script (k_i v_i^0)"},
            "T_published": {"value": op["T_pub"], "unit": "s", "source": "wafi2023 Table 3"},
        }
        out["continuous"][name] = {"A": A.tolist(), "B": B.tolist(), "C": C.tolist(), "D": D.tolist(),
                                   "T_computed": T.round(3).tolist(), "source": "roinila2008 Eqs. (5)-(6), T_i = (A_i/a_i) sqrt(2 h_i^0/g)"}
        out["discrete"][name] = {"A": Ad.tolist(), "B": Bd.tolist(), "C": C.tolist(), "D": D.tolist(),
                                 "eig_A": sorted(np.linalg.eigvals(Ad).real.round(6).tolist())}
        nu, rk, sv = obs_indices(Ad, C)
        nu_c, rk_c, _ = obs_indices(A, C)
        out["observability"][name] = {
            "indices_discrete": nu, "rank_[C;CA]_discrete": rk, "singular_values_[C;CA]_discrete": sv.tolist(),
            "cond_[C;CA]_discrete": float(sv[0] / sv[-1]), "indices_continuous": nu_c, "rank_[C;CA]_continuous": rk_c,
            "n_equals_pT": bool(rk == 4 and nu == [2, 2]), "T_window": 2,
        }
        G0 = C @ np.linalg.solve(np.eye(4) - Ad, Bd)          # DC gain, V/V
        y_reach = ubar * np.abs(G0).sum(axis=1)                # = peak gain for a positive system
        h_reach = y_reach / GEOM["kc"]
        up_tanks = ubar * np.abs(np.linalg.solve(np.eye(4) - Ad, Bd)[2:]).sum(axis=1)
        err, peak = model_error(op, Ad, Bd, Ts, ubar)
        out["bounds"][name] = {
            "u_V": [ubar, ubar], "q_cm3_per_s": [round(ubar * op["k"][0], 4), round(ubar * op["k"][1], 4)],
            "y_V": [round(GEOM["kc"] * ybar_cm, 4)] * 2, "h_lower_tanks_cm": [ybar_cm, ybar_cm],
            "form": "symmetric boxes on deviations, |u_i| <= u_V[i], |y_i| <= y_V[i] (as ub, yb in certdeepc.mimo.core.ConfigM)",
            "physical_limits": {
                "pump_voltage_nonnegative_V": op["v"], "level_room_below_cm": op["h"][:2],
                "level_room_above_cm": [H_TANK - h for h in op["h"][:2]],
                "upper_tanks_min_level_cm": [round(op["h"][2] - up_tanks[0], 3), round(op["h"][3] - up_tanks[1], 3)],
            },
            "max_reachable_|y|_V_from_rest": y_reach.round(4).tolist(), "max_reachable_|dh|_cm_from_rest": h_reach.round(4).tolist(),
            "nonlinear_vs_linear_max_error_cm": round(err, 4), "nonlinear_max_|dh|_cm": round(peak, 4),
            "nonlinear_equilibrium_h_cm": equilibrium(op).round(3).tolist(),
            "rationale": "u: +-0.5 V around v^0 is the input step used in roinila2008 Sec. 3; it keeps v > 0 and the upper tanks above 0. "
                         "y: Ad and Bd are nonnegative, so the impulse response is nonnegative and the largest |y| reachable from rest "
                         "equals ubar times the row sums of the DC gain; ybar is that value plus about 20 %, and stays below the room "
                         "left to the tank top (20 cm).",
        }
        out["checks"][name] = {
            "T_computed_minus_published_s": (T - np.array(op["T_pub"])).round(3).tolist(),
            "Ad_nonnegative": bool((Ad >= -1e-15).all()), "Bd_nonnegative": bool((Bd >= -1e-15).all()),
            "published_h0_minus_nonlinear_equilibrium_cm": (np.array(op["h"]) - equilibrium(op)).round(3).tolist(),
        }
        out["sampling_period_scan"][name] = [
            dict(Ts=t, **{"sigma_min_[C;CA]": float(s[-1]), "cond_[C;CA]": float(s[0] / s[-1])})
            for t in Ts_grid for s in [obs_indices(zoh(A, B, t)[0], C)[2]]
        ]
    Ab, Bb, Cb = (np.array(BERB[k], float) for k in "ABC")
    nu, rk, sv = obs_indices(Ab, Cb)
    out["berberich2021"] = {
        "A": BERB["A"], "B": BERB["B"], "C": BERB["C"], "D": [[0, 0], [0, 0]], "Ts": None,
        "source": "berberich2021 Sec. V (as printed; D not printed, y = C x)",
        "note": "Not Johansson's rig: a linearized four-tank model of Raff et al. (2006). Their example: no input/output constraints, "
                "data u in [-1, 1]^2, N = 400, uniform output noise of bound 0.002, L = 30, setpoint u = (1, 1), y = (0.65, 0.77).",
        "observability": {"indices": nu, "rank_[C;CA]": rk, "singular_values_[C;CA]": sv.tolist()},
    }
    out["generated"] = {"script": os.path.basename(__file__), "date": datetime.date.today().isoformat(),
                        "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__}
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--Ts", type=float, default=5.0, help="sampling period in s")
    ap.add_argument("--ubar", type=float, default=0.5, help="input bound |dv_i| in V")
    ap.add_argument("--ybar", type=float, default=5.0, help="output bound |dh_i| in cm (lower tanks)")
    a = ap.parse_args()
    res = build(a.Ts, a.ubar, a.ybar, [1, 2, 3, 5, 10, 15, 20])
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "quadruple_tank.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    for name in OP:
        o, b, c = res["observability"][name], res["bounds"][name], res["checks"][name]
        print(f"{name}: indices {o['indices_discrete']}, rank [C;CA] = {o['rank_[C;CA]_discrete']}, cond = {o['cond_[C;CA]_discrete']:.1f}, "
              f"T - T_pub = {c['T_computed_minus_published_s']}, reach |dh| = {b['max_reachable_|dh|_cm_from_rest']} cm, "
              f"NL error = {b['nonlinear_vs_linear_max_error_cm']} cm, upper tanks min = {b['physical_limits']['upper_tanks_min_level_cm']} cm")
        print("   Ts scan:", ", ".join(f"{d['Ts']:g}s: {d['cond_[C;CA]']:.0f}" for d in res["sampling_period_scan"][name]))
    print("Berberich:", res["berberich2021"]["observability"]["indices"], res["berberich2021"]["observability"]["rank_[C;CA]"])
    print("written", path)
