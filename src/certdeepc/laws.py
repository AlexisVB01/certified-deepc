"""Replacement laws, consistent by construction: g = M xi + N z(xi), z = f(B'xi) - f(0), clipped to |u| <= cap. Stored as u = sat(a xi + w h + c).
widths = () is the saturated linear law u = sat(k xi); (4, 4) is the 4x4 ReLU network.
"""
import numpy as np

from .config import EMPTY_RADIUS
from .deepc import samples, targets, u_law
from .optim import cheb, lp_max


def train(cs, law, widths=(), rng_seed=1, threads=2):
    """Train a law by imitation of DeePC plus cost with constraint penalty (Adam); keeps the best epoch on 500 validation windows."""
    import torch
    import torch.nn as nn
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(threads)
    cfg, t_ = cs.cfg, (lambda x: torch.tensor(x, dtype=torch.float64))
    X, pi = targets(law)
    ok = np.isfinite(pi)
    X, pi = X[ok], pi[ok]
    Xe, pe, Xw, pw, Uf, Yf = t_(X[500:]), t_(pi[500:]), t_(X[:500]), t_(pi[:500]), t_(cs.H_.Uf), t_(cs.H_.Yf)
    a0, C0 = cs.U0 @ cs.M, cs.U0 @ cs.N
    a, C, Cp, M_, N_, B_, cap = t_(a0), t_(C0), t_(np.linalg.pinv(C0)), t_(cs.M), t_(cs.N), t_(cs.B), cfg.cap
    torch.manual_seed(rng_seed)
    caps, n0 = [], cs.B.shape[1]
    for w in widths:
        caps += [nn.Linear(n0, w), nn.ReLU()]
        n0 = w
    f = nn.Sequential(*caps, nn.Linear(n0, cs.N.shape[1]))
    ex = lambda q, m: torch.relu(q - m) ** 2

    def loss(X, p):
        z = f(X @ B_) - f(torch.zeros(1, cs.B.shape[1]))
        uh = X @ a.T + z @ C.T
        v = uh - torch.relu(uh - cap) + torch.relu(-uh - cap)
        g = X @ M_.T + (z + (v - uh) @ Cp.T) @ N_.T
        u, y = g @ Uf.T, g @ Yf.T
        k = cfg.Q * (y ** 2).sum(1) + cfg.R * (u ** 2).sum(1) + cfg.penalty_bounds * ((ex(u, cfg.u_max) + ex(-u, cfg.u_max)).sum(1) + (ex(y, cfg.y_max) + ex(-y, -cfg.y_inf)).sum(1))
        return k.mean() + cfg.lambda_imit * ((u[:, 0] - p) ** 2).mean()
    opt, gen, best = torch.optim.Adam(f.parameters(), lr=cfg.rate), torch.Generator().manual_seed(rng_seed), (np.inf, 0, None)
    for ep in range(1, cfg.epochs + 1):
        for j in torch.randperm(len(Xe), generator=gen).split(cfg.batch):
            p_ = loss(Xe[j], pe[j])
            opt.zero_grad()
            p_.backward()
            opt.step()
        with torch.no_grad():
            pv = float(loss(Xw, pw))
        if pv < best[0]:
            best = (pv, ep, [x.detach().numpy().copy() for x in f.parameters()])
    W, info = best[2], {"widths": list(widths), "rng_seed": rng_seed, "epoch": best[1], "loss_val": best[0], "trained": int(sum(x.size for x in best[2]))}
    if not widths:
        return {"layers": [], "w": np.zeros(0), "c": 0.0, "a": (a0 + C0 @ W[0] @ cs.B.T).ravel(), **info}
    layers = [(W[0] @ cs.B.T, W[1])] + [(W[2 * l], W[2 * l + 1]) for l in range(1, len(widths))]
    h = np.zeros(cfg.D)
    for Wl, bl in layers:
        h = np.maximum(Wl @ h + bl, 0)
    w = (C0 @ W[-2]).ravel()
    return {"layers": layers, "w": w, "c": float(-w @ h), "a": a0.ravel(), **info}


def linear(k):
    """Law u = sat(k xi) as a network without hidden layers."""
    return {"layers": [], "w": np.zeros(0), "c": 0.0, "a": np.asarray(k, float)}


def from_json(R):
    """Network dict with lists converted to arrays."""
    return {**R, "layers": [(np.array(W), np.array(b)) for W, b in R["layers"]], "w": np.array(R["w"]), "a": np.array(R["a"])}


def origin_gain(R):
    """Gain of a network on the region that contains the origin: linear term plus the active neurons."""
    A, h = np.eye(len(R["a"])), np.zeros(len(R["a"]))
    for W, b in R["layers"]:
        z = W @ h + b
        A, h = (z > 0)[:, None] * (W @ A), np.maximum(z, 0)
    return np.asarray(R["a"]) + (R["w"] @ A if R["layers"] else 0.0)


def u_net(R, X, cap):
    """Network input at windows X (n, D), clipped to |u| <= cap."""
    h = X
    for W, b in R["layers"]:
        h = np.maximum(h @ W.T + b, 0.0)
    return np.clip(X @ R["a"] + (h @ R["w"] if len(R["layers"]) else 0.0) + R["c"], -cap, cap)


def law_of(R, law):
    """Function X -> u: the network R or, if R is None, the explicit DeePC law."""
    return (lambda X: u_law(X, law)) if R is None else (lambda X: u_net(R, X, law["cfg"].cap))


def regions(R, cfg):
    """Activation and saturation regions of a network in the box, all those with interior: list of {F, b, k, c} with u = k xi + c."""
    cap, D, result = cfg.cap, cfg.D, []
    if not R["layers"]:
        k = R["a"]
        n = np.linalg.norm(k)
        return [{"F": np.vstack([k, -k]) / n, "b": np.array([cap, cap]) / n, "k": k, "c": 0.0},
                {"F": -k[None, :] / n, "b": np.array([-cap / n]), "k": np.zeros(D), "c": cap}, {"F": k[None, :] / n, "b": np.array([-cap / n]), "k": np.zeros(D), "c": -cap}]
    has = lambda F, b: cheb(np.vstack([F, cfg.F_box]), np.r_[b, cfg.b_box])[1] > 0

    def decrease(l, A, a, F, b):
        if l == len(R["layers"]):
            k, c = R["a"] + R["w"] @ A, float(R["w"] @ a + R["c"])
            n = np.linalg.norm(k)
            for Fs, bs, kk, cc in ((np.vstack([k, -k]) / n, np.array([cap - c, cap + c]) / n, k, c), (-k[None, :] / n, np.array([c - cap]) / n, np.zeros(D), cap), (k[None, :] / n, np.array([-cap - c]) / n, np.zeros(D), -cap)):
                F2, b2 = np.vstack([F, Fs]), np.r_[b, bs]
                if has(F2, b2):
                    result.append({"F": F2, "b": b2, "k": kk, "c": cc})
            return
        W, w0 = R["layers"][l]
        Ap, ap = W @ A, W @ a + w0

        def neuron(i, F, b, s):
            if i == len(w0):
                d = np.array(s, float)
                decrease(l + 1, d[:, None] * Ap, d * ap, F, b)
                return
            nr = np.linalg.norm(Ap[i])
            if nr < 1e-12:
                neuron(i + 1, F, b, s + [1.0 if ap[i] > 0 else 0.0])
                return
            for sg in (1.0, 0.0):
                f, x = (-Ap[i] / nr, ap[i] / nr) if sg else (Ap[i] / nr, -ap[i] / nr)
                F2, b2 = np.vstack([F, f]), np.r_[b, x]
                if has(F2, b2):
                    neuron(i + 1, F2, b2, s + [sg])
        neuron(0, F, b, [])
    decrease(0, np.eye(D), np.zeros(D), np.zeros((0, D)), np.zeros(0))
    return result


def law_regions(law):
    """Regions of the explicit DeePC law in the same format {F, b, k, c}."""
    return [{"F": g["Fall"], "b": g["ball"], "k": g["Ku"], "c": g["ku"]} for g in law["regions"]]


def regions_of(R, law):
    """Regions of the network R, or of the DeePC law if R is None."""
    return law_regions(law) if R is None else regions(R, law["cfg"])


def t_error(a):
    """Largest |u_net - u_law| on one network region times one law region (LP)."""
    g, r, cfg = a
    F, b = np.vstack([g["F"], r["F"], cfg.F_box]), np.r_[g["b"], r["b"], cfg.b_box]
    if cheb(F, b)[1] <= EMPTY_RADIUS:
        return 0.0
    best = 0.0
    for s in (1, -1):
        best = max(best, float(lp_max(s * (g["k"] - r["Ku"]), F, b) + s * (g["c"] - r["ku"])))
    return best


def max_error(pool, regs, law):
    """Largest deviation of a law from the explicit DeePC law over all pairs of regions."""
    return max(pool.map(t_error, [(g, r, law["cfg"]) for g in regs for r in law["regions"]], chunksize=20))


def dead_neurons(R, law, n=20000):
    """Hidden neurons that are never active in the domain, those always active, and the largest contribution of the nonlinear part."""
    X = samples(law, n, np.random.default_rng(5))
    h, dead, fixed = X, 0, 0
    for W, b in R["layers"]:
        z = h @ W.T + b
        dead += int(np.sum(z.max(0) <= 0))
        fixed += int(np.sum(z.min(0) >= 0))
        h = np.maximum(z, 0.0)
    ap = float(np.abs(h @ R["w"] + R["c"]).max()) if R["layers"] else 0.0
    return {"dead": dead, "always_active": fixed, "contribution_max": ap}


def numbers(R):
    """Number of stored parameters needed to evaluate u(xi)."""
    return int(sum(W.size + b.size for W, b in R["layers"]) + R["w"].size + R["a"].size + (1 if R["layers"] else 0))
