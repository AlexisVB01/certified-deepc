"""Example with two inputs and two outputs (window in R^8): DeePC, networks, regions and cache. Also used for m = 1 (pi_of, regs_of)."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import json

import numpy as np

from certdeepc.mimo import ellipsoids
from certdeepc.storage import load_case, save_case
from certdeepc.mimo import core as mimo
from certdeepc.deepc import explicit_law, samples
from certdeepc.laws import regions as regions_1
from certdeepc.mimo.ellipsoids import cheb_s
from certdeepc.mimo.core import CACHE, LAWS, RECOMPUTE, CaseM, ConfigM, predictor_set, experiments, noise

B2 = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 0.0], [0.0, 1.0]])


def config2(pct=0.1):
    """Configuration with m = 2 and noise pct % of each output bound."""
    b = ConfigM(B=B2, ub=(1.0, 1.0))
    return b.updated(vb=tuple(pct / 100 * y for y in b.yb))


class CaseM2(CaseM):
    """DeePC with two inputs; critical regions with vector gains."""
    def region(self, act):
        """Critical region of an active set with u = K xi + k, K (m, D)."""
        g = super().region(act)
        if g is None:
            return None
        a = list(act)
        if a:
            G = self.Az[a]
            Si = np.linalg.inv(G @ self.Hi @ G.T)
            Kz, kz = -self.Hi @ (self.F + G.T @ (Si @ (self.Ax[a] - G @ self.Hi @ self.F))), -self.Hi @ (G.T @ (-Si @ self.b[a]))
        else:
            Kz, kz = -self.Hi @ self.F, np.zeros(len(self.H))
        g["Ku"], g["ku"] = self.U0 @ (self.M + self.N @ Kz), self.U0 @ self.N @ kz
        return g


def mvee_active(V, m=3000, tol=1e-4):
    """Minimum centered ellipsoid by active set, scaled at the end to cover all vertices."""
    V = np.vstack([V, -V])
    S = np.argsort(-np.einsum("ij,jk,ik->i", V, np.linalg.inv(V.T @ V), V))[:m]
    for _ in range(20):
        P = mvee_0(V[S], tol=tol, it=4000)
        q = np.einsum("ij,jk,ik->i", V, np.linalg.inv(P), V)
        if q.max() <= 1 + tol:
            break
        S = np.unique(np.r_[S, np.argsort(-q)[:1500]])
    return P * q.max() * (1 + 1e-12)


mvee_0, mimo.mvee_centered = mimo.mvee_centered, mvee_active


def case2(pct, s, pool=None):
    """(case, law, predictor sets) of one realization: from results/laws or zenodo/laws if stored there, else from the local cache, else computed and cached."""
    key, cfg = f"m2p2_N10_v{pct:g}_s{s}", config2(pct)
    build = lambda U, Y, v, rel: CaseM2(cfg, U, Y)
    for d in ((CACHE,) if RECOMPUTE else LAWS + (CACHE,)):
        p = os.path.join(d, key + ".npz")
        if os.path.exists(p):
            return load_case(p, cfg, build)
    U, Y = experiments(cfg)
    Yn = noise(cfg, Y, s)
    cs = CaseM2(cfg, U, Yn)
    r = (cs, explicit_law(cs, vertices=False), predictor_set(cfg, U, Yn, pool))
    save_case(os.path.join(CACHE, key + ".npz"), U, Yn, float(np.mean(cfg.vb)), 0.0, r[1], r[2])
    return r


def saved(name, f, *a):
    """f(*a) with the result cached as JSON in the local cache (partial): an interrupted batch skips the cases already done."""
    d = os.path.join(CACHE, "partial")
    os.makedirs(d, exist_ok=True)
    file_path = os.path.join(d, name + ".json")
    if not os.path.exists(file_path):
        r = f(*a)
        with open(file_path + ".tmp", "w", encoding="utf-8") as g:
            json.dump(r, g, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
        os.replace(file_path + ".tmp", file_path)
    with open(file_path, encoding="utf-8") as g:
        return json.load(g)


def u_net(R, X, cap):
    """Network input at windows X (n, D), shape (n, m), clipped to |u_j| <= cap."""
    h = X
    for W, b in R["layers"]:
        h = np.maximum(h @ W.T + b, 0.0)
    a = np.atleast_2d(R["a"])
    return np.clip(X @ a.T + (h @ np.atleast_2d(R["w"]).T if len(R["layers"]) else 0.0) + np.atleast_1d(R["c"]), -cap, cap)


def pi_of(R, law):
    """X -> u (n, m) of the network or of the explicit law."""
    if R is not None:
        return lambda X: u_net(R, X, law["cfg"].cap)

    def f(X):
        u = np.full((len(X), law["cfg"].m), np.nan)
        for g in law["regions"]:
            d = np.isnan(u[:, 0]) & np.all(X @ g["Fall"].T <= g["ball"] + 1e-8, axis=1)
            u[d] = X[d] @ np.atleast_2d(g["Ku"]).T + np.atleast_1d(g["ku"])
        return u
    return f


ellipsoids.law_of = pi_of


def train2(cs, law, widths, rng_seed, threads=2):
    """laws.train with m inputs: same loss, data, epochs and validation."""
    import torch
    import torch.nn as nn
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(threads)
    cfg, t_ = cs.cfg, (lambda x: torch.tensor(x, dtype=torch.float64))
    m, p, yb = cfg.m, cfg.p, t_(np.tile(cfg.yb, cfg.N))
    X = samples(law, 5500, np.random.default_rng(91), 0.5)
    pi = pi_of(None, law)(X)
    ok = np.all(np.isfinite(pi), axis=1)
    X, pi = X[ok], pi[ok]
    Xe, pe, Xw, pw, Uf, Yf = t_(X[500:]), t_(pi[500:]), t_(X[:500]), t_(pi[:500]), t_(cs.H_.Uf), t_(cs.H_.Yf)
    a0, C0, cap = cs.U0 @ cs.M, cs.U0 @ cs.N, cfg.cap
    a, C, Cp, M_, N_, B_ = t_(a0), t_(C0), t_(np.linalg.pinv(C0)), t_(cs.M), t_(cs.N), t_(cs.B)
    torch.manual_seed(rng_seed)
    caps, n0 = [], cs.B.shape[1]
    for w in widths:
        caps += [nn.Linear(n0, w), nn.ReLU()]
        n0 = w
    f = nn.Sequential(*caps, nn.Linear(n0, cs.N.shape[1]))
    ex = lambda q, c: torch.relu(q - c) ** 2

    def loss(X, P):
        z = f(X @ B_) - f(torch.zeros(1, cs.B.shape[1]))
        uh = X @ a.T + z @ C.T
        v = uh - torch.relu(uh - cap) + torch.relu(-uh - cap)
        g = X @ M_.T + (z + (v - uh) @ Cp.T) @ N_.T
        u, y = g @ Uf.T, g @ Yf.T
        k = cfg.Q * (y ** 2).sum(1) + cfg.R * (u ** 2).sum(1) + cfg.penalty_bounds * ((ex(u, cfg.u_max) + ex(-u, cfg.u_max)).sum(1) + (ex(y, yb) + ex(-y, yb)).sum(1))
        return k.mean() + cfg.lambda_imit * ((u[:, :m] - P) ** 2).sum(1).mean()
    opt, gen, best = torch.optim.Adam(f.parameters(), lr=cfg.rate), torch.Generator().manual_seed(rng_seed), (np.inf, 0, None)
    for ep in range(1, cfg.epochs + 1):
        for j in torch.randperm(len(Xe), generator=gen).split(cfg.batch):
            q = loss(Xe[j], pe[j])
            opt.zero_grad()
            q.backward()
            opt.step()
        with torch.no_grad():
            pv = float(loss(Xw, pw))
        if pv < best[0]:
            best = (pv, ep, [x.detach().numpy().copy() for x in f.parameters()])
    W, info = best[2], {"widths": list(widths), "rng_seed": rng_seed, "epoch": best[1], "loss_val": best[0]}
    if not widths:
        return {"layers": [], "w": np.zeros((m, 0)), "c": np.zeros(m), "a": a0 + C0 @ W[0] @ cs.B.T, **info}
    layers = [(W[0] @ cs.B.T, W[1])] + [(W[2 * l], W[2 * l + 1]) for l in range(1, len(widths))]
    h = np.zeros(cfg.D)
    for Wl, bl in layers:
        h = np.maximum(Wl @ h + bl, 0)
    w = C0 @ W[-2]
    return {"layers": layers, "w": w, "c": -w @ h, "a": a0, **info}


def net2(a):
    """Network (cached) of realization s trained at 0.1 % noise."""
    s, nb, widths, r = a
    file_path = os.path.join(LAWS[0], f"m2_net_s{s}_{nb}_r{r}.json")
    if RECOMPUTE or not os.path.exists(file_path):
        os.makedirs(CACHE, exist_ok=True)
        file_path = os.path.join(CACHE, f"m2_net_s{s}_{nb}_r{r}.json")
    if not os.path.exists(file_path):
        cs, law, _ = case2(0.1, s)
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(train2(cs, law, widths, r), f, default=lambda o: o.tolist())
    return read_net(file_path)


def read_net(file_path):
    """Stored network, with its gain at the origin (k0)."""
    with open(file_path, encoding="utf-8") as f:
        R = json.load(f)
    R = {**R, "layers": [(np.array(W), np.array(b)) for W, b in R["layers"]], "w": np.array(R["w"]), "a": np.array(R["a"]), "c": np.array(R["c"])}
    A, h = np.eye(R["a"].shape[1]), np.zeros(R["a"].shape[1])
    for W, b in R["layers"]:
        z = W @ h + b
        A, h = (z > 0)[:, None] * (W @ A), np.maximum(z, 0)
    return {**R, "k0": R["a"] + (R["w"] @ A if R["layers"] else 0.0)}


def regs_of(R, law):
    """Regions {F, b, k (m, D), c (m,)} of the law: those of DeePC, or activation x saturation of every input."""
    cfg = law["cfg"]
    if R is None:
        return [{"F": g["Fall"], "b": g["ball"], "k": np.atleast_2d(g["Ku"]), "c": np.atleast_1d(g["ku"])} for g in law["regions"]]
    if cfg.m == 1 and np.ndim(R["a"]) == 1:
        return regions_1(R, cfg)
    D, m, cap, result = cfg.D, cfg.m, cfg.cap, []
    has = lambda F, b: cheb_s(np.vstack([F, cfg.F_box]), np.r_[b, cfg.b_box])[1] > 0

    def saturate(j, K, c, F, b, kk, cc):
        if j == m:
            result.append({"F": F, "b": b, "k": np.array(kk), "c": np.array(cc)})
            return
        n = np.linalg.norm(K[j])
        for Fs, bs, k1, c1 in ((np.vstack([K[j], -K[j]]) / n, np.array([cap - c[j], cap + c[j]]) / n, K[j], c[j]), (-K[j:j + 1] / n, np.array([c[j] - cap]) / n, np.zeros(D), cap), (K[j:j + 1] / n, np.array([-cap - c[j]]) / n, np.zeros(D), -cap)):
            F2, b2 = np.vstack([F, Fs]), np.r_[b, bs]
            if has(F2, b2):
                saturate(j + 1, K, c, F2, b2, kk + [k1], cc + [c1])

    def decrease(l, A, a, F, b):
        if l == len(R["layers"]):
            saturate(0, R["a"] + (R["w"] @ A if R["layers"] else 0.0), R["c"] + (R["w"] @ a if R["layers"] else 0.0), F, b, [], [])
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
