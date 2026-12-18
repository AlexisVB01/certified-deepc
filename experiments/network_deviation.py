"""Largest deviation |pi_net - pi_DeePC| over S_c (45 networks, order 2, 0.1 % noise), in units of eps.
Exact maximum per piece (network region x law region) by a conic program on {F xi <= b, U(xi) <= c_cert}; sampling check on S_c.
Usage: python network_deviation.py
"""

import clarabel
import scipy.sparse as sp
from common import ORDER2, case, save, read, np, pool, net
from certdeepc.config import EMPTY_RADIUS
from certdeepc.deepc import V_law, samples, u_law
from certdeepc.optim import AJ, SOLVED, cheb
from certdeepc.laws import regions, u_net

ARCH = {"2x2": (2, 2), "4x4": (4, 4), "8x8": (8, 8)}


def piece(F, b, d, d0, Q, p, r, c):
    """max d xi + d0 on {F xi <= b, xi'Q xi + p'xi + r <= c}, or None if the piece is empty."""
    L = np.linalg.cholesky(Q).T
    q = np.linalg.solve(L.T, p / 2)
    rad2 = c - r + q @ q
    if rad2 <= 0:
        return None
    A = np.vstack([F, np.zeros((1, F.shape[1])), -L])
    s = clarabel.DefaultSolver(sp.csc_matrix((F.shape[1],) * 2), -d, sp.csc_matrix(A), np.r_[b, np.sqrt(rad2), q], [clarabel.NonnegativeConeT(len(b)), clarabel.SecondOrderConeT(1 + len(q))], AJ).solve()
    return float(d @ np.array(s.x) + d0) if str(s.status) in SOLVED else None


def one(a):
    """Worker: deviation of one network."""
    cache_key, c, W = a
    s, arch, r, _ = cache_key.split("|")
    cfg = ORDER2()
    cs, law = case(cfg, 0.004, int(s))
    R, W, best, dom, nres = net(cfg, 0.004, int(s), ARCH[arch], int(r)), np.array(W), 0.0, 0.0, 0
    for g in regions(R, cfg):
        for h in law["regions"]:
            F, b = np.vstack([g["F"], h["Fall"]]), np.r_[g["b"], h["ball"]]
            if cheb(F, b)[1] <= EMPTY_RADIUS:
                continue
            for sg in (1, -1):
                d, d0 = sg * (g["k"] - h["Ku"]), sg * (g["c"] - h["ku"])
                x = piece(F, b, d, d0, h["H"] + W, h["h"], h["c"], c)
                if x is not None:
                    best, nres = max(best, x), nres + 1
                x = piece(F, b, d, d0, h["H"] + W, h["h"], h["c"], 1e6)
                dom = max(dom, x or 0.0)
    X = samples(law, 400000, np.random.default_rng(17), 0.1)
    X = X[V_law(X, law) + np.einsum("ij,jk,ik->i", X, W, X) <= c]
    e = np.abs(u_net(R, X, cfg.cap) - u_law(X, law))
    return cache_key, {"max_Sc": best, "max_Sc_eps": best / cfg.eps, "max_domain_eps": dom / cfg.eps, "sampling_max_eps": float(np.nanmax(e)) / cfg.eps, "sampling_mean_eps": float(np.nanmean(e)) / cfg.eps, "samples": len(X), "programs": nres}


if __name__ == "__main__":
    d = read("w1_nets")
    ts = [(k, x["c_cert"], x["W"]) for k, x in d.items() if k.endswith("|0.004")]
    with pool() as p:
        result = dict(p.imap_unordered(one, ts))
    for q in ("2x2", "4x4", "8x8", ""):
        m = [x["max_Sc_eps"] for k, x in result.items() if q in k]
        print(q or "all", len(m), "max/eps on S_c: min %.2f median %.2f max %.2f" % (min(m), np.median(m), max(m)))
    print("sampling: max", max(x["sampling_max_eps"] for x in result.values()), "sampling excess over exact", max(x["sampling_max_eps"] - x["max_Sc_eps"] for x in result.values()), "domain", max(x["max_domain_eps"] for x in result.values()))
    print(max(result, key=lambda k: result[k]["max_Sc"]))
    save("siso_deviation_Sc", result)
