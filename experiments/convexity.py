"""Jensen inequality for V (noisy DeePC, all bounds, lambda_g = 1e-2) on 1e5 pairs per realization: explicit law and, on 2000 pairs, the QP (Lemma 3).
Usage: python convexity.py [--order3]
"""
import sys

from common import ORDER2, ORDER3, C, case, save, np, prepare_all
from certdeepc.deepc import U_fun, V_law, samples


def jensen(cs, law, n=100000, n_qp=2000):
    """Largest violation of V((a + b) / 2) <= (V(a) + V(b)) / 2 over n random pairs."""
    rng = np.random.default_rng(1)
    X, Z = samples(law, n, rng), samples(law, n, rng)
    Z = rng.permutation(Z)
    t = rng.uniform(size=n)
    near = rng.uniform(size=n) < 0.5
    Z[near] = X[near] + 10 ** rng.uniform(-4, 0, near.sum())[:, None] * (Z[near] - X[near])
    W = t[:, None] * X + (1 - t)[:, None] * Z
    result = {}
    for label, f in (("V", lambda q: V_law(q, law)), ("U", U_fun(law))):
        vx, vz, vw = f(X), f(Z), f(W)
        ok = np.isfinite(vx) & np.isfinite(vz) & np.isfinite(vw)
        d = vw[ok] - t[ok] * vx[ok] - (1 - t[ok]) * vz[ok]
        result[label] = {"pairs": int(ok.sum()), "without_V": int((~ok).sum()), "max_excess": float(d.max()), "max_excess_rel": float((d / (1 + vw[ok])).max()), "violate_1e-6": int(np.sum(d > 1e-6 * (1 + vw[ok])))}
    e, mx = 0, -np.inf
    for x, z, w, a in zip(X[:n_qp], Z[:n_qp], W[:n_qp], t[:n_qp]):
        r = [cs.qp(q) for q in (x, z, w)]
        if all(q is not None for q in r):
            e += 1
            mx = max(mx, (r[2][1] - a * r[0][1] - (1 - a) * r[1][1]) / (1 + r[2][1]))
    result["QP"] = {"pairs": e, "max_excess_rel": float(mx)}
    result["H_min_eigval"] = float(min(np.linalg.eigvalsh(g["H"]).min() for g in law["regions"]))
    return result


if __name__ == "__main__":
    o3 = "--order3" in sys.argv
    cfg = ORDER3() if o3 else ORDER2()
    seeds, v, k = ((401, 402, 403), 0.0025, {"use_hull": False}) if o3 else (C.REALIZATIONS, cfg.v, {})
    prepare_all([(cfg, v, s, k) for s in seeds], [])
    result = {}
    for s in seeds:
        result[str(s)] = jensen(*case(cfg, v, s, **k))
        print(s, result[str(s)], flush=True)
    save("convexity" + ("_o3" if o3 else ""), {"v": v, "res": result, "holds": all(x["V"]["violate_1e-6"] == 0 and x["QP"]["max_excess_rel"] < 1e-6 for x in result.values())})
