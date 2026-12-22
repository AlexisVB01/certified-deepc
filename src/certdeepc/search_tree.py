"""Binary search tree of an explicit law (Toendel, Johansen and Bemporad, 2003): every node tests one facet hyperplane; the leaves hold the affine laws. Regions with the same first input are merged in the leaves."""
import numpy as np

from .closure import scaled_vertices


def affine_pieces(law, tol=1e-9):
    """Different affine maps [K, k] of the first input and the index of the map of every region."""
    gains, which = [], []
    for g in law["regions"]:
        z = np.column_stack([np.atleast_2d(g["Ku"]), np.atleast_1d(g["ku"])])
        q = next((i for i, a in enumerate(gains) if np.abs(a - z).max() < tol * (1 + np.abs(z).max())), len(gains))
        if q == len(gains):
            gains.append(z)
        which.append(q)
    return gains, np.array(which)


def build(law, tol=1e-9):
    """Tree {h, d, child (n, 2), K, k, depth}: go to child[i][h_i x > d_i]; a negative child -1 - q is the leaf with the law K[q] x + k[q]."""
    regs, (gains, which) = law["regions"], affine_pieces(law, tol)
    H = np.vstack([np.column_stack([g["F"], g["b"]]) for g in regs if len(g["F"])] or [np.zeros((0, law["cfg"].D + 1))])
    H = H * np.where(H[np.arange(len(H)), np.argmax(np.abs(H[:, :-1]) > 1e-7, axis=1)] < 0, -1.0, 1.0)[:, None]
    H = H[np.unique(np.round(H, 7), axis=0, return_index=True)[1]]
    lo, hi = np.empty((len(regs), len(H))), np.empty((len(regs), len(H)))
    for i, g in enumerate(regs):
        z = scaled_vertices(g["Fall"], g["ball"], g["center"])[0] @ H[:, :-1].T
        lo[i], hi[i] = z.min(0), z.max(0)
    left, right = lo < H[:, -1] - tol, hi > H[:, -1] + tol          # sides that a region touches
    tree = {"h": [], "child": [], "depth": 0, "depths": []}

    def node(I, level):
        laws = np.unique(which[I])
        if len(laws) == 1:
            tree["depth"] = max(tree["depth"], level)
            tree["depths"].append(level)
            return -1 - int(laws[0])
        one = np.eye(len(gains), dtype=bool)[which[I]]
        a = (one.T.astype(float) @ left[I]) > 0
        b = (one.T.astype(float) @ right[I]) > 0
        score = np.maximum(a.sum(0), b.sum(0)) * 1e6 + np.maximum(left[I].sum(0), right[I].sum(0)) * 1e3 + left[I].sum(0) + right[I].sum(0)
        score[np.maximum(left[I].sum(0), right[I].sum(0)) >= len(I)] = np.inf
        j = int(np.argmin(score))
        if not np.isfinite(score[j]):
            raise RuntimeError("search tree: regions not separated")
        k = len(tree["h"])
        tree["h"].append(j)
        tree["child"].append(None)
        tree["child"][k] = (node(I[left[I, j]], level + 1), node(I[right[I, j]], level + 1))
        return k

    root = node(np.arange(len(regs)), 0)
    G = np.array(gains)
    return {"root": root, "h": H[tree["h"], :-1], "d": H[tree["h"], -1], "child": tree["child"], "K": G[:, :, :-1], "k": G[:, :, -1], "depth": tree["depth"], "leaves": len(tree["depths"]), "mean_depth": float(np.mean(tree["depths"]))}


def evaluate(tree, x):
    """Input (m,) of the law at one window, and the number of nodes visited."""
    i, n, h, d, child = tree["root"], 0, tree["h"], tree["d"], tree["child"]
    while i >= 0:
        i = child[i][int(h[i] @ x > d[i])]
        n += 1
    return tree["K"][-1 - i] @ x + tree["k"][-1 - i], n


def numbers(tree):
    """Numbers stored: hyperplane and two pointers per node, and the different affine laws."""
    return int(tree["h"].size + 3 * len(tree["d"]) + tree["K"].size + tree["k"].size)
