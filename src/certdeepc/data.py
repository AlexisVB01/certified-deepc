"""Experiments, noise, data windows, Hankel matrices and the rank test for the lag (Assumption 1)."""
import numpy as np

from .plant import simulate_open_loop


def experiments(cfg, q_e=None):
    """q_e short open-loop experiments from unknown random initial states; returns noise-free U, Y, shape (q_e, samples)."""
    rng, U, Y = np.random.default_rng(cfg.data_seed), [], []
    for _ in range(q_e or cfg.q_e):
        x0 = rng.uniform(-cfg.amp_x0, cfg.amp_x0, cfg.A.shape[0])
        u = rng.uniform(-cfg.amp_u, cfg.amp_u, cfg.samples)
        U.append(u)
        Y.append(simulate_open_loop(cfg, x0, u))
        rng.uniform(0.0, 0.0, cfg.samples)
    return np.array(U), np.array(Y)


def noise(Y, v, rng_seed):
    """Y plus uniform noise in [-v, v] with the given seed."""
    return Y + v * np.random.default_rng(rng_seed).uniform(-1, 1, Y.shape)


def windows(cfg, U, Y, T=None):
    """Data windows X (D, M) and next outputs y (M,)."""
    T = T or cfg.T
    X, y = [], []
    for u, w in zip(U, Y):
        for t in range(T, u.size):
            X.append(np.r_[u[t - T:t], w[t - T:t]])
            y.append(w[t])
    return np.array(X).T, np.array(y)


def hankel(U, Y, L):
    """Mosaic Hankel matrix [U_L; Y_L]: each column is L consecutive samples of one experiment."""
    return np.hstack([np.vstack([np.column_stack([u[j:j + L] for j in range(u.size - L + 1)]), np.column_stack([w[j:j + L] for j in range(u.size - L + 1)])]) for u, w in zip(U, Y)])


def lag(U, Y, v, T_max=5):
    """Rank test: largest T with sigma_min([U_T; Y_T]) > v sqrt(T M) (known noise floor)."""
    ok = []
    for T in range(1, T_max + 1):
        H = hankel(U, Y, T)
        s = np.linalg.svd(H, compute_uv=False)
        if s[-1] > max(v * np.sqrt(T * H.shape[1]), 1e-9 * s[0]):
            ok.append(T)
    return max(ok) if ok else 0


class Hankel:
    """Orthonormal basis of the range of the Hankel matrix of depth T + N, split into past (Up, Yp) and future (Uf, Yf); predictor y_f = F xi + G u_f."""

    def __init__(self, cfg, U, Y, v=0.0):
        T, N = cfg.T, cfg.N
        L = T + N
        H = hankel(U, Y, L)
        H = np.vstack([H[:T], H[L:L + T], H[T:L], H[L + T:]])
        W, s, _ = np.linalg.svd(H, full_matrices=False)
        self.rank = int(np.sum(s > (v * np.sqrt(L * H.shape[1]) if v > 0 else cfg.tol_rank * s[0])))
        Hr = W[:, :self.rank]
        self.Up, self.Yp, self.Uf, self.Yf = Hr[:T], Hr[T:2 * T], Hr[2 * T:2 * T + N], Hr[2 * T + N:]
        P = self.Yf @ np.linalg.pinv(np.vstack([self.Up, self.Yp, self.Uf]), rcond=cfg.tol_rank)
        self.F, self.G = P[:, :2 * T], P[:, 2 * T:]
        Wp, sp, _ = np.linalg.svd(np.vstack([self.Up, self.Yp]), full_matrices=False)
        self.base_xi = Wp[:, :int(np.sum(sp > cfg.tol_rank * sp[0]))]
