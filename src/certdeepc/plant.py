"""Plant simulation. The model generates data and runs a posteriori checks; the certificates do not use it."""
import numpy as np


def simulate_open_loop(cfg, x0, u):
    """Open-loop output sequence from state x0 (n,) under inputs u (L,); returns y (L,)."""
    x, y = np.asarray(x0, float), []
    for uk in u:
        y.append(float(cfg.C[0] @ x))
        x = cfg.A @ x + cfg.B[:, 0] * uk
    return np.array(y)


def step_windows(cfg, x, X, u):
    """One true-plant step for a batch: states x (n_b, n), windows X (n_b, D), inputs u (n_b,); returns (x+, X+, y)."""
    y = x @ cfg.C[0]
    return x @ cfg.A.T + u[:, None] @ cfg.B.T, np.column_stack([X[:, 1:cfg.T], u, X[:, cfg.T + 1:], y]), y


def simulate_certified(cfg, X, law_u, U, c, predictor_set=None, steps=50):
    """True-plant trajectories from windows X (n_b, D) in S_c: counts increases of U, exits from {U <= c}, constraint violations, exits from the predictor set and non-convergence."""
    x, U0 = X @ cfg.S_x.T, U(X)
    nodef = n_outside = 0
    increases, exits, violates = np.zeros(len(X), bool), np.zeros(len(X), bool), np.zeros(len(X), bool)
    for _ in range(steps):
        u = law_u(X)
        nodef += int(np.isnan(u).sum())
        u = np.nan_to_num(u)
        if predictor_set is not None:
            f, P = predictor_set
            n_outside += int(np.sum(np.abs(x @ cfg.C[0] - X @ f) > np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", X, P, X), 0)) + 1e-9))
        x, X, y = step_windows(cfg, x, X, u)
        U1 = U(X)
        increases |= ~(U1 <= U0 + 1e-12)
        exits |= ~(U1 <= c + 1e-9)
        violates |= (y > cfg.y_max + 1e-9) | (y < cfg.y_inf - 1e-9) | (np.abs(u) > cfg.u_max + 1e-9)
        U0 = U1
    return {"trajectories": len(X), "U_no_decrease": int(increases.sum()), "exit_of_S_c": int(exits.sum()), "violate_bounds": int(violates.sum()), "outputs_outside_of_pset": n_outside, "law_undefined": nodef, "no_converge_1e-4": int(np.sum(np.linalg.norm(X, axis=1) > 1e-4))}
