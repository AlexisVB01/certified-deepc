"""Problem parameters. Config holds plant, DeePC problem, data and window geometry; ORDER2 and ORDER3 are the single-output examples (Sec. V).
Window: xi = [u_{k-T}, ..., u_{k-1}, y_{k-T}, ..., y_{k-1}] in R^D, D = 2T.
"""
import os
from dataclasses import dataclass, field, replace
from functools import cached_property

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RESULTS = os.environ.get("CERTDEEPC_RESULTS", os.path.join(ROOT, "results", "single_output"))
CACHE = os.environ.get("CERTDEEPC_CACHE", os.path.join(ROOT, "cache"))
PROCESSES = int(os.environ.get("CERTDEEPC_PROCESSES", "10"))
FACTOR_TOL = float(os.environ.get("CERTDEEPC_TOL", "1"))
NORM_FROB = os.environ.get("CERTDEEPC_NORM", "0") == "1"
TOL_SDP, TOL_LP = 1e-8 * FACTOR_TOL, 1e-9 * FACTOR_TOL
EMPTY_RADIUS = 1e-9
MARGIN_MIN = float(os.environ.get("CERTDEEPC_MARGIN", "1e-7"))      # minimum normalized margin to accept a cell, the same in every verifier (the paper uses the default)
REALIZATIONS = (401, 402, 403, 404, 405)
NET_SEEDS = (1, 2, 3)

A2, B2, C2 = np.array([[1.2, 1.0], [0.0, 0.7]]), np.array([[0.0], [1.0]]), np.array([[1.0, 0.0]])
A3, B3, C3 = np.array([[1.2, 1.0, 0.0], [0.0, 0.7, 1.0], [0.0, 0.0, 0.4]]), np.array([[0.0], [0.0], [1.0]]), np.array([[1.0, 0.0, 0.0]])


@dataclass(frozen=True, eq=False)
class Config:
    """Single-output configuration: plant (A, B, C), horizon N, N_t, weights Q, R, margin eps, bounds, data size q_e and noise level v."""
    A: np.ndarray = field(default_factory=lambda: A2)
    B: np.ndarray = field(default_factory=lambda: B2)
    C: np.ndarray = field(default_factory=lambda: C2)
    T: int = 2
    N: int = 10
    N_t: int = 2
    Q: float = 1.0
    R: float = 0.3
    eps: float = 0.05
    u_max: float = 1.0
    y_max: float = 4.0
    y_min: float = None
    q_e: int = 768
    samples: int = 18
    amp_u: float = 1.0
    amp_x0: float = 0.5
    data_seed: int = 1
    v: float = 0.004
    lambda_rel: float = 1e-2
    tol_rank: float = 1e-8
    epochs: int = 2000
    batch: int = 256
    rate: float = 1e-3
    penalty_bounds: float = 100.0
    lambda_imit: float = 10.0
    box_u: float = None
    box_y: float = None
    without_y_bounds: bool = False

    def updated(self, **k):
        """Copy with the given fields replaced."""
        return replace(self, **k)

    @property
    def D(self):
        """Window dimension D = 2T."""
        return 2 * self.T

    @property
    def n_free(self):
        """Number of free future inputs N - N_t."""
        return self.N - self.N_t

    @property
    def cap(self):
        """Input bound used by the laws, u_max - eps."""
        return self.u_max - self.eps

    @property
    def kappa(self):
        """Scale of the diagonal memory matrix, min(Q, R) / T."""
        return min(self.Q, self.R) / self.T

    @property
    def weights_W(self):
        """Diagonal memory weights from oldest to newest sample (same for u and y): kappa (1, ..., T)."""
        return self.kappa * np.arange(1.0, self.T + 1)

    @property
    def y_inf(self):
        """Lower output bound."""
        return -self.y_max if self.y_min is None else self.y_min

    @cached_property
    def box_sup(self):
        """Upper bounds of the window box, shape (D,)."""
        cu, cy = self.box_u or self.u_max, self.box_y or self.y_max
        return np.r_[np.full(self.T, cu), np.full(self.T, cy)]

    @cached_property
    def box_inf(self):
        """Lower bounds of the window box, shape (D,)."""
        cu, cy = -(self.box_u or self.u_max), (-self.box_y if self.box_y else self.y_inf)
        return np.r_[np.full(self.T, cu), np.full(self.T, cy)]

    @cached_property
    def F_box(self):
        """Window box as F xi <= b: F, shape (2D, D)."""
        return np.vstack([np.eye(self.D), -np.eye(self.D)])

    @cached_property
    def b_box(self):
        """Window box as F xi <= b: b, shape (2D,)."""
        return np.r_[self.box_sup, -self.box_inf]

    @property
    def R2_max(self):
        """Largest |xi|^2 in the window box."""
        return float(np.sum(np.maximum(self.box_sup ** 2, self.box_inf ** 2)))

    @cached_property
    def SH(self):
        """Window shift matrix (D, D); the new samples u_k (index IU) and y_k (index IY) are left at zero."""
        S = np.zeros((self.D, self.D))
        for i in range(self.T - 1):
            S[i, i + 1] = S[self.T + i, self.T + i + 1] = 1.0
        return S

    @property
    def IU(self):
        """Index of u_k in the shifted window."""
        return self.T - 1

    @property
    def IY(self):
        """Index of y_k in the shifted window."""
        return 2 * self.T - 1

    @cached_property
    def S_x(self):
        """Map x_k = S_x xi_k from the model; used only to draw sets and measure areas."""
        A, B, C, T = self.A, self.B, self.C, self.T
        O = np.vstack([C @ np.linalg.matrix_power(A, i) for i in range(T)])
        Tt = np.array([[float((C @ np.linalg.matrix_power(A, i - j - 1) @ B)[0, 0]) if i > j else 0.0 for j in range(T)] for i in range(T)])
        Oi, AT = np.linalg.inv(O), np.linalg.matrix_power(A, T)
        return np.hstack([np.hstack([np.linalg.matrix_power(A, T - 1 - j) @ B for j in range(T)]) - AT @ Oi @ Tt, AT @ Oi])

    @cached_property
    def f_true(self):
        """True predictor f_0 (y_k = f_0 xi_k), shape (D,); used only in a posteriori checks."""
        return (self.C @ self.S_x).ravel()


def ORDER2(**k):
    """Order-2 example (poles 1.2, 0.7), |u| <= 1, |y| <= 4, T = 2."""
    return Config(**k)


def ORDER3(**k):
    """Order-3 example (poles 1.2, 0.7, 0.4), |y| <= 5, T = N_t = 3."""
    b = dict(A=A3, B=B3, C=C3, T=3, N_t=3, y_max=5.0)
    b.update(k)
    return Config(**b)
