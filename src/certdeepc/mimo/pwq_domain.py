"""Verification domain for the synthesis of a piecewise-quadratic Lyapunov function (certdeepc.pwq) with p outputs and m inputs: one ellipsoid per output, as in ellipsoids.DomainE."""
import itertools

import numpy as np

from .ellipsoids import DomainE


class DomainS(DomainE):
    """DomainE with the bounds of y' and the next window that the synthesis needs."""

    def __init__(self, cfg, set_kind, cs=None):
        super().__init__(cfg, set_kind, np.zeros((cfg.D, cfg.D)), cs)
        X = np.array(list(itertools.product(*zip(cfg.box_inf, cfg.box_sup))))
        self.ry = self.radii(X).max(0) / self.wbar * (1 + 1e-9)           # largest |y'_i|: a convex function of xi, at the corners of the box

    def extra(self):
        """Bounds of the auxiliary variables y'."""
        e = np.eye(self.n)[self.cfg.D:]
        return np.vstack([e, -e]), np.r_[self.ry, self.ry]

    def next_tests(self, reg, hk, dk):
        """Next window A z + m of a law region, and the constraints S z <= s of (Y) and (I)."""
        cfg, D, p = self.cfg, self.cfg.D, self.cfg.p
        A = np.zeros((D, self.n))
        A[:, :D] = cfg.SH + cfg.EU @ np.atleast_2d(reg["k"]) + cfg.EY @ self.f
        A[:, D:D + p] = cfg.EY * self.wbar
        m = cfg.EU @ np.atleast_1d(reg["c"])
        Y = cfg.EY.T @ A
        return A, m, np.vstack([Y, -Y, hk @ A]), np.r_[np.tile(cfg.yb, 2), dk - hk @ m]
