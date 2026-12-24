"""Forms of V in the thin regions of a stored law: in the coordinates of a cell they reproduce the value of V, which the products in double precision do not."""
import os
import sys
from decimal import localcontext

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "experiments"))


def test_thin_regions():
    from common import ORDER2, case
    from certdeepc.closure import PREC, _dec
    from certdeepc.forms import exact_forms, form
    from certdeepc.optim import cell_scale
    cfg = ORDER2()
    law, steep, worst = exact_forms(case(cfg, 0.004, 404)[1]), 0, 0.0
    for g in law["regions"]:
        if np.abs(g["H"]).max() < 1e10:
            continue
        T, steep = cell_scale(g["Fall"], g["ball"]), steep + 1
        M = form(g, np.eye(cfg.D, cfg.D + 1))
        A, B = M.local(T), T.T @ M.matrix() @ T
        with localcontext() as ctx:
            ctx.prec = PREC
            H, h, c = g["V"]["exact"]
            for z in np.vstack([np.zeros(cfg.D), np.eye(cfg.D), -np.eye(cfg.D)]):
                e = np.r_[z, 1.0]
                x = _dec(T).dot(_dec(e))[:-1]
                v = float(x.dot(H.dot(x)) + h.dot(x) + c)
                assert abs(e @ A @ e - v) <= 1e-9 * max(1.0, np.abs(A).max())
                worst = max(worst, abs(e @ B @ e - v))
    assert steep > 0 and worst > 1e-6
