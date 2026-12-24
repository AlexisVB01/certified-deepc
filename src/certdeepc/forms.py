"""Quadratic forms of the cells, mapped to the coordinates of each cell without loss of digits.

The regions of V whose active rows are nearly dependent are thin and H, h, c have entries up to 1e14 there, while V stays of the order of 100: the products of these entries in window coordinates cancel, and
in double precision the error of the form of a cell can exceed the margin of its LMI. A Form keeps the terms V_g(map [z; 1]) apart, with H, h, c in 60 digits, and Form.local(T) returns T' M T. The product is
computed in double precision if the bound of its rounding error is below ROUND times the largest entry, and with 60 digits otherwise.
"""
from decimal import localcontext

import numpy as np

from .closure import PREC, Regions, _dec, _flo

ROUND, UNIT = 1e-9, 64 * 2.0 ** -53      # accepted relative rounding error (a hundredth of the threshold of the margins); bound of the number of operations of one entry times the unit roundoff
_cache = {}


def exact_forms(law):
    """Adds to every region of the law the form of V with 60 digits (field "V": H, h, c in double precision, and "exact"), from the data of the DeePC problem law["case"]; returns the law."""
    if not all("V" in g for g in law["regions"]):
        with localcontext() as ctx:
            ctx.prec = PREC
            R = Regions(law["case"])
            for g in law["regions"]:
                g["V"] = {"H": g["H"], "h": g["h"], "c": g["c"], "exact": R.forms(*R.polytope(sorted(int(i) for i in g["active"]))[3:])}
    return law


def form(g, m):
    """Quadratic form of V_g(m [z; 1]) in [z; 1], for a region g with its field V."""
    return Form(np.zeros((m.shape[1],) * 2), [(1.0, g["V"], m)])


def form_U(g, W, n):
    """Quadratic form of U = V_g + xi'W xi in the n variables z of a cell, the first ones being the window xi."""
    D = len(W)
    return form(g, np.hstack([np.eye(D), np.zeros((D, n - D + 1))])) + block(n + 1, W)


class Form:
    """M = rest + sum of sign * [quadratic form of V_g(map [z; 1])]."""

    __array_ufunc__ = None                                         # matrix + Form is computed by __radd__

    def __init__(self, rest, terms=()):
        self.rest, self.terms = np.asarray(rest, float), tuple(terms)

    def __add__(self, other):
        return Form(self.rest + other.rest, self.terms + other.terms) if isinstance(other, Form) else Form(self.rest + other, self.terms)

    __radd__ = __add__

    def __neg__(self):
        return Form(-self.rest, [(-s, g, m) for s, g, m in self.terms])

    def __sub__(self, other):
        return self + (-other)

    def matrix(self):
        """The matrix M in double precision, in the variables z of the cell."""
        n = len(self.rest)
        return self.rest + sum((s * _double(g, m, np.eye(n))[0] for s, g, m in self.terms), np.zeros((n, n)))

    def local(self, T):
        """T' M T, symmetric."""
        A = T.T @ self.rest @ T
        if self.terms:
            v = [_double(g, m, T) for _, g, m in self.terms]
            B = A + sum(s * x for (s, _, _), (x, _) in zip(self.terms, v))
            A = B if len(A) * sum(e for _, e in v) <= ROUND * np.abs(B).max() else A + sum(s * _digits(g, m, T) for s, g, m in self.terms)
        return 0.5 * (A + A.T)


def _double(g, m, T):
    """T'[form of V_g(m [z; 1])]T in double precision and the bound of the rounding error of its entries."""
    X, o = m @ T, T[-1]
    a = np.outer(X.T @ g["h"], o)
    Q = X.T @ g["H"] @ X + 0.5 * (a + a.T) + g["c"] * np.outer(o, o)
    Xa, oa = np.abs(m) @ np.abs(T), np.abs(o)
    e = (Xa * (np.abs(g["H"]) @ Xa)).sum(0).max() + (Xa.T @ np.abs(g["h"])).max() * oa.max() + abs(g["c"]) * oa.max() ** 2
    return Q, UNIT * e


def _digits(g, m, T):
    """The same form with 60 digits, rounded at the end."""
    key = (id(g), m.tobytes(), T.tobytes())
    if key not in _cache:
        with localcontext() as ctx:
            ctx.prec = PREC
            (H, h, c), Td = g["exact"], _dec(T)
            X, o = _dec(m).dot(Td), Td[-1]
            a = np.outer(h.dot(X), o)
            Q = _flo(X.T.dot(H.dot(X)) + (a + a.T) / 2 + c * np.outer(o, o))
        if len(_cache) >= 256:
            _cache.clear()
        _cache[key] = (g, Q)                                       # g is kept so that its id is not reused
    return _cache[key][1]


def local(M, T):
    """T' M T of a Form or of a matrix."""
    if isinstance(M, Form):
        return M.local(T)
    A = T.T @ M @ T
    return 0.5 * (A + A.T)


def matrix(M):
    """A Form or a matrix as a double-precision matrix."""
    return M.matrix() if isinstance(M, Form) else M


def corner(n, x):
    """Matrix of the constant x in [z; 1], n rows."""
    E = np.zeros((n, n))
    E[-1, -1] = x
    return E


def block(n, A):
    """Matrix A in the first rows and columns of an n x n matrix of zeros."""
    E = np.zeros((n, n))
    E[:len(A), :len(A)] = A
    return E
