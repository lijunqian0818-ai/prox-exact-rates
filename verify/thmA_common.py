"""Shared symbolic machinery for the one-step certificates (one proximal gradient step).

Gram basis (x_* = 0 w.l.o.g. by translation):  d = x_0 - x_*, g0, g1, gs (= grad f(x_*)), s1.
x_1 = d - a*(g0 + s1),  s_* = -gs.
Inner products are represented by commutative symbols: a vector is a linear
form in the basis symbols and <u, v> is the expanded product u*v
(the monomial b_i*b_j stands for <b_i, b_j>).  A polynomial identity in the
commuting symbols is therefore exactly an identity that holds for every Gram
matrix, i.e. in every real inner product space.
"""
import sympy as sp

a = sp.Symbol("alpha", positive=True)
d, g0, g1, gs, s1 = sp.symbols("d g0 g1 gs s1", real=True)
f0, f1, fs, h1, hs = sp.symbols("f0 f1 fs h1 hs", real=True)
BASIS = [d, g0, g1, gs, s1]

X = {"0": d, "1": d - a * (g0 + s1), "*": sp.Integer(0)}
Gf = {"0": g0, "1": g1, "*": gs}
Fv = {"0": f0, "1": f1, "*": fs}
Sh = {"1": s1, "*": -gs}
Hv = {"1": h1, "*": hs}


def f_slack(i, j):
    """f_i - f_j - <g_j, x_i - x_j> - 1/2 ||g_i - g_j||^2  (>= 0 for convex 1-smooth f)."""
    return Fv[i] - Fv[j] - Gf[j] * (X[i] - X[j]) - sp.Rational(1, 2) * (Gf[i] - Gf[j]) ** 2


def h_slack(i, j):
    """h_i - h_j - <s_j, x_i - x_j>  (>= 0 when s_j is a subgradient of h at x_j)."""
    return Hv[i] - Hv[j] - Sh[j] * (X[i] - X[j])


def residual(W, lam, mu):
    """W*||d||^2 - (F_1 - F_*) - sum lam*f_slack - sum mu*h_slack."""
    r = W * d ** 2 - (f1 + h1 - fs - hs)
    for (i, j), v in lam.items():
        r -= v * f_slack(i, j)
    for (i, j), v in mu.items():
        r -= v * h_slack(i, j)
    return sp.expand(r)


def quad_matrix(expr):
    """Symmetric matrix of a quadratic form in BASIS."""
    expr = sp.expand(expr)
    n = len(BASIS)
    M = sp.zeros(n, n)
    for i in range(n):
        for j in range(n):
            c = expr.coeff(BASIS[i], 1).coeff(BASIS[j], 1) if i != j else expr.coeff(BASIS[i], 2)
            M[i, j] = c if i == j else c / 2
    return M
