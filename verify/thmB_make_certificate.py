"""Generate the exact certificate of the three-step silver bound (silver 3-step proximal GD) and write
certificates/thmB_certificate.json.

The multipliers below were found numerically (dual SDP solution + facial reduction; that search
code is not part of this repository) and then identified in Q(sqrt 2) by solving the
linear system exactly.  This script
  1. builds the residual matrix  S = tau*d d^T - sum lam A^f - sum mu A^h  exactly,
  2. computes an exact LDL^T factorisation over Q(sqrt 2) (7 pivots, pivot order fixed),
  3. checks the remaining 2x2 Schur complement is exactly zero,
  4. writes multipliers and squares as strings.
It is NOT the verifier: thmB_verify.py re-checks everything from the JSON alone.

Usage (from the repository root):  python verify/thmB_make_certificate.py
"""
import json
import os
from fractions import Fraction as Fr

import sympy as sp

r2 = sp.sqrt(2)
NAMES = ["d", "g0", "g1", "g2", "g3", "gs", "s1", "s2", "s3"]  # gs = grad f(x_*)
STEPS = [r2, sp.Integer(2), r2]
TAU = (r2 - 1) / 8  # = 1/(4*(2+2*sqrt 2)) = 1/(4 rho^2 - 4)

H = sp.Rational(1, 2)
LAM = {  # (i, j) -> multiplier of Qf_ij ; "s" stands for the minimiser x_*
    ("0", "1"): H - r2 / 4,
    ("1", "2"): (r2 - 1) / 2,
    ("1", "3"): (r2 - 1) / 2,
    ("2", "3"): H,
    ("s", "0"): H - r2 / 4,
    ("s", "1"): 5 * r2 / 4 - sp.Rational(3, 2),
    ("s", "2"): 1 - r2 / 2,
    ("s", "3"): 1 - r2 / 2,
}
MU = {  # (i, j) -> multiplier of Qh_ij
    ("1", "2"): (r2 - 1) / 4,
    ("2", "1"): (r2 - 1) / 4,
    ("1", "3"): H - r2 / 4,
    ("2", "3"): r2 / 4,
    ("s", "1"): H - r2 / 4,
    ("s", "2"): r2 / 4,
    ("s", "3"): H,
}
PIVOT_ORDER = ["s1", "g2", "d", "g3", "s3", "gs", "g0", "g1", "s2"]
SOS_SCALE = sp.Rational(1, 8)  # residual = SOS_SCALE * sum_k coef_k * (form_k)^2


class Q2:
    """a + b*sqrt(2) with rational a, b."""
    __slots__ = ("a", "b")

    def __init__(self, a, b=0):
        self.a, self.b = Fr(a), Fr(b)

    def __add__(self, o):
        return Q2(self.a + o.a, self.b + o.b)

    def __sub__(self, o):
        return Q2(self.a - o.a, self.b - o.b)

    def __mul__(self, o):
        return Q2(self.a * o.a + 2 * self.b * o.b, self.a * o.b + self.b * o.a)

    def inv(self):
        n = self.a * self.a - 2 * self.b * self.b
        return Q2(self.a / n, -self.b / n)

    def iszero(self):
        return self.a == 0 and self.b == 0

    def positive(self):
        a, b = self.a, self.b
        if a >= 0 and b >= 0:
            return a > 0 or b > 0
        if a <= 0 and b <= 0:
            return False
        return a * a > 2 * b * b if a > 0 else 2 * b * b > a * a

    def s(self):
        return str(sp.nsimplify(sp.Rational(self.a.numerator, self.a.denominator)
                                + sp.Rational(self.b.numerator, self.b.denominator) * r2))


def to_q2(e):
    e = sp.expand(e)
    a = e.subs(r2, 0)
    b = sp.expand((e - a) / r2)
    assert a.is_Rational and b.is_Rational, e
    return Q2(Fr(int(a.p), int(a.q)), Fr(int(b.p), int(b.q)))


def residual_matrix():
    dim = 9
    E = sp.eye(dim)
    d = E[:, 0]
    g = {str(i): E[:, 1 + i] for i in range(4)}
    g["s"] = E[:, 5]
    s = {str(i): E[:, 5 + i] for i in (1, 2, 3)}
    s["s"] = -g["s"]
    x = {"s": sp.zeros(dim, 1), "0": d}  # coordinates of x_i - x_*
    for i in range(3):
        x[str(i + 1)] = x[str(i)] - STEPS[i] * (g[str(i)] + s[str(i + 1)])

    def sym(u, v):
        return (u * v.T + v * u.T) / 2

    S = TAU * d * d.T
    for (i, j), l in LAM.items():
        S -= l * (-sym(g[j], x[i] - x[j]) - (g[i] - g[j]) * (g[i] - g[j]).T / 2)
    for (i, j), m in MU.items():
        S -= m * (-sym(s[j], x[i] - x[j]))
    return S.applyfunc(sp.expand)


def main():
    S = residual_matrix()
    scale_inv = 1 / SOS_SCALE
    order = [NAMES.index(v) for v in PIVOT_ORDER]
    A = [[to_q2(scale_inv * S[i, j]) for j in order] for i in order]
    n = 9
    squares = []
    for k in range(7):
        p = A[k][k]
        assert p.positive(), ("non-positive pivot", k)
        pi = p.inv()
        row = [A[k][j] * pi for j in range(n)]
        for i in range(k + 1, n):
            f = A[i][k]
            for j in range(k + 1, n):
                A[i][j] = A[i][j] - f * row[j]
        for i in range(k, n):
            A[i][k] = Q2(0)
            A[k][i] = Q2(0)
        squares.append({"coef": p.s(),
                        "form": {PIVOT_ORDER[j]: row[j].s() for j in range(n) if not row[j].iszero()}})
    assert all(A[i][j].iszero() for i in (7, 8) for j in (7, 8)), "Schur complement not zero"

    cert = {
        "theorem": "B (silver 3-step proximal gradient descent, L = 1)",
        "conventions": {
            "points": "0,1,2,3 = iterates x_0..x_3 ; s = minimiser x_*",
            "vectors": {"d": "x_0 - x_*", "g0..g3": "grad f(x_i)", "gs": "grad f(x_*)",
                        "s1..s3": "s_{i+1} = (x_i - x_{i+1})/alpha_i - g_i  in  subdiff h(x_{i+1})",
                        "ss": "s_* = -gs  in  subdiff h(x_*)"},
            "Qf_ij": "f(x_i) - f(x_j) - <g_j, x_i - x_j> - (1/2)*||g_i - g_j||^2  >= 0",
            "Qh_ij": "h(x_i) - h(x_j) - <s_j, x_i - x_j>  >= 0",
            "identity": "tau*||d||^2 - (F(x_3) - F(x_*)) = sum lam_ij*Qf_ij + sum mu_ij*Qh_ij "
                        "+ sos_scale * sum_k coef_k * <form_k, form_k>",
        },
        "steps": [str(a) for a in STEPS],
        "tau": str(sp.nsimplify(TAU)),
        "lambda": {f"{i},{j}": str(v) for (i, j), v in LAM.items()},
        "mu": {f"{i},{j}": str(v) for (i, j), v in MU.items()},
        "sos_scale": str(SOS_SCALE),
        "sos": squares,
        "kernel_of_residual": {
            "v1 (f = a*x, h = indicator of x>=0)": {"d": "1", "g0": "a", "g1": "a", "g2": "a", "g3": "a", "gs": "a"},
            "v2 (f = 0, h = a*|x|)": {"d": "1", "s1": "a", "s2": "a", "s3": "a"},
            "a": "(sqrt(2) - 1)/4",
        },
    }
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import cert_paths
    out = cert_paths.cert("thmB_certificate.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(cert, fh, indent=2)
    print("wrote", out)
    for sq in squares:
        print(" ", sq["coef"], "* (", " + ".join(f"({c})*{v}" for v, c in sq["form"].items()), ")^2")


if __name__ == "__main__":
    main()
