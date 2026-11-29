"""Exact arithmetic in Q(sqrt 2) and an exact checker for finite PEP data.

Numbers are a + b*sqrt(2) with a, b in Q (fractions.Fraction).  Written from scratch;
PLAN.md 2.3 step 5 mentions sympy for Q(sqrt 2); this class is used instead because it is
much faster on data with 53-bit mantissas, and it is cross-checked against sympy in E0.1.
"""
from fractions import Fraction
import math


def _sgn(q):
    return (q > 0) - (q < 0)


class Q2:
    __slots__ = ("a", "b")

    def __init__(self, a=0, b=0):
        self.a = a if isinstance(a, Fraction) else Fraction(a)
        self.b = b if isinstance(b, Fraction) else Fraction(b)

    @staticmethod
    def of(v):
        return v if isinstance(v, Q2) else Q2(v)

    def __add__(self, o):
        o = Q2.of(o)
        return Q2(self.a + o.a, self.b + o.b)

    __radd__ = __add__

    def __neg__(self):
        return Q2(-self.a, -self.b)

    def __sub__(self, o):
        o = Q2.of(o)
        return Q2(self.a - o.a, self.b - o.b)

    def __rsub__(self, o):
        return Q2.of(o) - self

    def __mul__(self, o):
        o = Q2.of(o)
        if self.b == 0 and o.b == 0:
            return Q2(self.a * o.a)
        return Q2(self.a * o.a + 2 * self.b * o.b, self.a * o.b + self.b * o.a)

    __rmul__ = __mul__

    def inv(self):
        den = self.a * self.a - 2 * self.b * self.b
        if den == 0:
            raise ZeroDivisionError
        return Q2(self.a / den, -self.b / den)

    def __truediv__(self, o):
        return self * Q2.of(o).inv()

    def __rtruediv__(self, o):
        return Q2.of(o) * self.inv()

    def __pow__(self, k):
        r = Q2(1)
        base = self if k >= 0 else self.inv()
        for _ in range(abs(k)):
            r = r * base
        return r

    def sign(self):
        a, b = self.a, self.b
        if b == 0:
            return _sgn(a)
        if a == 0:
            return _sgn(b)
        if a > 0 and b > 0:
            return 1
        if a < 0 and b < 0:
            return -1
        s = _sgn(a * a - 2 * b * b)      # sign of |a| - |b| sqrt 2
        return s if a > 0 else -s

    def __eq__(self, o):
        o = Q2.of(o)
        return self.a == o.a and self.b == o.b

    def __ge__(self, o):
        return (self - o).sign() >= 0

    def __gt__(self, o):
        return (self - o).sign() > 0

    def __le__(self, o):
        return (self - o).sign() <= 0

    def __lt__(self, o):
        return (self - o).sign() < 0

    def __float__(self):
        return float(self.a) + float(self.b) * math.sqrt(2.0)

    def __repr__(self):
        return f"Q2({self.a}, {self.b})"


SQRT2 = Q2(0, 1)
RHO = Q2(1, 1)


def fr(x):
    """Exact value: Fraction from str/int/Fraction, or the exact binary value of a float."""
    if isinstance(x, Q2):
        return x
    if isinstance(x, str):
        return Q2(Fraction(x))
    return Q2(Fraction(x))


def gram_from_factor(P, weights=None):
    """P: list of dim vectors (each a list of r exact numbers).  Returns exact Gram matrix
    G[a][b] = sum_k w_k P[a][k] P[b][k]."""
    dim = len(P)
    r = len(P[0]) if dim else 0
    P = [[Q2.of(v) for v in row] for row in P]
    w = [Q2(1)] * r if weights is None else [Q2.of(v) for v in weights]
    PW = [[row[k] * w[k] for k in range(r)] for row in P]
    G = [[None] * dim for _ in range(dim)]
    for a in range(dim):
        for b in range(a, dim):
            acc = Q2(0)
            ra, rb = PW[a], P[b]
            for k in range(r):
                acc = acc + ra[k] * rb[k]
            G[a][b] = acc
            G[b][a] = acc
    return G


def exact_check(steps, gram, fvals, hvals, c=None):
    """Exact verification of finite prox-gradient data (L = 1, x_* = 0, f_* = h_* = 0).

    Basis order of `gram`: d, g_0..g_n, g_*, s_1..s_n  (s_* = -g_*), dim = 2n + 3.
    Iterates are *defined* by x_{t+1} = x_t - steps[t] (g_t + s_{t+1}), so the iteration
    relation holds by construction.  Checks all smooth-convex interpolation inequalities
    (points 0..n, *), all subgradient inequalities (points 1..n, *), ||d||^2 <= 1 and,
    if c is given, compares the objective f_n + h_n with c.
    Returns dict(feasible, min_slack (float), n_violated, norm_ok, obj (Q2), cmp_c).
    """
    n = len(steps)
    steps = [Q2.of(s) for s in steps]
    f = {i: Q2.of(fvals[i]) for i in range(n + 1)}
    f["*"] = Q2(0)
    h = {i: Q2.of(hvals[i - 1]) for i in range(1, n + 1)}
    h["*"] = Q2(0)
    one = Q2(1)
    g = {i: {1 + i: one} for i in range(n + 1)}
    g["*"] = {n + 2: one}
    s = {i: {n + 2 + i: one} for i in range(1, n + 1)}
    s["*"] = {n + 2: -one}

    def lin(u, cu, v, cv):
        out = {}
        for k, val in u.items():
            out[k] = val * cu
        for k, val in v.items():
            out[k] = out.get(k, Q2(0)) + val * cv
        return out

    x = {"*": {}, 0: {0: one}}
    for t in range(n):
        gs_ = lin(g[t], one, s[t + 1], one)
        x[t + 1] = lin(x[t], one, gs_, -steps[t])

    def ip(u, v):
        acc = Q2(0)
        for ka, va in u.items():
            row = gram[ka]
            for kb, vb in v.items():
                acc = acc + va * vb * row[kb]
        return acc

    half = Q2(Fraction(1, 2))
    min_slack = None
    nviol = 0
    worst = None
    fpts = list(range(n + 1)) + ["*"]
    for i in fpts:
        for j in fpts:
            if i == j:
                continue
            dg = lin(g[i], one, g[j], -one)
            q = f[i] - f[j] - ip(g[j], lin(x[i], one, x[j], -one)) - half * ip(dg, dg)
            if q.sign() < 0:
                nviol += 1
            if min_slack is None or q < min_slack:
                min_slack, worst = q, ("f", i, j)
    hpts = list(range(1, n + 1)) + ["*"]
    for i in hpts:
        for j in hpts:
            if i == j:
                continue
            q = h[i] - h[j] - ip(s[j], lin(x[i], one, x[j], -one))
            if q.sign() < 0:
                nviol += 1
            if min_slack is None or q < min_slack:
                min_slack, worst = q, ("h", i, j)
    norm_ok = gram[0][0] <= one
    obj = f[n] + h[n]
    out = dict(feasible=(nviol == 0 and norm_ok), min_slack=float(min_slack), worst=str(worst),
               n_violated=nviol, norm_ok=bool(norm_ok), norm_sq=float(gram[0][0]), obj=obj,
               obj_float=float(obj))
    if c is not None:
        out["cmp_c"] = (obj - Q2.of(c)).sign()     # +1: obj > c, 0: equal, -1: obj < c
    return out
