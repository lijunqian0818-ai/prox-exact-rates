"""Exact arithmetic over Q(sqrt 2) and the exact PEP data of the 7-step silver schedule.

Helper module for silver7_make_certificate.py (search / generation side).  The verifier
silver7_verify.py does NOT import this file.
"""
from fractions import Fraction as Fr

N = 7


class Q2:
    """a + b*sqrt(2), a, b rational."""
    __slots__ = ("a", "b")

    def __init__(self, a=0, b=0):
        self.a, self.b = Fr(a), Fr(b)

    def __add__(self, o):
        o = _c(o)
        return Q2(self.a + o.a, self.b + o.b)

    __radd__ = __add__

    def __neg__(self):
        return Q2(-self.a, -self.b)

    def __sub__(self, o):
        o = _c(o)
        return Q2(self.a - o.a, self.b - o.b)

    def __rsub__(self, o):
        return _c(o) - self

    def __mul__(self, o):
        o = _c(o)
        return Q2(self.a * o.a + 2 * self.b * o.b, self.a * o.b + self.b * o.a)

    __rmul__ = __mul__

    def inv(self):
        n = self.a * self.a - 2 * self.b * self.b
        return Q2(self.a / n, -self.b / n)

    def __truediv__(self, o):
        return self * _c(o).inv()

    def iszero(self):
        return self.a == 0 and self.b == 0

    def __eq__(self, o):
        o = _c(o)
        return self.a == o.a and self.b == o.b

    def __hash__(self):
        return hash((self.a, self.b))

    def sign(self):
        a, b = self.a, self.b
        if a == 0 and b == 0:
            return 0
        if a >= 0 and b >= 0:
            return 1
        if a <= 0 and b <= 0:
            return -1
        big = a * a > 2 * b * b          # |a| > |b| sqrt 2
        return (1 if a > 0 else -1) if big else (1 if b > 0 else -1)

    def positive(self):
        return self.sign() > 0

    def __float__(self):
        return float(self.a) + float(self.b) * 2 ** 0.5

    def height(self):
        return max(abs(self.a.numerator), self.a.denominator, abs(self.b.numerator), self.b.denominator)

    def s(self):
        """String parsable by sympy."""
        parts = []
        if self.a != 0 or self.b == 0:
            parts.append(str(self.a))
        if self.b != 0:
            parts.append(f"({self.b})*sqrt(2)")
        return " + ".join(parts)

    __repr__ = s


def _c(o):
    return o if isinstance(o, Q2) else Q2(o)


R2 = Q2(0, 1)
STEPS = [R2, Q2(2), R2, Q2(2, 1), R2, Q2(2), R2]
SUM = sum(STEPS, Q2(0))                 # 6 + 5 sqrt 2 = rho^3 - 1
TAU = Q2(1) / (4 * SUM)
AA = Q2(1) / (2 * SUM)                  # slope of the lower-bound instances
DIM = 1 + (N + 1) + 1 + N               # d, g0..g7, gs, s1..s7
NAMES = ["d"] + [f"g{i}" for i in range(N + 1)] + ["gs"] + [f"s{i}" for i in range(1, N + 1)]
NLIN = (N + 1) + N                      # f0..f7, h1..h7  (f_*, h_* eliminated: balance is implied)


def unit(i):
    v = [Q2(0)] * DIM
    v[i] = Q2(1)
    return v


def vadd(u, v, c=1):
    return [x + c * y for x, y in zip(u, v)]


def points():
    d = unit(0)
    g = {i: unit(1 + i) for i in range(N + 1)}
    g["*"] = unit(N + 2)
    s = {i: unit(N + 2 + i) for i in range(1, N + 1)}
    s["*"] = [-q for q in g["*"]]
    x = {"*": [Q2(0)] * DIM, 0: d}
    for i in range(N):
        x[i + 1] = vadd(x[i], vadd(g[i], s[i + 1]), -STEPS[i])
    return d, g, s, x


def outer_sym(u, v, c):
    """c * (u v^T + v u^T)/2 as dict {(i,j): Q2}, sparse."""
    out = {}
    h = c * Q2(Fr(1, 2))
    for i, ui in enumerate(u):
        if ui.iszero():
            continue
        for j, vj in enumerate(v):
            if vj.iszero():
                continue
            t = h * ui * vj
            out[(i, j)] = out.get((i, j), Q2(0)) + t
            out[(j, i)] = out.get((j, i), Q2(0)) + t
    return out


def constraint(kind, i, j):
    """(lin, A): slack = lin . (f0..f7,h1..h7) + <A, G>  (f_* = h_* = 0 convention)."""
    d, g, s, x = points()
    lin = [Q2(0)] * NLIN
    if kind == "f":
        if i != "*":
            lin[i] = lin[i] + 1
        if j != "*":
            lin[j] = lin[j] - 1
        A = outer_sym(g[j], vadd(x[i], x[j], -1), Q2(-1))
        gd = vadd(g[i], g[j], -1)
        for k, v in outer_sym(gd, gd, Q2(Fr(-1, 2))).items():
            A[k] = A.get(k, Q2(0)) + v
    else:
        if i != "*":
            lin[N + i] = lin[N + i] + 1
        if j != "*":
            lin[N + j] = lin[N + j] - 1
        A = outer_sym(s[j], vadd(x[i], x[j], -1), Q2(-1))
    return lin, A


def residual(mult):
    """S = TAU d d^T - sum m_l A_l as a dense DIM x DIM list of Q2."""
    S = [[Q2(0)] * DIM for _ in range(DIM)]
    S[0][0] = TAU
    for (kind, i, j), m in mult.items():
        _, A = constraint(kind, i, j)
        for (p, q), v in A.items():
            S[p][q] = S[p][q] - m * v
    return S


V1 = [Q2(1)] + [AA] * (N + 2) + [Q2(0)] * N
V2 = [Q2(1)] + [Q2(0)] * (N + 2) + [AA] * N
OBJ = [Q2(0)] * NLIN
OBJ[N] = Q2(1)
OBJ[2 * N] = Q2(1)


def linear_system(labels):
    """Rows: function-value balance and S v1 = S v2 = 0.  Returns (A, b) with A m = b."""
    data = [constraint(*l) for l in labels]
    A, b = [], []
    for r in range(NLIN):
        A.append([lin[r] for lin, _ in data])
        b.append(-OBJ[r])
    for vv in (V1, V2):
        cols = []
        for _, Am in data:
            col = [Q2(0)] * DIM
            for (p, q), v in Am.items():
                col[p] = col[p] + v * vv[q]
            cols.append(col)
        for r in range(DIM):
            A.append([c[r] for c in cols])
            b.append(TAU * vv[0] if r == 0 else Q2(0))
    return A, b


def rref(A, b, free_last=None):
    """Gauss-Jordan over Q(sqrt 2).  Returns (pivots, R, rb) or raises if inconsistent."""
    m, n = len(A), len(A[0])
    M = [row[:] + [bb] for row, bb in zip(A, b)]
    order = list(range(n)) if free_last is None else free_last
    piv = []
    r = 0
    for c in order:
        p = next((i for i in range(r, m) if not M[i][c].iszero()), None)
        if p is None:
            continue
        M[r], M[p] = M[p], M[r]
        iv = M[r][c].inv()
        M[r] = [x * iv for x in M[r]]
        for i in range(m):
            if i != r and not M[i][c].iszero():
                f = M[i][c]
                M[i] = [x - f * y for x, y in zip(M[i], M[r])]
        piv.append(c)
        r += 1
    for i in range(r, m):
        if not M[i][n].iszero():
            raise ValueError("inconsistent")
    return piv, M[:r]


def ldl(S, order, npiv):
    """Exact LDL^T with given pivot order; returns squares [(pivot, {idx: coef})] and the
    remaining Schur complement."""
    n = len(S)
    A = [[S[i][j] for j in order] for i in order]
    sq = []
    for k in range(npiv):
        p = A[k][k]
        if not p.positive():
            return None, (k, p)
        pi = p.inv()
        row = [A[k][j] * pi for j in range(n)]
        for i in range(k + 1, n):
            f = A[i][k]
            if f.iszero():
                continue
            for j in range(k + 1, n):
                A[i][j] = A[i][j] - f * row[j]
        sq.append((p, {order[j]: row[j] for j in range(k, n) if not row[j].iszero()}))
        for i in range(k, n):
            A[i][k] = Q2(0)
            A[k][i] = Q2(0)
    rest = [[A[i][j] for j in range(npiv, n)] for i in range(npiv, n)]
    return sq, rest
