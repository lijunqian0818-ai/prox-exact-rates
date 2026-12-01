"""Exact check: the dual point of Drori's thesis (2014, Section 2.8) is NOT feasible at the
silver schedules (sqrt2, 2, sqrt2) and (sqrt2, 2, sqrt2, 2+sqrt2, sqrt2, 2, sqrt2), and at the
silver schedules with 15 and 31 steps (checks W1-W2, X1-X2).

Setting (L = 1).  For a schedule h = (h_0, ..., h_{N-1}) the thesis (p.37) gives explicit dual
multipliers a_i, b_i, c_i, d_i, e = 1/(4 sum h) and the slack matrix
    S-hat = e E + sum_{i=1}^{N-1} a_i A_i + sum_{i=0}^{N-1} (b_i B_i + c_i C_i) + sum_{i=0}^{N} d_i D_i
(a symmetric matrix of size 2N+4, basis x_0..x_N, g_0..g_N, x_*, g_*).  That dual point proves
the sum rule iff S-hat is positive semidefinite.

What is verified here, in exact arithmetic over Q(sqrt 2) (numbers p + q sqrt 2 with p, q
rational; signs decided by comparing squares; no floating point in any PASS/FAIL decision):
  * the multipliers are nonnegative and satisfy the linear dual constraints, so the only way the
    dual point can fail is S-hat not being PSD;
  * for each silver schedule an explicit integer vector v with v^T S-hat v < 0.
Hence S-hat is indefinite at both schedules: Drori's dual point does not certify the sum rule
there.  (This says nothing about other dual points: the sum rule does hold at both schedules, by
the certificates verified in thmB_verify.py and silver7_verify.py.)

Sanity checks of the builder: (i) on rational schedules it reproduces the matrices and the exact
PSD verdicts of drori_check.py (independent code path with Fractions); (ii) N = 1, h = 3/2 is PSD
and h = 151/100 is not.

Usage:  python drori_silver_exact.py        (standard library only)
"""
import sys
from fractions import Fraction as Fr

results = []


def check(name, cond):
    ok = bool(cond)
    results.append(ok)
    print(("PASS" if ok else "FAIL") + "  " + name)
    return ok


class Q2:
    """p + q*sqrt(2), p, q rational: exact field arithmetic and exact sign."""
    __slots__ = ("a", "b")

    def __init__(self, a, b=0):
        self.a, self.b = Fr(a), Fr(b)

    @staticmethod
    def c(x):
        return x if isinstance(x, Q2) else Q2(x)

    def __add__(self, o):
        o = Q2.c(o)
        return Q2(self.a + o.a, self.b + o.b)

    __radd__ = __add__

    def __neg__(self):
        return Q2(-self.a, -self.b)

    def __sub__(self, o):
        return self + (-Q2.c(o))

    def __rsub__(self, o):
        return Q2.c(o) - self

    def __mul__(self, o):
        o = Q2.c(o)
        return Q2(self.a * o.a + 2 * self.b * o.b, self.a * o.b + self.b * o.a)

    __rmul__ = __mul__

    def inv(self):
        n = self.a * self.a - 2 * self.b * self.b      # norm; nonzero unless self == 0
        if n == 0:
            raise ZeroDivisionError("division by zero in Q(sqrt 2)")
        return Q2(self.a / n, -self.b / n)

    def __truediv__(self, o):
        return self * Q2.c(o).inv()

    def __rtruediv__(self, o):
        return Q2.c(o) * self.inv()

    def sign(self):
        a, b = self.a, self.b
        sa, sb = (a > 0) - (a < 0), (b > 0) - (b < 0)
        if sa == 0:
            return sb
        if sb == 0 or sa == sb:
            return sa
        cmp = a * a - 2 * b * b                        # opposite signs: compare a^2 with 2 b^2
        return sa * ((cmp > 0) - (cmp < 0))

    def __eq__(self, o):
        o = Q2.c(o)
        return self.a == o.a and self.b == o.b

    def __hash__(self):
        return hash((self.a, self.b))

    def __float__(self):
        return float(self.a) + float(self.b) * 2 ** 0.5

    def __repr__(self):
        if self.b == 0:
            return str(self.a)
        if self.a == 0:
            return f"({self.b})*sqrt2"
        return f"{self.a} + ({self.b})*sqrt2"


def sgn(x):
    x = Q2.c(x)
    return x.sign()


SQ2 = Q2(0, 1)


def multipliers(h):
    """Thesis p.37.  Returns a_0..a_{N-1} (a_0 = 0), b_0..b_{N-1}, c_0..c_{N-1}, d_0..d_N, e."""
    N = len(h)
    S = sum(h, Q2(0))
    P = [sum(h[:i], Q2(0)) for i in range(N + 1)]
    hx = list(h) + [Q2(1)]                 # h_N arbitrary ("not actually used"); only a_N h_N = 1 matters
    a = [Q2(0)] + [P[i] / (hx[i] * (2 * S - P[i])) for i in range(1, N + 1)]
    b = []
    for i in range(N):
        if i == N - 1:
            b.append(1 / h[N - 1] - a[N - 1])                    # b_{N-1} = 1/h_{N-1} - a_{N-1}
        elif i == 0:
            b.append(h[1] / h[0] * a[1])                         # b_0 = (h_1/h_0) a_1
        else:
            b.append(h[i + 1] / h[i] * a[i + 1] - a[i])
    c = [P[i + 1] / (2 * S - P[i]) for i in range(N)]
    d = [c[0]] + [c[i] - c[i - 1] for i in range(1, N)] + [1 - c[N - 1]]
    e = 1 / (4 * S)
    return a[:N], b, c, d, e


def slack_matrix(h):
    """S-hat over Q(sqrt 2), from the matrices of the thesis (p.36):
       A_i = sym[(u_i-u_{i+1})(u_i-u_{i+1})^T - h_i v_i (u_i-u_{i+1})^T]
       B_i = sym[(u_i-u_{i+1})(u_*-u_{i+1})^T - h_i v_i (u_*-u_{i+1})^T]
       C_i = (1/2)(v_{i+1}-v_i)(v_{i+1}-v_i)^T + sym[v_{i+1}(u_i-u_{i+1})^T]
       D_i = (1/2)(v_i-v_*)(v_i-v_*)^T + sym[v_i(u_*-u_i)^T],   E = (u_0-u_*)(u_0-u_*)^T
    with u_i, v_i, u_*, v_* the coordinate vectors of x_i, g_i, x_*, g_*."""
    N = len(h)
    n = 2 * N + 4
    a, b, c, d, e = multipliers(h)
    M = [[Q2(0) for _ in range(n)] for _ in range(n)]
    half = Fr(1, 2)

    def add(w, p, q):                      # M += w * sym(p q^T), p, q sparse {index: rational}
        for i, pi in p.items():
            for j, qj in q.items():
                t = w * (pi * qj * half)
                M[i][j] = M[i][j] + t
                M[j][i] = M[j][i] + t

    U = lambda i: i
    V = lambda i: N + 1 + i
    us, vs = 2 * N + 2, 2 * N + 3
    add(e, {U(0): 1, us: -1}, {U(0): 1, us: -1})
    for i in range(N):
        dx = {U(i): 1, U(i + 1): -1}
        ds = {us: 1, U(i + 1): -1}
        if i >= 1:
            add(a[i], dx, dx)
            add(-(a[i] * h[i]), {V(i): 1}, dx)
        add(b[i], dx, ds)
        add(-(b[i] * h[i]), {V(i): 1}, ds)
        dg = {V(i + 1): 1, V(i): -1}
        add(c[i] * half, dg, dg)
        add(c[i], {V(i + 1): 1}, dx)
    for i in range(N + 1):
        dg = {V(i): 1, vs: -1}
        add(d[i] * half, dg, dg)
        add(d[i], {V(i): 1}, {us: 1, U(i): -1})
    return M


def quad(M, v):
    n = len(M)
    tot = Q2(0)
    for i in range(n):
        if v[i] == 0:
            continue
        for j in range(n):
            if v[j] != 0:
                tot = tot + M[i][j] * (v[i] * v[j])
    return tot


def exact_psd(M):
    """Exact PSD test by symmetric elimination over Q(sqrt 2)."""
    n = len(M)
    M = [row[:] for row in M]
    for k in range(n):
        s = sgn(M[k][k])
        if s < 0:
            return False
        if s == 0:
            if any(sgn(M[k][j]) != 0 for j in range(k + 1, n)):
                return False
            continue
        for i in range(k + 1, n):
            if sgn(M[i][k]) != 0:
                fac = M[i][k] / M[k][k]
                for j in range(k, n):
                    M[i][j] = M[i][j] - fac * M[k][j]
    return True


def dual_ok(h):
    """Multipliers nonnegative and linear dual constraints (function-value balance) hold exactly."""
    N = len(h)
    a, b, c, d, e = multipliers(h)
    nonneg = all(sgn(t) >= 0 for t in a + b + c + d + [e])
    lin = [c[0] - d[0]] + [c[i] - c[i - 1] - d[i] for i in range(1, N)] + [c[N - 1] + d[N] - 1]
    return nonneg and all(sgn(t) == 0 for t in lin)


# ---------------------------------------------------------------------------------- sanity
print("Sanity of the builder")
try:
    import os
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import drori_check as dc           # independent builder (Fractions) from the earlier check
    cases = [[Fr(1)], [Fr(3, 2)], [Fr(151, 100)], [Fr(1), Fr(8, 5)], [Fr(8, 5), Fr(3, 2)],
             [Fr(6, 5), Fr(9, 5)], [Fr(2, 5), Fr(9, 10), Fr(8, 5)], [Fr(1)] * 4 + [Fr(19, 10)]]
    same_mat, same_psd = True, True
    for hq in cases:
        M1 = slack_matrix([Q2(t) for t in hq])
        M0 = dc.exact_S(hq)
        same_mat = same_mat and all(M1[i][j] == Q2(M0[i][j]) for i in range(len(M0)) for j in range(len(M0)))
        same_psd = same_psd and (exact_psd(M1) == dc.exact_psd(M0)[0])
    check("S0  rational schedules: same matrix and same exact PSD verdict as drori_check.py (8 schedules)",
          same_mat and same_psd)
except ImportError as exc:             # numpy missing: the cross-check is skipped, not failed
    print("NOTE  cross-check against drori_check.py skipped (" + str(exc) + ")")
check("S1  N = 1: S-hat PSD at h = 3/2, not PSD at h = 151/100",
      exact_psd(slack_matrix([Q2(Fr(3, 2))])) and not exact_psd(slack_matrix([Q2(Fr(151, 100))])))
check("S2  (1, 8/5): S-hat PSD;  (6/5, 9/5): S-hat not PSD",
      exact_psd(slack_matrix([Q2(1), Q2(Fr(8, 5))])) and not exact_psd(slack_matrix([Q2(Fr(6, 5)), Q2(Fr(9, 5))])))

# ---------------------------------------------------------------------------------- silver
SILVER3 = [SQ2, Q2(2), SQ2]
SILVER7 = [SQ2, Q2(2), SQ2, Q2(2, 1), SQ2, Q2(2), SQ2]


def witness(N, i):
    """v = (e_{x_i} - e_{x_{i+1}}) + (e_{g_i} - e_{g_{i+1}}): the direction x_i - x_{i+1} = g_i - g_{i+1}."""
    v = [0] * (2 * N + 4)
    v[i], v[i + 1] = 1, -1
    v[N + 1 + i], v[N + 2 + i] = 1, -1
    return v


print("Three-step silver schedule (sqrt2, 2, sqrt2)")
M3 = slack_matrix(SILVER3)
check("T1  multipliers >= 0 and linear dual constraints hold exactly", dual_ok(SILVER3))
check("T2  S-hat is symmetric", all(M3[i][j] == M3[j][i] for i in range(10) for j in range(10)))
v3 = witness(3, 1)                      # step of length 2 (index 1)
q3 = quad(M3, v3)
print("      v = e_x1 - e_x2 + e_g1 - e_g2;   v^T S-hat v =", q3, f"= {float(q3):.12f}")
check("T3  v^T S-hat v < 0 (exact sign in Q(sqrt 2))  =>  S-hat is not PSD", sgn(q3) < 0)
check("T4  exact elimination also reports: not PSD", not exact_psd(M3))

print("Seven-step silver schedule (sqrt2, 2, sqrt2, 2+sqrt2, sqrt2, 2, sqrt2)")
M7 = slack_matrix(SILVER7)
check("U1  multipliers >= 0 and linear dual constraints hold exactly", dual_ok(SILVER7))
check("U2  S-hat is symmetric", all(M7[i][j] == M7[j][i] for i in range(18) for j in range(18)))
v7 = witness(7, 3)                      # step of length 2 + sqrt2 (index 3)
q7 = quad(M7, v7)
print("      v = e_x3 - e_x4 + e_g3 - e_g4;   v^T S-hat v =", q7, f"= {float(q7):.12f}")
check("U3  v^T S-hat v < 0 (exact sign in Q(sqrt 2))  =>  S-hat is not PSD", sgn(q7) < 0)
check("U4  exact elimination also reports: not PSD", not exact_psd(M7))


def silver(k):
    """pi^(k): step t (1-based) is 1 + rho^(v-1), v = 2-adic valuation of t, rho = 1 + sqrt 2."""
    rho, rinv = Q2(1, 1), Q2(-1, 1)           # rho^{-1} = sqrt2 - 1
    out = []
    for t in range(1, 2 ** k):
        v = (t & -t).bit_length() - 1
        p = rinv if v == 0 else Q2(1)
        for _ in range(v - 1):
            p = p * rho
        out.append(Q2(1) + p)
    return out


check("V0  silver(2), silver(3) reproduce the schedules used above",
      silver(2) == SILVER3 and silver(3) == SILVER7)
for k, tag in ((4, "W"), (5, "X")):
    sch = silver(k)
    N = len(sch)
    print(f"{N}-step silver schedule pi^({k})")
    MK = slack_matrix(sch)
    check(f"{tag}1  multipliers >= 0 and linear dual constraints hold exactly", dual_ok(sch))
    mid = N // 2                            # the longest step, 1 + rho^(k-2)
    vk = witness(N, mid)
    qk = quad(MK, vk)
    print(f"      v = e_x{mid} - e_x{mid + 1} + e_g{mid} - e_g{mid + 1};   v^T S-hat v =", qk,
          f"= {float(qk):.12f}")
    check(f"{tag}2  v^T S-hat v < 0 (exact sign in Q(sqrt 2))  =>  S-hat is not PSD", sgn(qk) < 0)

print("OVERALL:", "PASS" if all(results) else "FAIL", f"({sum(results)}/{len(results)})")
sys.exit(0 if all(results) else 1)
