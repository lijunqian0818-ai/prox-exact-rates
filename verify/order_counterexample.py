"""Exact verification of the order-sensitivity proposition (the sum rule depends on the order of the steps).

Sum rule (L = 1):  F(x_n) - F_* <= ||x_0 - x_*||^2 / (4 * sum(alpha)).

Part A  exact counterexample for the schedule (2, sqrt2, sqrt2), arithmetic in Q(sqrt 2) with
        exact sign tests (no floating point):  f = one-sided Huber, h = 0, E = R.
Part B  the general "first step overshoots" lower bound  gap = (alpha_0-1)^2 / (4T+2)  (symbolic).
Part C  two-step pair: (9/5, 6/5) violates the sum rule (exact rational run of the instance);
        (6/5, 9/5) satisfies it: exact rational dual certificate (13 multipliers + PSD matrix),
        verified here from scratch with sympy rationals.

Usage: python order_counterexample.py            (verify; also cross-checks the JSON if present)
       python order_counterexample.py --export   (re-write twostep_certificate.json next to the script)
"""
import json
import os
import sys
from fractions import Fraction as Fr
import sympy as sp

HERE = os.path.dirname(os.path.abspath(__file__))
# The two-step certificate is also stored as JSON (written by `--export`); it is looked for next
# to this script and in ../certificates (layout of the public repository).
CERT_NAME = "twostep_certificate.json"
sys.path.insert(0, HERE)
import cert_paths  # noqa: E402
CERT_DIRS = [cert_paths.CERT_DIR]

results = []


def check(name, cond):
    ok = bool(cond)
    results.append(ok)
    print(("PASS" if ok else "FAIL") + "  " + name)
    return ok


# ----------------------------------------------------------------------------------------------
# exact arithmetic in Q(sqrt 2):  a + b*sqrt(2), a, b rational
# ----------------------------------------------------------------------------------------------
class Q2:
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
        n = self.a * self.a - 2 * self.b * self.b      # nonzero unless self == 0
        return Q2(self.a / n, -self.b / n)

    def __truediv__(self, o):
        return self * Q2.c(o).inv()

    def sign(self):
        """Exact sign of a + b sqrt 2."""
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

    def __lt__(self, o):
        return (self - o).sign() < 0

    def __le__(self, o):
        return (self - o).sign() <= 0

    def __gt__(self, o):
        return (self - o).sign() > 0

    def __ge__(self, o):
        return (self - o).sign() >= 0

    def __float__(self):
        return float(self.a) + float(self.b) * 2 ** 0.5


SQ2 = Q2(0, 1)


def huber_instance(c):
    """One-sided Huber: f(x) = x^2/2 for x >= -c, f(x) = -c x - c^2/2 for x <= -c  (c > 0).
    f is C^1, f'(x) = max(x, -c) is nondecreasing and 1-Lipschitz; min f = f(0) = 0."""
    fprime = lambda x: x if x >= -c else -c
    f = lambda x: x * x / 2 if x >= -c else -c * x - c * c / 2
    return f, fprime


def run_gd(steps, c, x0):
    f, fp = huber_instance(c)
    xs = [x0]
    for a in steps:
        xs.append(xs[-1] - a * fp(xs[-1]))
    return xs, f(xs[-1])


# ----------------------------------------------------------------------------------------------
print("Part A: schedule (2, sqrt2, sqrt2)")
steps = [Q2(2), SQ2, SQ2]
S = steps[0] + steps[1] + steps[2]
T = steps[1] + steps[2]
c = Q2(1) / (2 * T + 1)                      # c = 1/(4 sqrt2 + 1) = (4 sqrt2 - 1)/31
check("A1  c = (4 sqrt2 - 1)/31 and 0 < c < 1",
      c == Q2(Fr(-1, 31), Fr(4, 31)) and Q2(0) < c and c < Q2(1))
xs, gap = run_gd(steps, c, Q2(1))
check("A2  x_1 = -1 (first step is a reflection: f'(1) = 1)", xs[1] == Q2(-1))
check("A3  x_1, x_2, x_3 <= -c (all later gradients equal -c)", all(x <= -c for x in xs[1:]))
check("A4  x_2 = -1 + sqrt2 c,  x_3 = -1 + 2 sqrt2 c",
      xs[2] == -1 + SQ2 * c and xs[3] == -1 + 2 * SQ2 * c)
check("A5  gap f(x_3) - f(0) = 1/(8 sqrt2 + 2) = (4 sqrt2 - 1)/62",
      gap == Q2(1) / (8 * SQ2 + 2) and gap == Q2(Fr(-1, 62), Fr(4, 62)))
SR = Q2(1) / (4 * S)                         # ||x_0 - x_*|| = 1
check("A6  sum-rule value 1/(4(2 + 2 sqrt2)) = (sqrt2 - 1)/8", SR == Q2(Fr(-1, 8), Fr(1, 8)))
check("A7  gap - SR = (27 - 15 sqrt2)/248 > 0   (exact sign test: 27^2 = 729 > 450 = 2*15^2)",
      gap - SR == Q2(Fr(27, 248), Fr(-15, 248)) and gap > SR)
print(f"      gap = {float(gap):.12f}, SR = {float(SR):.12f}, ratio = {float(gap)/float(SR):.6f}")
# same function, the two other orders, for information only
for other in ([SQ2, Q2(2), SQ2], [SQ2, SQ2, Q2(2)]):
    _, g2 = run_gd(other, c, Q2(1))
    print(f"      (info) same f, order {[round(float(a), 4) for a in other]}: "
          f"gap = {float(g2):.6f} (<= SR: {g2 <= SR})")

# ----------------------------------------------------------------------------------------------
print("Part B: general lower bound for a schedule (alpha_0, alpha_1, ..., alpha_{n-1}), alpha_0 > 1")
t, Ts = sp.symbols("t T", positive=True)     # t = alpha_0 - 1, T = alpha_1 + ... + alpha_{n-1}
cs = t / (2 * Ts + 1)
xn = -t + Ts * cs
check("B1  x_n = -t (T+1)/(2T+1) and x_n + c = -t T/(2T+1) <= 0 (still in the linear zone)",
      sp.simplify(xn + t * (Ts + 1) / (2 * Ts + 1)) == 0
      and sp.simplify(xn + cs + t * Ts / (2 * Ts + 1)) == 0)
gapB = -cs * xn - cs**2 / 2
check("B2  gap = t^2/(4T + 2)", sp.simplify(gapB - t**2 / (4 * Ts + 2)) == 0)
check("B3  gap - 1/(4(1+t+T)) = [2 t^2 (1+t+T) - (2T+1)] / (4 (2T+1)(1+t+T))",
      sp.simplify(gapB - 1 / (4 * (1 + t + Ts))
                  - (2 * t**2 * (1 + t + Ts) - (2 * Ts + 1)) / (4 * (2 * Ts + 1) * (1 + t + Ts))) == 0)
check("B4  at t = 1 (alpha_0 = 2): 2(2 + T) - (2T + 1) = 3 > 0 for every T >= 0",
      sp.simplify((2 * t**2 * (1 + t + Ts) - (2 * Ts + 1)).subs(t, 1)) == 3)
check("B5  at T = 0 the condition reads 2 alpha (alpha-1)^2 > 1 (one-step threshold of the dimension-one proposition)",
      sp.simplify((2 * t**2 * (1 + t + Ts) - (2 * Ts + 1)).subs(Ts, 0) - (2 * (1 + t) * t**2 - 1)) == 0)

# ----------------------------------------------------------------------------------------------
print("Part C: two-step pair (6/5, 9/5) [holds]  vs  (9/5, 6/5) [fails]")
a0, a1 = Fr(9, 5), Fr(6, 5)
cC = (a0 - 1) / (2 * a1 + 1)
f, fp = huber_instance(cC)
x1 = 1 - a0 * fp(Fr(1))
x2 = x1 - a1 * fp(x1)
gapC = f(x2)
check("C1  (9/5, 6/5): c = 4/17, x_1 = -4/5 <= -c, x_2 = -44/85 <= -c",
      cC == Fr(4, 17) and x1 == Fr(-4, 5) and x2 == Fr(-44, 85) and x1 <= -cC and x2 <= -cC)
check("C2  (9/5, 6/5): gap = 8/85 > 1/12 = sum-rule value", gapC == Fr(8, 85) and gapC > Fr(1, 12))

# --- exact dual certificate for (6/5, 9/5) ---
R = sp.Rational
st = [R(6, 5), R(9, 5)]
n = 2
dim = 7                                         # basis: d, g_0, g_1, g_2, g_*, s_1, s_2
E = sp.eye(dim)
d = E[:, 0]
g = {0: E[:, 1], 1: E[:, 2], 2: E[:, 3], "*": E[:, 4]}
s = {1: E[:, 5], 2: E[:, 6], "*": -E[:, 4]}     # s_* = -g_*  (optimality of x_*)
x = {"*": sp.zeros(dim, 1), 0: d}
for i in range(n):
    x[i + 1] = x[i] - st[i] * (g[i] + s[i + 1])  # s_{i+1} = (x_i - x_{i+1})/alpha_i - g_i
Gs = sp.Matrix(dim, dim, lambda i, j: sp.Symbol(f"G_{min(i, j)}_{max(i, j)}"))
ip = lambda p, q: (p.T * Gs * q)[0, 0]
fv = {0: sp.Symbol("f0"), 1: sp.Symbol("f1"), 2: sp.Symbol("f2"), "*": sp.Symbol("fs")}
hv = {1: sp.Symbol("h1"), 2: sp.Symbol("h2"), "*": sp.Symbol("hs")}
Qf = lambda i, j: fv[i] - fv[j] - ip(g[j], x[i] - x[j]) - R(1, 2) * ip(g[i] - g[j], g[i] - g[j])
Qh = lambda i, j: hv[i] - hv[j] - ip(s[j], x[i] - x[j])
LAM_F = {(0, 1): R(74, 253), (0, 2): R(231, 49358), (1, 0): R(4717, 47212),
         (1, 2): R(32965, 49358), (2, 0): R(1, 29), (2, 1): R(1, 23),
         ("*", 0): R(265, 1628), ("*", 1): R(19, 44), ("*", 2): R(15, 37)}
LAM_H = {(1, 2): R(47, 138), (2, 1): R(10, 69), ("*", 1): R(9, 46), ("*", 2): R(37, 46)}
c3 = check("C3  all 13 multipliers are positive rationals",
           all(v > 0 for v in list(LAM_F.values()) + list(LAM_H.values())))
tau = 1 / (4 * (st[0] + st[1]))
check("C4  tau = 1/12", tau == R(1, 12))
resid = sp.expand(tau * ip(d, d) - (fv[2] + hv[2] - fv["*"] - hv["*"])
                  - sum(cf * Qf(*k) for k, cf in LAM_F.items())
                  - sum(cf * Qh(*k) for k, cf in LAM_H.items()))
vals = list(fv.values()) + list(hv.values())
c5 = check("C5  function values cancel: the residual is a pure quadratic form in the Gram entries",
           all(sp.diff(resid, v) == 0 for v in vals))
Sm = sp.zeros(dim, dim)                         # matrix of the residual quadratic form
for i in range(dim):
    for j in range(dim):
        coef = resid.coeff(Gs[min(i, j), max(i, j)])
        Sm[i, j] = coef if i == j else coef / 2
c6 = check("C6  residual == sum_ij S_ij G_ij with S symmetric rational",
           sp.expand(resid - sum(Sm[i, j] * Gs[i, j] for i in range(dim) for j in range(dim))) == 0
           and Sm == Sm.T and all(e.is_Rational for e in Sm))
N = sp.Matrix([[1, 0, 0, 0, 0, R(1, 6), R(1, 6)], [0, 1, 1, 1, 1, -1, -1]]).T
c7 = check("C7  S N = 0 for two vectors (extremal instance f = 0, h = |x|/6; common-shift direction)",
           (Sm * N).is_zero_matrix)
B = sp.zeros(dim, 5)
for col, row in enumerate([1, 2, 3, 4, 6]):
    B[row, col] = 1
c8 = check("C8  [N | B] is invertible (B completes N to a basis of R^7)",
           sp.Matrix.hstack(N, B).det() != 0)
M = B.T * Sm * B
minors = [M[:k, :k].det() for k in range(1, 6)]
c9 = check("C9  B^T S B is positive definite (5 leading principal minors > 0, exact rationals)",
           all(m.is_Rational and m > 0 for m in minors))
print("      leading minors (exact):", ", ".join(str(m) for m in minors))
print("      leading minors (float):", ", ".join(f"{float(m):.3e}" for m in minors))
check("C10 hence S is PSD and 1/12 ||x_0-x_*||^2 - (F(x_2)-F_*) = sum lam Q + <S, Gram> >= 0",
      c3 and c5 and c6 and c7 and c8 and c9)
# tightness of 1/12 for (6/5, 9/5): f = 0, h = |x|/6, x_0 = 1
x1t = 1 - Fr(6, 5) * Fr(1, 6)
x2t = x1t - Fr(9, 5) * Fr(1, 6)
check("C11 (6/5, 9/5) attains 1/12: f = 0, h = |x|/6 gives x_1 = 4/5, x_2 = 1/2 > 0, gap = 1/12",
      x1t == Fr(4, 5) and x2t == Fr(1, 2) and Fr(1, 6) * x2t == Fr(1, 12))
check("C12 (6/5, 9/5) violates condition (5) of arXiv:2611.32428 at the last step: 9/5 + 1/2 > 2",
      Fr(9, 5) + Fr(1, 2) > 2)


# ----------------------------------------------------------------------------------------------
# JSON form of the certificate of Part C (multipliers are the authoritative data; S, the kernel
# vectors and the minors are derived data stored for the reader and re-derived above).
BASIS = ["d", "g0", "g1", "g2", "gs", "s1", "s2"]
key = lambda k: f"{k[0]},{k[1]}"
CERT = {
    "description": "Two-step proximal gradient, L = 1, stepsizes (6/5, 9/5): dual certificate of "
                   "F(x_2) - F(x_*) <= ||x_0 - x_*||^2 / 12.  Index '*' is the minimiser.",
    "conventions": {
        "Qf[i,j]": "f_i - f_j - <g_j, x_i - x_j> - (1/2)||g_i - g_j||^2 >= 0",
        "Qh[i,j]": "h_i - h_j - <s_j, x_i - x_j> >= 0",
        "points": "x_* = 0, x_0 = d, x_{i+1} = x_i - alpha_i (g_i + s_{i+1}), s_* = -g_*",
        "identity": "tau ||d||^2 - (f_2 + h_2 - f_* - h_*) = sum lam Qf + sum mu Qh + <S, Gram>",
    },
    "steps": [str(v) for v in st],
    "tau": str(tau),
    "basis": BASIS,
    "lam_f": {key(k): str(v) for k, v in LAM_F.items()},
    "mu_h": {key(k): str(v) for k, v in LAM_H.items()},
    "S": [[str(Sm[i, j]) for j in range(dim)] for i in range(dim)],
    "kernel": [[str(N[i, j]) for i in range(dim)] for j in range(2)],
    "complement_basis": [BASIS[r] for r in [1, 2, 3, 4, 6]],
    "leading_minors_of_compression": [str(m) for m in minors],
}
if "--export" in sys.argv:
    out = cert_paths.cert(CERT_NAME)
    with open(out, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(CERT, fh, indent=1)
        fh.write("\n")
    print("wrote", out)
found = [os.path.join(dd, CERT_NAME) for dd in CERT_DIRS if os.path.exists(os.path.join(dd, CERT_NAME))]
if found:
    with open(found[0], encoding="utf-8") as fh:
        J = json.load(fh)
    check("C13 certificate file " + CERT_NAME + " agrees with the data verified above "
          "(multipliers, S, kernel, minors)", J == CERT)
else:
    print("NOTE  " + CERT_NAME + " not found; JSON cross-check C13 skipped")

print("OVERALL:", "PASS" if all(results) else "FAIL", f"({sum(results)}/{len(results)})")
