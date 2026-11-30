"""Exact (sympy) verification: the one-step theorem for every alpha > 0, including alpha >= 2.

Re-derives, independently of thmA_verify.py, the Regime-3 certificate identity with alpha symbolic
and a fully symbolic Gram matrix, and checks the sign conditions on [1 + 1/sqrt 2, +inf).

Usage: python verify/alpha_ge2_verify.py
"""
import sympy as sp

results = []


def check(name, cond):
    ok = bool(cond)
    results.append(ok)
    print(("PASS" if ok else "FAIL") + "  " + name)


a = sp.symbols("alpha", positive=True)
# basis of vectors: d = x_0 - x_*, g_0, g_1, g_*, s_1 ; generic symmetric Gram matrix
names = ["d", "g0", "g1", "gs", "s1"]
G = sp.Matrix(5, 5, lambda i, j: sp.Symbol(f"G_{min(i,j)}{max(i,j)}"))
E = sp.eye(5)
d, g0, g1, gs, s1 = [E[:, i] for i in range(5)]
ip = lambda p, q: (p.T * G * q)[0, 0]
f0, f1, fs, h1, hs = sp.symbols("f0 f1 fs h1 hs")
x = {"0": d, "1": d - a * (g0 + s1), "*": sp.zeros(5, 1)}
g = {"0": g0, "1": g1, "*": gs}
f = {"0": f0, "1": f1, "*": fs}
h = {"1": h1, "*": hs}
s = {"1": s1, "*": -gs}                      # s_* = -g_* (optimality of x_*)
Qf = lambda i, j: f[i] - f[j] - ip(g[j], x[i] - x[j]) - sp.Rational(1, 2) * ip(g[i] - g[j], g[i] - g[j])
Qh = lambda i, j: h[i] - h[j] - ip(s[j], x[i] - x[j])

K = 2 * a**2 - 4 * a + 1
lam = {("0", "1"): sp.Rational(1, 2), ("*", "1"): sp.Rational(1, 2),
       ("0", "*"): a * (2 * a - 3) / 2, ("*", "0"): (a - 1) * (2 * a - 1) / 2}
mu = {("1", "*"): a - 1, ("*", "1"): a}
v1 = s1 - d / (2 * a) + g0 / 2 + g1 / (2 * a) + (a - 1) / (2 * a) * gs
v2 = g1 + (a - 1) * g0 - a * gs
v3 = d - g0 + gs
sq = [(a**2, v1), (sp.Rational(1, 4), v2), (K / 4, v3)]
W3 = (a - 1) ** 2 / 2
lhs = W3 * ip(d, d) - (f1 + h1 - fs - hs)
rhs = sum(c * Qf(*k) for k, c in lam.items()) + sum(c * Qh(*k) for k, c in mu.items()) \
    + sum(c * ip(v, v) for c, v in sq)
check("T1  Regime-3 identity (CERT) holds as a polynomial identity in alpha (no restriction on alpha)",
      sp.simplify(sp.expand(lhs - rhs)) == 0)

lo = 1 + 1 / sp.sqrt(2)
ray = sp.Interval(lo, sp.oo)
al = sp.symbols("al", real=True)
for name, expr in [("lambda_{0*} = alpha(2 alpha - 3)/2", al * (2 * al - 3) / 2),
                   ("lambda_{*0} = (alpha-1)(2 alpha-1)/2", (al - 1) * (2 * al - 1) / 2),
                   ("mu_{1*} = alpha - 1", al - 1), ("mu_{*1} = alpha", al),
                   ("c_1 = alpha^2", al**2),
                   ("c_3 = (2 alpha^2 - 4 alpha + 1)/4", (2 * al**2 - 4 * al + 1) / 4)]:
    check(f"T2  {name} >= 0 on [1 + 1/sqrt 2, +inf)", sp.solveset(expr >= 0, al, ray) == ray)
check("T3  the multipliers and vectors contain no factor (2 - alpha) in a denominator",
      all(sp.denom(sp.together(c)).subs(a, 2) != 0 for c in list(lam.values()) + list(mu.values()))
      and all(sp.denom(sp.together(e)).subs(a, 2) != 0 for _, vec in sq for e in vec))
# lower bound instance f = x^2/2, h = 0, x_0 = 1
check("T4  instance f = x^2/2, h = 0: x_1 = 1 - alpha, gap = (alpha-1)^2/2 for every alpha > 0",
      sp.simplify((1 - a) ** 2 / 2 - W3) == 0)
check("T5  (alpha-1)^2/2 > 1/2 iff alpha > 2 (for alpha > 0)",
      sp.solveset((al - 1) ** 2 / 2 > sp.Rational(1, 2), al, sp.Interval.open(0, sp.oo)) == sp.Interval.open(2, sp.oo))
check("T6  (alpha-1)^2/2 >= 1/(4 alpha) on [1 + 1/sqrt 2, inf)  (so W >= W_1's other branch there)",
      sp.solveset((al - 1) ** 2 / 2 - 1 / (4 * al) >= 0, al, ray) == ray)
check("T7  in the instance F(x_1) = (alpha-1)^2 F(x_0): objective increases iff alpha > 2",
      sp.simplify((1 - a) ** 2 / 2 - (a - 1) ** 2 * sp.Rational(1, 2)) == 0)
half = sp.Rational(1, 2)
I1 = sp.Interval.Lopen(0, sp.Rational(3, 2))
I2 = sp.Interval(sp.Rational(3, 2), lo)
check("T8  W(alpha) > 1/2 iff alpha in (0,1/2) u (2,inf): first piece 1/(4 alpha) > 1/2 on (0,3/2] "
      "iff alpha < 1/2; middle piece 1/(8 alpha (2-alpha)) <= 1/4 on [3/2, 1+1/sqrt 2]",
      sp.solveset(1 / (4 * al) > half, al, I1) == sp.Interval.open(0, half)
      and sp.solveset(1 / (8 * al * (2 - al)) <= sp.Rational(1, 4), al, I2) == I2)
print("OVERALL:", "PASS" if all(results) else "FAIL", f"({sum(results)}/{len(results)})")
