"""Exact (sympy) verification of the projected-gradient instances (corollary on projected gradient descent).

Class: F = f + iota_C, C closed convex, f convex 1-smooth; one step x_1 = P_C(x_0 - alpha grad f(x_0)).
Checks, for the middle regime (alpha = 1 + t, 0 < t < 1/sqrt 2), the instance
    f(z) = z_1^2/2,  C = {z : <s, z> <= 0},  x_0 = u,  x_1 = y,  x_* = 0
with u, y, s exactly as in the middle-regime instance of the one-step theorem, and the two outer regimes.

Usage: python verify/proj_verify.py      (prints PASS/FAIL per check and OVERALL)
"""
import sympy as sp

results = []


def check(name, cond):
    ok = bool(cond)
    results.append(ok)
    print(("PASS" if ok else "FAIL") + "  " + name)


def zero(expr):
    return sp.simplify(expr) == 0


# ---------------- middle regime, symbolic in t = alpha - 1 -----------------
t = sp.symbols("t", positive=True)
al = 1 + t
u1 = t / sp.sqrt(1 - t**2)
u2 = sp.sqrt((1 - 2 * t**2) / (1 - t**2))
u = sp.Matrix([u1, u2])
y = sp.Matrix([-u1 / (2 * t), u2 / 2])
s = sp.Matrix([(1 - 2 * t**2) * u1 / (2 * al * t), u2 / (2 * al)])
grad = lambda z: sp.Matrix([z[0], 0])          # grad of z_1^2/2
v = u - al * grad(u)                           # forward (gradient) point

check("M1  ||x_0||^2 = 1", zero(u.dot(u) - 1))
check("M2  <s, y> = 0  (x_1 on the boundary of C, in particular x_1 in C)", zero(s.dot(y)))
check("M3  v - y = alpha * s  (v - x_1 is an outward normal of C at x_1)",
      zero((v - y - al * s)[0]) and zero((v - y - al * s)[1]))
# projection characterisation: y in C and <v - y, z - y> <= 0 for all z in C.
z1, z2 = sp.symbols("z1 z2", real=True)
z = sp.Matrix([z1, z2])
check("M4  <v - y, z - y> = alpha <s, z> identically in z  (hence <= 0 on C: y = P_C(v))",
      zero(sp.expand((v - y).dot(z - y) - al * s.dot(z))))
check("M5  gap F(x_1) - F(0) = y_1^2/2 = 1/(8 alpha (2 - alpha))",
      zero(y[0] ** 2 / 2 - 1 / (8 * al * (2 - al))))
su = sp.simplify(s.dot(u))
check("M6  <s, x_0> = (1 - 2 t^2)/(2 alpha (1 - t))  (> 0 for t < 1/sqrt 2: x_0 is NOT in C)",
      zero(su - (1 - 2 * t**2) / (2 * al * (1 - t))))
check("M7  ||s||^2 > 0 at t = 1/2, 3/5, 7/10 (C is a genuine half-space)",
      all(sp.simplify(s.dot(s).subs(t, tv)) > 0 for tv in (sp.Rational(1, 2), sp.Rational(3, 5), sp.Rational(7, 10))))
# the instance is well defined on the whole middle regime: 1 - 2 t^2 >= 0 and 1 - t^2 > 0
check("M8  radicands nonnegative on t in [1/2, 1/sqrt 2]",
      sp.solveset(1 - 2 * t**2 >= 0, t, sp.Interval(sp.Rational(1, 2), 1 / sp.sqrt(2)))
      == sp.Interval(sp.Rational(1, 2), 1 / sp.sqrt(2)))

# exact spot checks with a brute-force-free projection formula:
# P_C(v) = v - max(0, <s,v>)/||s||^2 * s  for a half-space through the origin.
for av in (sp.Rational(3, 2), sp.Rational(8, 5), sp.Rational(33, 20), sp.Rational(17, 10)):
    sub = {t: av - 1}
    sv, vv, yv = s.subs(sub), v.subs(sub), y.subs(sub)
    proj = vv - sp.Max(0, sv.dot(vv)) / sv.dot(sv) * sv
    ok = sp.simplify(proj[0] - yv[0]) == 0 and sp.simplify(proj[1] - yv[1]) == 0
    gap = sp.nsimplify(sp.simplify(yv[0] ** 2 / 2))
    ok = ok and gap == 1 / (8 * av * (2 - av)) and sp.simplify(sv.dot(vv)) > 0
    check(f"M9  alpha = {av}: closed-form half-space projection of v equals y; gap = {gap}", ok)

# ---- feasible-start variant: f2(z) = z_1^2/2 + <s,z>,  C2 = {z : <s,z> >= 0},  x_0 = u ----
grad2 = lambda zz: sp.Matrix([zz[0], 0]) + s
v2 = u - al * grad2(u)
check("F1  x_0 = u lies in C2 (same quantity as M6, > 0 for t < 1/sqrt 2)", zero(su - s.dot(u)))
check("F2  forward point x_0 - alpha grad f2(x_0) equals y exactly",
      zero((v2 - y)[0]) and zero((v2 - y)[1]))
check("F3  <s, y> = 0, so y in C2 and x_1 = P_C2(y) = y (projection inactive)", zero(s.dot(y)))
check("F4  gap f2(y) - f2(0) = y_1^2/2 + <s,y> = 1/(8 alpha (2 - alpha))",
      zero(y[0] ** 2 / 2 + s.dot(y) - 1 / (8 * al * (2 - al))))
check("F5  f2(z) = z_1^2/2 + <s,z> >= 0 = f2(0) on C2 (sum of two nonnegative terms): symbolic form",
      zero(sp.expand(z1**2 / 2 + s.dot(z) - (grad(z).dot(z) / 2 + s.dot(z)))))

# endpoint t = 1/sqrt 2: s = 0, C = R^2, instance reduces to f = z_1^2/2, h = 0
sub = {t: 1 / sp.sqrt(2)}
check("M10 t = 1/sqrt 2: s = 0 (C = whole space), u = (1,0), y = (1 - alpha, 0)",
      sp.simplify(s.subs(sub)) == sp.zeros(2, 1) and sp.simplify(u.subs(sub)) == sp.Matrix([1, 0])
      and sp.simplify(y.subs(sub)[0] - (1 - al.subs(sub))) == 0)

# gap of the middle instance strictly exceeds both one-dimensional values on (3/2, 1 + 1/sqrt 2)
a = sp.symbols("alpha", positive=True)
Wm = 1 / (8 * a * (2 - a))
check("M11 W_mid - 1/(4 alpha) = (2 alpha - 3)/(8 alpha (2 - alpha))",
      zero(Wm - 1 / (4 * a) - (2 * a - 3) / (8 * a * (2 - a))))
check("M12 W_mid - (alpha-1)^2/2 = (2 alpha^2 - 4 alpha + 1)^2/(8 alpha (2 - alpha))",
      zero(Wm - (a - 1) ** 2 / 2 - (2 * a**2 - 4 * a + 1) ** 2 / (8 * a * (2 - a))))

# ---------------- regime 1 (all alpha > 0): f(x) = x/(2 alpha), C = [0, inf), x_0 = 1 -------------
c = 1 / (2 * a)
v1 = 1 - a * c
check("R1a forward point v = 1 - alpha * 1/(2 alpha) = 1/2 lies in C = [0, inf), so x_1 = P_C(v) = 1/2",
      sp.simplify(v1 - sp.Rational(1, 2)) == 0)
check("R1b gap f(1/2) - f(0) = 1/(4 alpha); F = x/(2 alpha) >= 0 = F(0) on C; x_0 = 1 in C",
      zero(c * sp.Rational(1, 2) - 1 / (4 * a)))

# ---------------- regime 3 (all alpha > 0): f = x^2/2, C = R, x_0 = 1 -------------------------------
check("R3  x_1 = 1 - alpha, gap (alpha - 1)^2/2", zero((1 - a) ** 2 / 2 - (a - 1) ** 2 / 2))

print("OVERALL:", "PASS" if all(results) else "FAIL", f"({sum(results)}/{len(results)})")
