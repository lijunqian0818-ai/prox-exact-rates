"""Checks for the dimension-one proposition (one proximal gradient step on the real line).

Run from the repository root:   python verify/thmA_dim1.py

Claim (the proposition on dimension one).  If dim E = 1, L = 1, alpha in (0,2), then

    F(x_1) - F(x_*)  <=  W1(alpha) * |x_0 - x_*|^2,
    W1(alpha) = max{ 1/(4 alpha), (alpha-1)^2/2 },

and this is attained (the short- and long-stepsize instances of the one-step theorem are
one-dimensional).
W1 < W on the open interval (3/2, 1 + 1/sqrt 2).

Part 1 (symbolic, exact): every algebraic identity used in the hand proof.
Part 2 (numeric, supporting evidence only): the worst case over all scalar data
        (g0, g1, gs, s1, f0, f1) satisfying the 6 smooth-convex interpolation
        inequalities and the 2 subgradient inequalities, with d = 1.  This is a
        NONCONVEX problem (the Gram matrix is forced to have rank one); it is
        attacked by multi-start SLSQP.  A local solver can only under-estimate a
        maximum, so agreement with W1 is evidence, not proof.
Part 3 (numeric, supporting evidence only): explicit one-dimensional instances
        (a) f = kappa (x-m)^2/2, h = c|x|, closed-form prox and minimiser;
        (b) random piecewise-quadratic f and piecewise-linear h on a grid.
"""
import sys

import numpy as np
import sympy as sp
from scipy.optimize import brentq, minimize

ok_all = True


def report(name, ok, extra=""):
    global ok_all
    ok_all = ok_all and bool(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"   {extra}" if extra else ""))


def W(al):
    if al <= 1.5:
        return 1 / (4 * al)
    if al <= 1 + 1 / np.sqrt(2):
        return 1 / (8 * al * (2 - al))
    return (al - 1) ** 2 / 2


def W1(al):
    return max(1 / (4 * al), (al - 1) ** 2 / 2)


# ----------------------------------------------------------------------------- Part 1
def part1():
    a, d, p, y, eps, rho = sp.symbols("alpha d p y epsilon rho", real=True)
    m = (a - 1) * d
    phi = (a - 1) / a * d * y - (2 - a) / (2 * a) * y ** 2

    # Case x_1 > 0:  p (d - alpha p) = d^2/(4 alpha) - alpha (p - d/(2 alpha))^2
    report("case x1>0: p(d - a p) = d^2/(4a) - a (p - d/(2a))^2",
           sp.simplify(p * (d - a * p) - (d ** 2 / (4 * a) - a * (p - d / (2 * a)) ** 2)) == 0)

    # Case x_1 < 0 (y = -x_1 > 0, eps = g0 - gs, rho = gs - g1, s1 = (d+y)/a - g0):
    #   -(g1 + s1) = eps + rho - (d+y)/a
    g0, gs = sp.symbols("g0 gs", real=True)
    g1 = gs - rho
    s1 = (d + y) / a - g0
    report("case x1<0: -(g1+s1) = eps + rho - (d+y)/a",
           sp.simplify((-(g1 + s1)).subs(g0, gs + eps) - (eps + rho - (d + y) / a)) == 0)
    report("case x1<0: s1 + gs = (d+y)/a - eps",
           sp.simplify((s1 + gs).subs(g0, gs + eps) - ((d + y) / a - eps)) == 0)
    bound = y * (eps + rho - (d + y) / a) - rho ** 2 / 2
    report("case x1<0: y(eps+rho-(d+y)/a) - rho^2/2 = phi(y) - y(d-eps) - (y-rho)^2/2",
           sp.simplify(bound - (phi - y * (d - eps) - (y - rho) ** 2 / 2)) == 0)
    report("case x1<0: m^2/2 - phi(y) = (m-y)(a m - (2-a) y)/(2a),  m=(a-1)d",
           sp.simplify(m ** 2 / 2 - phi - (m - y) * (a * m - (2 - a) * y) / (2 * a)) == 0)
    report("case x1<0: a m - (2-a) y = 2(a-1) m + (2-a)(m-y)",
           sp.simplify(a * m - (2 - a) * y - (2 * (a - 1) * m + (2 - a) * (m - y))) == 0)

    # comparison with W on the middle interval
    W2 = 1 / (8 * a * (2 - a))
    K = 2 * a ** 2 - 4 * a + 1
    report("W2 - 1/(4a) = (2a-3)/(8a(2-a))   (> 0 for 3/2 < a < 2)",
           sp.simplify(W2 - 1 / (4 * a) - (2 * a - 3) / (8 * a * (2 - a))) == 0)
    report("W2 - (a-1)^2/2 = K^2/(8a(2-a))   (> 0 unless K = 0, i.e. a = 1 + 1/sqrt 2)",
           sp.simplify(W2 - (a - 1) ** 2 / 2 - K ** 2 / (8 * a * (2 - a))) == 0)

    # crossover alpha_1: unique root of 2 a (a-1)^2 = 1 in (1,2)
    q = 2 * a * (a - 1) ** 2 - 1
    roots = [r for r in sp.Poly(q, a).nroots(n=30) if abs(sp.im(r)) < 1e-20]
    report("2a(a-1)^2 = 1 has exactly one real root", len(roots) == 1, f"alpha_1 = {sp.re(roots[0]):.12f}")
    a1 = sp.re(roots[0])
    report("alpha_1 in (3/2, 1+1/sqrt 2)", sp.Rational(3, 2) < a1 < 1 + 1 / sp.sqrt(2))
    report("derivative of 2a(a-1)^2 is 2(a-1)(3a-1) > 0 on (1,2)  (monotone => unique root there)",
           sp.simplify(sp.diff(q, a) - 2 * (a - 1) * (3 * a - 1)) == 0)
    report("W1(alpha_1) = 1/(4 alpha_1) < 1/6", 1 / (4 * a1) < sp.Rational(1, 6),
           f"W1(alpha_1) = {1 / (4 * a1):.12f}")
    return float(a1)


# ----------------------------------------------------------------------------- Part 2
def cons(v, al):
    g0, g1, gs, s1, f0, f1 = v
    x = {"0": 1.0, "1": 1.0 - al * (g0 + s1), "*": 0.0}
    g = {"0": g0, "1": g1, "*": gs}
    f = {"0": f0, "1": f1, "*": 0.0}
    out = [f[i] - f[j] - g[j] * (x[i] - x[j]) - 0.5 * (g[i] - g[j]) ** 2
           for i in "01*" for j in "01*" if i != j]
    # h_1 - h_* must lie in [ -gs*x1, s1*x1 ]; the objective takes the upper end.
    out.append((s1 + gs) * x["1"])
    return np.array(out)


def neg_gap(v, al):
    g0, g1, gs, s1, f0, f1 = v
    return -(f1 + s1 * (1.0 - al * (g0 + s1)))


def scalar_worst_case(al, n_starts, rng):
    best = -np.inf
    for _ in range(n_starts):
        v0 = rng.normal(size=6) * rng.choice([0.3, 1.0, 3.0])
        r = minimize(neg_gap, v0, args=(al,), method="SLSQP",
                     constraints=[{"type": "ineq", "fun": cons, "args": (al,)}],
                     options={"maxiter": 500, "ftol": 1e-14})
        if r.success and cons(r.x, al).min() > -1e-8:
            best = max(best, -r.fun)
    return best


def part2(a1):
    rng = np.random.default_rng(20261128)
    grid = [0.5, 1.0, 1.3, 1.5, 1.52, 1.55, a1, 1.58, 1.6, 1.65, 1.7, 1 + 1 / np.sqrt(2), 1.75, 1.9, 1.98]
    worst_rel = 0.0
    print("   alpha      scalar-search   W1(alpha)      W(alpha)")
    for al in grid:
        val = scalar_worst_case(al, 300, rng)
        rel = abs(val - W1(al)) / W1(al)
        worst_rel = max(worst_rel, rel)
        print(f"   {al:.6f}   {val:.9f}     {W1(al):.9f}    {W(al):.9f}")
    report("rank-one (scalar) worst case found by multi-start SLSQP equals W1 on the grid",
           worst_rel < 1e-6, f"max relative difference {worst_rel:.2e}")


# ----------------------------------------------------------------------------- Part 3
def soft(v, t):
    return np.sign(v) * np.maximum(np.abs(v) - t, 0.0)


def part3(a1):
    rng = np.random.default_rng(7)
    alphas = [1.2, 1.5, 1.52, a1, 1.6, 1.65, 1.7, 1.9]
    # (a) closed form: f = kappa (x-m)^2/2, h = c|x|
    n = 400000
    worst = 0.0
    for al in alphas:
        kappa = rng.uniform(1e-3, 1.0, n)
        kappa[: n // 10] = 1.0
        m = rng.normal(size=n) * rng.choice([0.0, 0.3, 1.0, 3.0], n)
        c = np.abs(rng.normal(size=n)) * rng.choice([0.0, 0.1, 0.3, 1.0], n)
        x0 = rng.normal(size=n) * 2
        xs = soft(m, c / kappa)
        F = lambda x: kappa * (x - m) ** 2 / 2 + c * np.abs(x)  # noqa: E731
        x1 = soft(x0 - al * kappa * (x0 - m), al * c)
        dd = (x0 - xs) ** 2
        keep = dd > 1e-6
        ratio = ((F(x1) - F(xs))[keep] / (W1(al) * dd[keep])).max()
        worst = max(worst, ratio)
    report("explicit family f=kappa(x-m)^2/2, h=c|x|: gap <= W1 d^2", worst <= 1 + 1e-9,
           f"max gap/(W1 d^2) = {worst:.9f} over {n * len(alphas)} instances")

    # (b) grid family: f' piecewise linear with slopes in [0,1]; h = max of affine functions
    xg = np.linspace(-8, 8, 160001)
    dx = xg[1] - xg[0]
    worst = 0.0
    count = 0
    for al in alphas:
        for _ in range(150):
            nb = rng.integers(1, 6)
            br = np.sort(rng.uniform(-3, 3, nb))
            sl = rng.choice([0.0, 1.0, rng.uniform()], nb + 1)
            slope = sl[np.searchsorted(br, xg)]
            fp = np.cumsum(slope) * dx
            fp += rng.normal() * 0.5 - fp[len(xg) // 2]
            f = np.cumsum(fp) * dx
            na = rng.integers(1, 5)
            A = rng.normal(size=na) * rng.choice([0.2, 1.0])
            B = rng.normal(size=na)
            h = (A[:, None] * xg[None, :] + B[:, None]).max(axis=0)
            if rng.uniform() < 0.3:
                h = np.maximum(h, 0.0)
            Fg = f + h
            istar = Fg.argmin()
            if not 2000 < istar < len(xg) - 2000:
                continue
            i0 = int(np.clip(istar + rng.integers(-30000, 30000), 20000, len(xg) - 20000))
            dd = (xg[i0] - xg[istar]) ** 2
            if dd < 0.04:
                continue
            v = xg[i0] - al * fp[i0]
            i1 = (h + (xg - v) ** 2 / (2 * al)).argmin()
            if not 10 < i1 < len(xg) - 10:
                continue
            worst = max(worst, (Fg[i1] - Fg[istar]) / (W1(al) * dd))
            count += 1
    report("random piecewise instances on a grid: gap <= W1 d^2 (2% discretisation tolerance)",
           worst <= 1.02, f"max gap/(W1 d^2) = {worst:.5f} over {count} instances")


if __name__ == "__main__":
    print("Part 1: symbolic identities of the hand proof")
    a1 = part1()
    print("\nPart 2: nonconvex scalar (rank-one Gram) worst case, multi-start SLSQP  [evidence only]")
    part2(a1)
    print("\nPart 3: explicit one-dimensional instances  [evidence only]")
    part3(a1)
    print("\nOVERALL:", "PASS" if ok_all else "FAIL")
    sys.exit(0 if ok_all else 1)
