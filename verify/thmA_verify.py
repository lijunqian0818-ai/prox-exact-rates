"""Symbolic verification of the one-step theorem (exact one-step worst case of proximal gradient).

Run from the repository root:   python verify/thmA_verify.py
Prints PASS/FAIL for every check.  The certificate data file thmA_certificate.json is
re-derived from the formulas in this script and compared with the stored file (check
"stored certificate file"); it is (re)written only with the option --export or if absent.

Upper bound.  For each regime we verify, with alpha symbolic and the Gram
entries symbolic (see thmA_common.py), the polynomial identity

  W(alpha)*||d||^2 - (F_1 - F_*)
      = sum_ij lam_ij * f_slack(i,j) + sum_ij mu_ij * h_slack(i,j) + sum_k c_k * ||v_k||^2

and that all lam_ij, mu_ij, c_k are >= 0 on the regime.

Lower bound.  For each regime we verify an explicit instance symbolically.
"""
import json
import os
import sys

import sympy as sp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from thmA_common import a, d, g0, g1, gs, s1, f_slack, h_slack, f1, h1, fs, hs  # noqa: E402

H = sp.Rational(1, 2)
SQ = 1 + 1 / sp.sqrt(2)
K = 2 * a ** 2 - 4 * a + 1            # = 2(alpha-1)^2 - 1
MU = (2 * a - 3) / (2 * (2 - a))      # middle-regime parameter

CERTS = {
    "regime1": {
        "interval": sp.Interval(0, sp.Rational(3, 2), left_open=True),
        "interval_str": "0 < alpha <= 3/2",
        "W": 1 / (4 * a),
        "lam": {("0", "1"): H, ("*", "1"): H, ("*", "0"): H},
        "mu": {("*", "1"): sp.Integer(1)},
        "sos": [
            (a, s1 - d / (2 * a) + (g0 + g1) / 2),
            (H, gs - (g0 + g1) / 2),
            ((3 - 2 * a) / 8, g0 - g1),
        ],
    },
    "regime2": {
        "interval": sp.Interval(sp.Rational(3, 2), SQ),
        "interval_str": "3/2 <= alpha <= 1 + 1/sqrt(2)",
        "W": 1 / (8 * a * (2 - a)),
        "lam": {("0", "1"): H, ("*", "1"): H, ("0", "*"): MU / 2, ("*", "0"): H + MU / 2},
        "mu": {("1", "*"): MU, ("*", "1"): 1 + MU},
        "sos": [
            (a / (2 * (2 - a)), s1 - d / (2 * a) + g0 / 2 + (2 - a) * g1 + (a - sp.Rational(3, 2)) * gs),
            (sp.Rational(1, 8), g0 + 2 * (a - 1) * g1 - (2 * a - 1) * gs),
        ],
    },
    "regime3": {
        "interval": sp.Interval(SQ, 2, right_open=True),
        "interval_str": "1 + 1/sqrt(2) <= alpha < 2",
        "W": (a - 1) ** 2 / 2,
        "lam": {("0", "1"): H, ("*", "1"): H, ("0", "*"): a * (2 * a - 3) / 2,
                ("*", "0"): H + a * (2 * a - 3) / 2},
        "mu": {("1", "*"): a - 1, ("*", "1"): a},
        "sos": [
            (a ** 2, s1 - d / (2 * a) + g0 / 2 + g1 / (2 * a) + (a - 1) / (2 * a) * gs),
            (sp.Rational(1, 4), g1 + (a - 1) * g0 - a * gs),
            (K / 4, d - g0 + gs),
        ],
    },
}

ok_all = True


def report(name, ok, extra=""):
    global ok_all
    ok_all = ok_all and bool(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"   {extra}" if extra else ""))


def nonneg_on(expr, interval):
    """True iff expr >= 0 on the whole interval (decided exactly by sympy)."""
    bad = sp.solveset(expr < 0, a, domain=interval)
    return bad == sp.S.EmptySet


def check_upper():
    for name, c in CERTS.items():
        rhs = sum(v * f_slack(i, j) for (i, j), v in c["lam"].items())
        rhs += sum(v * h_slack(i, j) for (i, j), v in c["mu"].items())
        rhs += sum(co * vec ** 2 for co, vec in c["sos"])
        lhs = c["W"] * d ** 2 - (f1 + h1 - fs - hs)
        diff = sp.simplify(sp.expand(lhs - rhs))
        report(f"{name}: certificate identity holds identically ({c['interval_str']})", diff == 0,
               f"residual = {diff}")
        for (i, j), v in c["lam"].items():
            report(f"{name}: lam[{i},{j}] = {sp.factor(v)} >= 0", nonneg_on(v, c["interval"]))
        for (i, j), v in c["mu"].items():
            report(f"{name}: mu[{i},{j}] = {sp.factor(v)} >= 0", nonneg_on(v, c["interval"]))
        for k, (co, vec) in enumerate(c["sos"]):
            report(f"{name}: sos coeff c{k} = {sp.factor(co)} >= 0", nonneg_on(co, c["interval"]))


def check_endpoints():
    W1, W2, W3 = (CERTS[k]["W"] for k in ("regime1", "regime2", "regime3"))
    a1, a2 = sp.Rational(3, 2), SQ
    report("W continuous at alpha = 3/2 (value 1/6)",
           sp.simplify(W1.subs(a, a1) - W2.subs(a, a1)) == 0 and W1.subs(a, a1) == sp.Rational(1, 6))
    report("W continuous at alpha = 1+1/sqrt(2) (value 1/4)",
           sp.simplify(W2.subs(a, a2) - W3.subs(a, a2)) == 0
           and sp.simplify(W3.subs(a, a2) - sp.Rational(1, 4)) == 0)
    report("W is C^1 at alpha = 1+1/sqrt(2) (tangency)",
           sp.simplify(sp.diff(W2, a).subs(a, a2) - sp.diff(W3, a).subs(a, a2)) == 0)
    # ordering facts used in the paper's discussion of the middle regime
    report("1/(8a(2-a)) - (a-1)^2/2 = (2(a-1)^2-1)^2 / (8a(2-a))  (middle formula >= quadratic one)",
           sp.simplify(W2 - W3 - K ** 2 / (8 * a * (2 - a))) == 0)
    report("1/(8a(2-a)) - 1/(4a) = (2a-3)/(8a(2-a))",
           sp.simplify(W2 - W1 - (2 * a - 3) / (8 * a * (2 - a))) == 0)

    # multipliers of adjacent regimes agree at the breakpoints
    def same(c1, c2, pt):
        keys = set(c1) | set(c2)
        return all(sp.simplify(sp.sympify(c1.get(k, 0)).subs(a, pt) - sp.sympify(c2.get(k, 0)).subs(a, pt)) == 0
                   for k in keys)

    report("multipliers of regimes 1,2 coincide at alpha = 3/2",
           same(CERTS["regime1"]["lam"], CERTS["regime2"]["lam"], a1)
           and same(CERTS["regime1"]["mu"], CERTS["regime2"]["mu"], a1))
    report("multipliers of regimes 2,3 coincide at alpha = 1+1/sqrt(2)",
           same(CERTS["regime2"]["lam"], CERTS["regime3"]["lam"], a2)
           and same(CERTS["regime2"]["mu"], CERTS["regime3"]["mu"], a2))


def check_lower():
    # ---- regime 1: E = R, f = 0, h = c|x|, c = 1/(2 alpha), x0 = 1, x* = 0.
    c = 1 / (2 * a)
    x0 = sp.Integer(1)
    x1 = x0 - a * c                      # soft-thresholding: x0 > a*c = 1/2 > 0
    ok = (x1 == H)
    # prox optimality: (x0 - x1)/a - grad f(x0) = c, and c is the derivative of h at x1 > 0
    ok = ok and sp.simplify((x0 - x1) / a - c) == 0
    gap = c * abs(x1) - 0
    report("lower bound regime 1: f=0, h=|x|/(2a): x1 = 1/2, gap = 1/(4a)",
           ok and sp.simplify(gap - 1 / (4 * a)) == 0)

    # ---- regime 3: E = R, f = x^2/2, h = 0, x0 = 1, x* = 0.
    x1 = x0 - a * x0
    report("lower bound regime 3: f=x^2/2, h=0: gap = (a-1)^2/2",
           sp.simplify(x1 ** 2 / 2 - (a - 1) ** 2 / 2) == 0)

    # ---- regime 2: E = R^2, f(z) = z_1^2/2, h(z) = max(0, <s, z>), x* = 0.
    # t = alpha - 1 in (0, 1/sqrt2].  Radicals are avoided by treating u1, u2 > 0 as symbols
    # subject to u1^2 = t^2/(1-t^2), u2^2 = (1-2t^2)/(1-t^2)  (both >= 0 iff 0 < t <= 1/sqrt2).
    t = sp.Symbol("t", positive=True)
    al = 1 + t
    u1, u2 = sp.symbols("u1 u2", nonnegative=True)
    rel = {u1 ** 2: t ** 2 / (1 - t ** 2), u2 ** 2: (1 - 2 * t ** 2) / (1 - t ** 2)}
    u = sp.Matrix([u1, u2])
    y = sp.Matrix([-u1 / (2 * t), u2 / 2])
    s = sp.Matrix([(1 - 2 * t ** 2) / (2 * al * t) * u1, u2 / (2 * al)])
    gradf_u = sp.Matrix([u1, 0])

    def red(e):
        return sp.simplify(sp.expand(e).subs(rel))

    report("lower bound regime 2: ||x0||^2 = 1", red(u.dot(u) - 1) == 0)
    report("lower bound regime 2: <s, x1> = 0 (x1 on the kink, so s in subdiff h(x1))", red(s.dot(y)) == 0)
    step = u - y - al * (gradf_u + s)
    report("lower bound regime 2: x0 - x1 = alpha*(grad f(x0) + s)  (prox optimality)",
           all(sp.simplify(e) == 0 for e in step))
    gap = red(y[0] ** 2 / 2 + 0)
    report("lower bound regime 2: gap = 1/(8 alpha (2-alpha))",
           sp.simplify(gap - 1 / (8 * al * (2 - al))) == 0, f"gap = {sp.factor(gap)} with t = alpha-1")
    tt = sp.Symbol("tt", real=True)
    report("lower bound regime 2: u_2^2 = (1-2t^2)/(1-t^2) >= 0 for 0 < t <= 1/sqrt(2)",
           sp.solveset((1 - 2 * tt ** 2) / (1 - tt ** 2) < 0, tt,
                       sp.Interval(0, 1 / sp.sqrt(2), left_open=True)) == sp.S.EmptySet)


def export_json(path):
    names = {"d": "x0 - xstar", "g0": "grad f(x0)", "g1": "grad f(x1)", "gs": "grad f(xstar)",
             "s1": "(x0 - x1)/alpha - grad f(x0)  (in subdiff h(x1))"}
    out = {
        "theorem": "A",
        "normalisation": "L = 1; x1 - xstar = d - alpha*(g0 + s1); sstar = -gs in subdiff h(xstar)",
        "vectors": names,
        "f_slack(i,j)": "f_i - f_j - <g_j, x_i - x_j> - (1/2)*||g_i - g_j||^2 >= 0",
        "h_slack(i,j)": "h_i - h_j - <s_j, x_i - x_j> >= 0",
        "identity": "W*||d||^2 - (f1 + h1 - fs - hs) = sum lam[i,j]*f_slack(i,j)"
                    " + sum mu[i,j]*h_slack(i,j) + sum c_k*||v_k||^2",
        "regimes": {},
    }
    for name, c in CERTS.items():
        out["regimes"][name] = {
            "interval": c["interval_str"],
            "W": str(sp.factor(c["W"])),
            "lam": {f"{i},{j}": str(sp.factor(v)) for (i, j), v in c["lam"].items()},
            "mu": {f"{i},{j}": str(sp.factor(v)) for (i, j), v in c["mu"].items()},
            "sos": [{"coeff": str(sp.factor(co)), "vector": str(sp.expand(vec))} for co, vec in c["sos"]],
        }
    global ok_all
    if "--export" in sys.argv or not os.path.exists(path):
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=2)
        print("wrote", path)
    with open(path, encoding="utf-8") as fh:
        stored = json.load(fh)
    same = stored == out
    ok_all = ok_all and same
    print(("PASS" if same else "FAIL") + "  stored certificate file " + os.path.basename(path)
          + " equals the certificate re-derived by this script")


if __name__ == "__main__":
    check_upper()
    check_endpoints()
    check_lower()
    import cert_paths
    export_json(cert_paths.cert("thmA_certificate.json"))
    print("\nOVERALL:", "PASS" if ok_all else "FAIL")
    sys.exit(0 if ok_all else 1)
