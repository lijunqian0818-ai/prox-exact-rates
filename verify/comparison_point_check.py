"""Which certificates use the optimality of the comparison point?  (exact / symbolic)

Conventions (L = 1):  Q^f_{ij} = f_i - f_j - <g_j, x_i - x_j> - (1/2)||g_i - g_j||^2  holds for ANY
two points (smooth interpolation; it never encodes optimality).  Q^h_{ij} = h_i - h_j - <s_j, x_i - x_j>
needs a subgradient s_j of h at the SECOND index.  At the iterates the prox step provides one.  At
the comparison point x_* the only subgradient available is s_* = -g_*, and that is exactly the
optimality condition of x_*.  Hence a certificate uses optimality iff its support contains an
inequality Q^h_{i,*}.  If it contains none, the same identity holds verbatim with x_* replaced by
an arbitrary point u of dom h and g_* := grad f(u).

To make "does not use s_* = -g_*" a checked statement rather than a reading of the support, every
identity below is re-expanded with s_* replaced by an INDEPENDENT symbol `su`.

Part A  one step, Regime 1 (alpha <= 3/2): identity unchanged with s_* free  -> any comparison point.
Part B  one step, Regimes 2 and 3: with s_* free the identity fails, and the defect is exactly
        mu_{1*} <s_* + g_*, x_1 - x_*>;  mu_{1*} > 0 for alpha > 3/2.
Part C  the CONCLUSION (not only the certificate) fails for an arbitrary comparison point when
        alpha > 3/2: f = x^2/2, h = 0, x_0 = 1, u = (alpha-1)^2 gives ratio (alpha-1)^2/(2 alpha (2-alpha)) > W(alpha).
Part D  what can be proved WITHOUT optimality (no Q^h_{1*}): a certificate for
        F(x_1) - F(u) <= c(alpha)||x_0 - u||^2,  c = (alpha-1)^2/(2 alpha (2-alpha)),  3/2 <= alpha < 2,
        for every u in dom h.  With Part C: the exact arbitrary-comparison-point constant is
        max{1/(4 alpha), (alpha-1)^2/(2 alpha (2-alpha))} on (0, 2).
Part E  two-step certificate for (6/5, 9/5): support contains no Q^h_{i,*}; identity unchanged
        with s_* free (8-dimensional basis)  ->  F(x_2) - F(u) <= ||x_0 - u||^2/12 for every u in dom h.

Usage:  python comparison_point_check.py
"""
import json
import os
import sys

import sympy as sp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cert_paths  # noqa: E402
import thmA_common as tc  # noqa: E402
from thmA_common import a, d, g0, g1, gs, s1, f1, h1, fs, hs  # noqa: E402

results = []


def check(name, cond):
    ok = bool(cond)
    results.append(ok)
    print(("PASS" if ok else "FAIL") + "  " + name)
    return ok


H = sp.Rational(1, 2)
MU = (2 * a - 3) / (2 * (2 - a))
K = 2 * a ** 2 - 4 * a + 1
su = sp.Symbol("su", real=True)                     # an independent "subgradient at the comparison point"
SH_FREE = {"1": s1, "*": su}


def h_slack_free(i, j):
    return tc.Hv[i] - tc.Hv[j] - SH_FREE[j] * (tc.X[i] - tc.X[j])


CERTS = {       # copied from thmA_verify.py (verified there with s_* = -g_*)
    "regime1": dict(W=1 / (4 * a),
                    lam={("0", "1"): H, ("*", "1"): H, ("*", "0"): H},
                    mu={("*", "1"): sp.Integer(1)},
                    sos=[(a, s1 - d / (2 * a) + (g0 + g1) / 2), (H, gs - (g0 + g1) / 2), ((3 - 2 * a) / 8, g0 - g1)]),
    "regime2": dict(W=1 / (8 * a * (2 - a)),
                    lam={("0", "1"): H, ("*", "1"): H, ("0", "*"): MU / 2, ("*", "0"): H + MU / 2},
                    mu={("1", "*"): MU, ("*", "1"): 1 + MU},
                    sos=[(a / (2 * (2 - a)), s1 - d / (2 * a) + g0 / 2 + (2 - a) * g1 + (a - sp.Rational(3, 2)) * gs),
                         (sp.Rational(1, 8), g0 + 2 * (a - 1) * g1 - (2 * a - 1) * gs)]),
    "regime3": dict(W=(a - 1) ** 2 / 2,
                    lam={("0", "1"): H, ("*", "1"): H, ("0", "*"): a * (2 * a - 3) / 2, ("*", "0"): H + a * (2 * a - 3) / 2},
                    mu={("1", "*"): a - 1, ("*", "1"): a},
                    sos=[(a ** 2, s1 - d / (2 * a) + g0 / 2 + g1 / (2 * a) + (a - 1) / (2 * a) * gs),
                         (sp.Rational(1, 4), g1 + (a - 1) * g0 - a * gs), (K / 4, d - g0 + gs)]),
}


def defect(c, hsl):
    """lhs - rhs of the certificate identity, with the h-slacks built by `hsl`."""
    rhs = sum(v * tc.f_slack(i, j) for (i, j), v in c["lam"].items())
    rhs += sum(v * hsl(i, j) for (i, j), v in c["mu"].items())
    rhs += sum(co * vec ** 2 for co, vec in c["sos"])
    return sp.simplify(sp.expand(c["W"] * d ** 2 - (f1 + h1 - fs - hs) - rhs))


print("Part A/B: one-step certificates with s_* replaced by an independent symbol")
for name, c in CERTS.items():
    check(f"{name}: identity holds with s_* = -g_* (as in thmA_verify.py)", defect(c, tc.h_slack) == 0)
c = CERTS["regime1"]
check("A1  regime1: support has no Q^h_{i,*}", all(j != "*" for (_, j) in c["mu"]))
check("A2  regime1: identity holds identically with s_* free  => valid for ANY comparison point u in dom h",
      defect(c, h_slack_free) == 0)
for name in ("regime2", "regime3"):
    c = CERTS[name]
    m = c["mu"][("1", "*")]
    dfc = defect(c, h_slack_free)
    check(f"B   {name}: support contains Q^h_{{1*}} (multiplier {sp.factor(m)}); with s_* free the defect is "
          "mu_{1*} <s_* + g_*, x_1 - x_*> != 0",
          sp.simplify(dfc - m * (su + gs) * tc.X["1"]) == 0 and dfc != 0)
check("B3  mu_{1*} > 0 for alpha > 3/2: regime2 (2a-3)/(2(2-a)) on (3/2,2); regime3 a-1",
      sp.solveset(MU <= 0, a, sp.Interval.open(sp.Rational(3, 2), 2)) == sp.S.EmptySet)
check("B4  Q^f_{0*} has multiplier > 0 in regimes 2, 3 for alpha > 3/2 but is a smooth inequality: its slack does "
      "not contain s_* (so it holds for any comparison point)",
      not tc.f_slack("0", "*").has(su) and sp.expand(tc.f_slack("0", "*") - (tc.Fv["0"] - fs - gs * d - H * (g0 - gs) ** 2)) == 0)

print("Part C: the bound W(alpha) itself is false for an arbitrary comparison point when alpha > 3/2")
u_ = (a - 1) ** 2                                   # f = x^2/2, h = 0, x_0 = 1, x_1 = 1 - alpha, u = (alpha-1)^2
ratio = sp.simplify(((1 - a) ** 2 / 2 - u_ ** 2 / 2) / (1 - u_) ** 2)
CANY = (a - 1) ** 2 / (2 * a * (2 - a))
check("C1  [f(x_1) - f(u)] / |x_0 - u|^2 = (alpha-1)^2 / (2 alpha (2 - alpha))   (0 < alpha < 2, alpha != 1)",
      sp.simplify(ratio - CANY) == 0)
check("C2  c_any - 1/(8a(2-a)) = (2a-3)(2a-1)/(8a(2-a))  (> 0 for 3/2 < a < 2)",
      sp.simplify(CANY - 1 / (8 * a * (2 - a)) - (2 * a - 3) * (2 * a - 1) / (8 * a * (2 - a))) == 0)
check("C3  c_any - (a-1)^2/2 = (a-1)^4/(2a(2-a))  (> 0 for 0 < a < 2, a != 1)",
      sp.simplify(CANY - (a - 1) ** 2 / 2 - (a - 1) ** 4 / (2 * a * (2 - a))) == 0)
check("C4  ratios: c_any / W = 4(a-1)^2 on the middle piece, 1/(a(2-a)) on the third piece",
      sp.simplify(CANY / (1 / (8 * a * (2 - a))) - 4 * (a - 1) ** 2) == 0
      and sp.simplify(CANY / ((a - 1) ** 2 / 2) - 1 / (a * (2 - a))) == 0)
check("C5  c_any = 1/(4a) at a = 3/2 (value 1/6);  c_any - 1/(4a) = (2a-3)/(4(2-a))",
      CANY.subs(a, sp.Rational(3, 2)) == sp.Rational(1, 6)
      and sp.simplify(CANY - 1 / (4 * a) - (2 * a - 3) / (4 * (2 - a))) == 0)

print("Part D: certificate WITHOUT optimality for c_any, 3/2 <= alpha < 2")
M_ = (2 * a - 3) / (4 * (2 - a))
certD = dict(W=CANY,
             lam={("0", "1"): H, ("*", "1"): H, ("0", "*"): 2 * M_, ("*", "0"): H + 2 * M_},
             mu={("*", "1"): sp.Integer(1)},
             sos=[(a, s1 - d / (2 * a) + (g0 + g1) / 2),
                  ((2 - a) / 4, (g1 - gs) + (a - 1) / (2 - a) * (g0 - gs)),
                  (M_, d - g0 + gs)])
check("D1  support: Q^f_{01}, Q^f_{*1}, Q^f_{0*}, Q^f_{*0}, Q^h_{*1} only (no Q^h_{1*})",
      all(j != "*" for (_, j) in certD["mu"]))
check("D2  identity  c_any ||d||^2 - (F_1 - F_u) = sum lam Q^f + Q^h_{u1} + sum of 3 squares, alpha symbolic, s_u free",
      defect(certD, h_slack_free) == 0)
I32 = sp.Interval.Ropen(sp.Rational(3, 2), 2)
check("D3  multipliers and square coefficients >= 0 on [3/2, 2)",
      all(sp.solveset(e < 0, a, I32) == sp.S.EmptySet
          for e in list(certD["lam"].values()) + [co for co, _ in certD["sos"]]))
check("D4  at alpha = 3/2 this certificate coincides with the Regime 1 certificate (M = 0, same squares)",
      M_.subs(a, sp.Rational(3, 2)) == 0
      and sp.simplify(sp.expand(sum(co * v ** 2 for co, v in certD["sos"]) - sum(co * v ** 2 for co, v in CERTS["regime1"]["sos"])).subs(a, sp.Rational(3, 2))) == 0)

print("Part E: two-step certificate (6/5, 9/5) with s_* replaced by an independent vector")
with open(cert_paths.cert("twostep_certificate.json"), encoding="utf-8") as fh:
    J = json.load(fh)
R = sp.Rational
idx = lambda t: "*" if t == "*" else int(t)
LAM_F = {tuple(idx(t) for t in k.split(",")): R(v) for k, v in J["lam_f"].items()}
LAM_H = {tuple(idx(t) for t in k.split(",")): R(v) for k, v in J["mu_h"].items()}
st = [R(v) for v in J["steps"]]
dim = 8                                             # basis: d, g_0, g_1, g_2, g_u, s_1, s_2, s_u  (s_u independent)
E = sp.eye(dim)
dv = E[:, 0]
g = {0: E[:, 1], 1: E[:, 2], 2: E[:, 3], "*": E[:, 4]}
s = {1: E[:, 5], 2: E[:, 6], "*": E[:, 7]}
x = {"*": sp.zeros(dim, 1), 0: dv}
for i in range(2):
    x[i + 1] = x[i] - st[i] * (g[i] + s[i + 1])
Gs = sp.Matrix(dim, dim, lambda i, j: sp.Symbol(f"G_{min(i, j)}_{max(i, j)}"))
ip = lambda p, q: (p.T * Gs * q)[0, 0]
fv = {0: sp.Symbol("F0"), 1: sp.Symbol("F1"), 2: sp.Symbol("F2"), "*": sp.Symbol("Fu")}
hv = {1: sp.Symbol("H1"), 2: sp.Symbol("H2"), "*": sp.Symbol("Hu")}
Qf = lambda i, j: fv[i] - fv[j] - ip(g[j], x[i] - x[j]) - R(1, 2) * ip(g[i] - g[j], g[i] - g[j])
Qh = lambda i, j: hv[i] - hv[j] - ip(s[j], x[i] - x[j])
check("E1  support of the h-multipliers is {(1,2), (2,1), (*,1), (*,2)}: no Q^h_{i,*}",
      set(LAM_H) == {(1, 2), (2, 1), ("*", 1), ("*", 2)})
check("E2  g_* enters only through smooth inequalities Q^f with index * (9 f-multipliers; h(x_0) unused)",
      len(LAM_F) == 9 and all(0 not in k for k in LAM_H))
resid = sp.expand(R(J["tau"]) * ip(dv, dv) - (fv[2] + hv[2] - fv["*"] - hv["*"])
                  - sum(cf * Qf(*k) for k, cf in LAM_F.items()) - sum(cf * Qh(*k) for k, cf in LAM_H.items()))
check("E3  function values cancel", all(sp.diff(resid, v) == 0 for v in list(fv.values()) + list(hv.values())))
S8 = sp.zeros(dim, dim)
for i in range(dim):
    for j in range(dim):
        cf = resid.coeff(Gs[min(i, j), max(i, j)])
        S8[i, j] = cf if i == j else cf / 2
S7 = sp.Matrix(7, 7, lambda i, j: R(J["S"][i][j]))
check("E4  the residual matrix has zero row and column for s_u, and its 7x7 block equals the stored matrix S",
      all(S8[7, j] == 0 for j in range(dim)) and S8[:7, :7] == S7)
Nk = sp.Matrix([[1, 0, 0, 0, 0, R(1, 6), R(1, 6)], [0, 1, 1, 1, 1, -1, -1]]).T
B = sp.zeros(7, 5)
for col, row in enumerate([1, 2, 3, 4, 6]):
    B[row, col] = 1
minors = [(B.T * S7 * B)[:k, :k].det() for k in range(1, 6)]
check("E5  S is PSD (S N = 0, [N|B] invertible, B^T S B positive definite: same test as order_counterexample.py C7-C9)",
      (S7 * Nk).is_zero_matrix and sp.Matrix.hstack(Nk, B).det() != 0 and all(m > 0 for m in minors))
check("E6  hence F(x_2) - F(u) <= ||x_0 - u||^2/12 for every u in dom h (u = x_* is the special case)",
      all(results[-5:]))

print("OVERALL:", "PASS" if all(results) else "FAIL", f"({sum(results)}/{len(results)})")
sys.exit(0 if all(results) else 1)
