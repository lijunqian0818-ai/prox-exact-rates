"""Exact verification of the three-step silver bound (silver 3-step proximal gradient descent).

Reads certificates/thmB_certificate.json and checks, with exact arithmetic in Q(sqrt 2):

  [1] the certificate identity, as a polynomial identity in the 45 Gram entries of
      (d, g0, g1, g2, g3, gs, s1, s2, s3) and the function values f0..f3, fs, h1..h3, hs:
        tau*||d||^2 - (f3 + h3 - fs - hs)
          = sum lam_ij*Qf_ij + sum mu_ij*Qh_ij + sos_scale * sum_k coef_k*||form_k||^2 ;
  [2] every multiplier lam_ij, mu_ij is > 0 and every coef_k is > 0 (sign of a + b*sqrt 2
      decided by rational arithmetic only);
  [3] tau == 1/(4*(alpha_0+alpha_1+alpha_2)) == 1/(4*rho^2 - 4), rho = 1 + sqrt 2;
  [4] lower-bound instances (exact): (a) f = a*x, h = indicator of [0, inf), x0 = 1
      (Bok & Altschuler, arXiv:2412.05497, App. A.2); (b) f = 0, h = a*|x|, x0 = 1
      (finite everywhere); both give F(x_3) - F_* = tau * |x0 - x_*|^2;
  [5] (floating point, NOT part of the proof) end-to-end sanity check of the sign
      conventions on random instances f = convex quadratic, h = c*||.||_1 in R^6:
      the identity holds to rounding error with the actual iterates, all Qf, Qh >= 0,
      and the bound holds.

Independent of thmB_make_certificate.py (nothing is imported from it).
Usage (from the repository root):  python verify/thmB_verify.py
"""
import json
import os
import sys
from fractions import Fraction as Fr

import numpy as np
import sympy as sp

r2 = sp.sqrt(2)
VEC = ["d", "g0", "g1", "g2", "g3", "gs", "s1", "s2", "s3"]
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cert_paths  # noqa: E402


# ---------- exact helpers -------------------------------------------------------------
def split(e):
    """e in Q(sqrt 2) -> (a, b) Fractions with e = a + b*sqrt 2."""
    e = sp.expand(sp.radsimp(sp.sympify(e)))
    a = e.subs(r2, 0)
    b = sp.expand((e - a) / r2)
    if not (a.is_Rational and b.is_Rational):
        raise ValueError(f"not in Q(sqrt 2): {e}")
    return Fr(int(a.p), int(a.q)), Fr(int(b.p), int(b.q))


def is_positive(e):
    """Sign of a + b*sqrt 2 using rational arithmetic only."""
    a, b = split(e)
    if a >= 0 and b >= 0:
        return a > 0 or b > 0
    if a <= 0 and b <= 0:
        return False
    return a * a > 2 * b * b if a > 0 else 2 * b * b > a * a


class V:
    """Formal linear combination of the basis vectors VEC with coefficients in Q(sqrt 2)."""

    def __init__(self, c=None):
        self.c = {k: sp.sympify(v) for k, v in (c or {}).items()}

    def __add__(self, o):
        out = dict(self.c)
        for k, v in o.c.items():
            out[k] = out.get(k, 0) + v
        return V(out)

    def __sub__(self, o):
        return self + o * (-1)

    def __mul__(self, t):
        return V({k: v * t for k, v in self.c.items()})


GRAM = {}
for _i, _u in enumerate(VEC):
    for _j, _w in enumerate(VEC):
        if _i <= _j:
            GRAM[(_u, _w)] = GRAM[(_w, _u)] = sp.Symbol(f"G_{_u}_{_w}")


def ip(u, w):
    return sum(cu * cw * GRAM[(a, b)] for a, cu in u.c.items() for b, cw in w.c.items())


def check_identity(cert):
    steps = [sp.sympify(a) for a in cert["steps"]]
    tau = sp.sympify(cert["tau"])
    d = V({"d": 1})
    g = {str(i): V({f"g{i}": 1}) for i in range(4)}
    g["s"] = V({"gs": 1})
    s = {str(i): V({f"s{i}": 1}) for i in (1, 2, 3)}
    s["s"] = g["s"] * (-1)                      # s_* = -grad f(x_*)
    x = {"s": V(), "0": d}                       # x_i - x_*
    for i in range(3):                           # x_{i+1} = x_i - alpha_i (g_i + s_{i+1})
        x[str(i + 1)] = x[str(i)] - (g[str(i)] + s[str(i + 1)]) * steps[i]
    f = {p: sp.Symbol(f"f{p}") for p in "0123s"}
    h = {p: sp.Symbol(f"h{p}") for p in "123s"}

    def Qf(i, j):
        return f[i] - f[j] - ip(g[j], x[i] - x[j]) - sp.Rational(1, 2) * ip(g[i] - g[j], g[i] - g[j])

    def Qh(i, j):
        return h[i] - h[j] - ip(s[j], x[i] - x[j])

    lhs = tau * ip(d, d) - (f["3"] + h["3"] - f["s"] - h["s"])
    rhs = 0
    for key, val in cert["lambda"].items():
        i, j = key.split(",")
        rhs += sp.sympify(val) * Qf(i, j)
    for key, val in cert["mu"].items():
        i, j = key.split(",")
        rhs += sp.sympify(val) * Qh(i, j)
    sos = 0
    for sq in cert["sos"]:
        form = V(sq["form"])
        sos += sp.sympify(sq["coef"]) * ip(form, form)
    rhs += sp.sympify(cert["sos_scale"]) * sos
    diff = sp.expand(lhs - rhs)
    return diff == 0, diff


def check_signs(cert):
    bad = []
    for grp in ("lambda", "mu"):
        for k, v in cert[grp].items():
            if not is_positive(v):
                bad.append((grp, k, v))
    for n, sq in enumerate(cert["sos"]):
        if not is_positive(sq["coef"]):
            bad.append(("sos", n, sq["coef"]))
        for v in sq["form"].values():
            split(v)  # raises if not in Q(sqrt 2)
    if not is_positive(cert["sos_scale"]):
        bad.append(("sos_scale", cert["sos_scale"]))
    return not bad, bad


def check_constant(cert):
    steps = [sp.sympify(a) for a in cert["steps"]]
    tau = sp.sympify(cert["tau"])
    rho = 1 + r2
    ok1 = sp.simplify(tau - 1 / (4 * sum(steps))) == 0
    ok2 = sp.simplify(tau - 1 / (4 * rho**2 - 4)) == 0
    ok3 = [sp.simplify(a - b) for a, b in zip(steps, [r2, 2, r2])] == [0, 0, 0]
    return ok1 and ok2 and ok3


def check_lower_bounds(cert):
    steps = [sp.sympify(a) for a in cert["steps"]]
    tau = sp.sympify(cert["tau"])
    a = 1 / (2 * sum(steps))                    # = (sqrt 2 - 1)/4
    out = []
    # (a) f = a x, h = indicator of [0, inf): prox = projection onto [0, inf)
    x = sp.Integer(1)
    for al in steps:
        y = sp.nsimplify(sp.expand(x - al * a))
        x = y if is_positive(y) else sp.Integer(0)
    gap = sp.simplify(a * x - 0)                 # F_* = 0 at x_* = 0 since a > 0
    out.append(("linear + indicator", sp.simplify(gap - tau) == 0 and is_positive(a), x, gap))
    # (b) f = 0, h = c|x| with c = a: prox_{al*c|.|} = soft threshold at al*c
    x = sp.Integer(1)
    for al in steps:
        t = al * a
        y = sp.expand(x - t)
        if is_positive(y):
            x = y
        elif is_positive(sp.expand(-x - t)):
            x = sp.expand(x + t)
        else:
            x = sp.Integer(0)
    x = sp.radsimp(x)
    gap = sp.simplify(a * sp.Abs(x))             # F_* = 0 at x_* = 0
    out.append(("zero + abs", sp.simplify(gap - tau) == 0, x, gap))
    return out


# ---------- floating-point end-to-end sanity check (not part of the proof) ------------
def numeric_sanity(cert, trials=20, seed=0):
    rng = np.random.default_rng(seed)
    steps = [float(sp.sympify(a)) for a in cert["steps"]]
    tau = float(sp.sympify(cert["tau"]))
    lam = {tuple(k.split(",")): float(sp.sympify(v)) for k, v in cert["lambda"].items()}
    mu = {tuple(k.split(",")): float(sp.sympify(v)) for k, v in cert["mu"].items()}
    worst_id, worst_q, worst_bound = 0.0, np.inf, np.inf
    n = 6
    for _ in range(trials):
        B = rng.standard_normal((n, n))
        Q = B @ B.T
        Q = Q / np.linalg.eigvalsh(Q)[-1] * rng.uniform(0.3, 1.0)   # 0 < Q <= I
        c = rng.uniform(0.05, 0.5)
        xs = rng.standard_normal(n) * (rng.random(n) < 0.6)          # sparse minimiser
        ss = np.where(xs != 0, c * np.sign(xs), c * rng.uniform(-1, 1, n))  # in c*subdiff|.|_1(xs)
        lin = -ss - Q @ xs                                           # grad f(xs) = -ss
        fun_f = lambda z: 0.5 * z @ Q @ z + lin @ z
        grad = lambda z: Q @ z + lin
        fun_h = lambda z: c * np.abs(z).sum()
        x = {"0": xs + rng.standard_normal(n) * 3, "s": xs}
        g = {"0": grad(x["0"]), "s": grad(xs)}
        s = {"s": ss}
        for i, al in enumerate(steps):
            y = x[str(i)] - al * g[str(i)]
            x[str(i + 1)] = np.sign(y) * np.maximum(np.abs(y) - al * c, 0)
            g[str(i + 1)] = grad(x[str(i + 1)])
            s[str(i + 1)] = (x[str(i)] - x[str(i + 1)]) / al - g[str(i)]
        vec = {"d": x["0"] - xs, "gs": g["s"]}
        vec.update({f"g{i}": g[str(i)] for i in range(4)})
        vec.update({f"s{i}": s[str(i)] for i in (1, 2, 3)})
        Qf = lambda i, j: (fun_f(x[i]) - fun_f(x[j]) - g[j] @ (x[i] - x[j])
                           - 0.5 * np.sum((g[i] - g[j]) ** 2))
        Qh = lambda i, j: fun_h(x[i]) - fun_h(x[j]) - s[j] @ (x[i] - x[j])
        gap = fun_f(x["3"]) + fun_h(x["3"]) - fun_f(xs) - fun_h(xs)
        lhs = tau * np.sum(vec["d"] ** 2) - gap
        rhs = sum(l * Qf(*k) for k, l in lam.items()) + sum(m * Qh(*k) for k, m in mu.items())
        sos = 0.0
        for sq in cert["sos"]:
            form = sum(float(sp.sympify(cf)) * vec[v] for v, cf in sq["form"].items())
            sos += float(sp.sympify(sq["coef"])) * form @ form
        rhs += float(sp.sympify(cert["sos_scale"])) * sos
        worst_id = max(worst_id, abs(lhs - rhs) / (1 + abs(lhs)))
        allq = [Qf(i, j) for i in "0123s" for j in "0123s" if i != j]
        allq += [Qh(i, j) for i in "123s" for j in "123s" if i != j]
        worst_q = min(worst_q, min(allq))
        worst_bound = min(worst_bound, lhs)
    return worst_id, worst_q, worst_bound


def main():
    with open(cert_paths.cert("thmB_certificate.json"), encoding="utf-8") as fh:
        cert = json.load(fh)
    ok_all = True

    ok, diff = check_identity(cert)
    print(f"[1] exact identity over Q(sqrt 2) (45 Gram symbols + 9 function values): "
          f"{'PASS' if ok else 'FAIL'}")
    if not ok:
        print("    residual:", diff)
    ok_all &= ok
    # mutation test: the check must fail when any single multiplier is perturbed
    detected = 0
    keys = [("lambda", k) for k in cert["lambda"]] + [("mu", k) for k in cert["mu"]]
    for grp, k in keys:
        bad = json.loads(json.dumps(cert))
        bad[grp][k] = f"({bad[grp][k]}) + 1/1000"
        detected += not check_identity(bad)[0]
    ok = detected == len(keys)
    print(f"[1b] mutation test (perturbing each multiplier breaks the identity): "
          f"{detected}/{len(keys)} detected: {'PASS' if ok else 'FAIL'}")
    ok_all &= ok

    ok, bad = check_signs(cert)
    nmult = len(cert["lambda"]) + len(cert["mu"])
    print(f"[2] {nmult} multipliers > 0 and {len(cert['sos'])} square coefficients > 0: "
          f"{'PASS' if ok else 'FAIL'}")
    if not ok:
        print("    offending:", bad)
    ok_all &= ok

    ok = check_constant(cert)
    print(f"[3] tau = 1/(4*sum alpha) = 1/(4 rho^2 - 4) = {cert['tau']}: {'PASS' if ok else 'FAIL'}")
    ok_all &= ok

    for name, ok, x3, gap in check_lower_bounds(cert):
        print(f"[4] lower-bound instance '{name}': x_3 = {x3}, F(x_3) - F_* = {gap}: "
              f"{'PASS' if ok else 'FAIL'}")
        ok_all &= ok

    eid, qmin, bmin = numeric_sanity(cert)
    ok = eid < 1e-9 and qmin > -1e-9 and bmin > -1e-9
    print(f"[5] float sanity on 20 random quadratic + l1 instances (seed 0): "
          f"max rel. identity error {eid:.1e}, min Q {qmin:.1e}, min (tau*R^2 - gap) {bmin:.1e}: "
          f"{'PASS' if ok else 'FAIL'}")
    ok_all &= ok

    print("OVERALL:", "PASS" if ok_all else "FAIL")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
