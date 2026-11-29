"""Exact verification of the 7-step silver certificate (proximal gradient descent, k = 3).

Reads theory/checks/silver7_certificate.json and checks, with exact arithmetic in Q(sqrt 2)
(numbers a + b*sqrt 2 stored as pairs of Fractions; signs decided by rational arithmetic):

  [0] the step sizes are the silver schedule (sqrt2, 2, sqrt2, 2+sqrt2, sqrt2, 2, sqrt2);
  [1] the certificate identity
        tau*||d||^2 - (f7 + h7 - fs - hs)
          = sum lam_ij*Qf_ij + sum mu_ij*Qh_ij + sos_scale * sum_k coef_k*||form_k||^2
      as an identity between (a) the coefficients of the 17 function values f0..f7, fs,
      h1..h7, hs and (b) the coefficients of the 153 Gram entries <u, w>,
      u, w in (d, g0..g7, gs, s1..s7).  Both sides are affine in the function values and
      linear in the Gram entries, so (a)+(b) is the polynomial identity;
  [1b] mutation test: perturbing any single multiplier breaks [1];
  [2] every multiplier and every square coefficient is > 0;
  [2b] no inequality Qh_{i,s} is used, i.e. the subgradient of h at the comparison point
      never enters: the bound holds for every comparison point u in dom h;
  [3] tau == 1/(4*sum alpha) == 1/(4*rho^3 - 4);
  [4] lower-bound instances (exact): (a) f = a*x, h = indicator of [0, inf), x0 = 1;
      (b) f = 0, h = a*|x|, x0 = 1 (no thresholding to 0 occurs); gap = tau;
  [5] (floating point, NOT part of the proof) end-to-end sanity check of the sign conventions
      on random instances f = convex quadratic, h = c*||.||_1 in R^8, with a comparison point
      that is the minimiser (first half of the trials) or an arbitrary point (second half).

Independent of silver7_make_certificate.py / silver7_exact.py (nothing is imported from them).
Usage (from the project root):  python theory/checks/silver7_verify.py [certificate.json]
"""
import json
import os
import sys
from fractions import Fraction as Fr

import numpy as np
import sympy as sp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cert_paths  # noqa: E402
N = 7
VEC = ["d"] + [f"g{i}" for i in range(N + 1)] + ["gs"] + [f"s{i}" for i in range(1, N + 1)]
PTS = [str(i) for i in range(N + 1)] + ["s"]
_r2 = sp.sqrt(2)


# ---------- exact helpers: (a, b) means a + b*sqrt 2 -------------------------------------
def parse(e):
    e = sp.expand(sp.radsimp(sp.sympify(e)))
    a = e.subs(_r2, 0)
    b = sp.expand((e - a) / _r2)
    if not (a.is_Rational and b.is_Rational):
        raise ValueError(f"not in Q(sqrt 2): {e}")
    return (Fr(int(a.p), int(a.q)), Fr(int(b.p), int(b.q)))


def add(x, y):
    return (x[0] + y[0], x[1] + y[1])


def mul(x, y):
    return (x[0] * y[0] + 2 * x[1] * y[1], x[0] * y[1] + x[1] * y[0])


def neg(x):
    return (-x[0], -x[1])


ZERO, ONE = (Fr(0), Fr(0)), (Fr(1), Fr(0))
HALF = (Fr(1, 2), Fr(0))


def is_zero(x):
    return x[0] == 0 and x[1] == 0


def is_positive(x):
    a, b = x
    if a >= 0 and b >= 0:
        return a > 0 or b > 0
    if a <= 0 and b <= 0:
        return False
    return a * a > 2 * b * b if a > 0 else 2 * b * b > a * a


def to_float(x):
    return float(x[0]) + float(x[1]) * 2 ** 0.5


# vectors: dict name -> coefficient ; quadratic forms: dict (name, name) sorted -> coefficient
def vadd(u, w, c=ONE):
    out = dict(u)
    for k, v in w.items():
        out[k] = add(out.get(k, ZERO), mul(c, v))
    return out


def acc_ip(Q, u, w, c):
    """Q += c * <u, w>  (collected on unordered pairs of basis vectors)."""
    for a, cu in u.items():
        for b, cw in w.items():
            key = (a, b) if VEC.index(a) <= VEC.index(b) else (b, a)
            Q[key] = add(Q.get(key, ZERO), mul(c, mul(cu, cw)))


def acc_lin(Lc, name, c):
    Lc[name] = add(Lc.get(name, ZERO), c)


def setup(steps):
    d = {"d": ONE}
    g = {str(i): {f"g{i}": ONE} for i in range(N + 1)}
    g["s"] = {"gs": ONE}
    s = {str(i): {f"s{i}": ONE} for i in range(1, N + 1)}       # no s["s"]: never needed
    x = {"s": {}, "0": d}                                        # x_i - u
    for i in range(N):                                           # x_{i+1} = x_i - alpha_i (g_i + s_{i+1})
        x[str(i + 1)] = vadd(x[str(i)], vadd(g[str(i)], s[str(i + 1)]), neg(steps[i]))
    return d, g, s, x


def identity_residual(cert):
    """Returns (linear residual dict, quadratic residual dict) of LHS - RHS; all zero iff identity."""
    steps = [parse(a) for a in cert["steps"]]
    tau = parse(cert["tau"])
    d, g, s, x = setup(steps)
    Lc, Q = {}, {}
    # LHS = tau <d,d> - f7 - h7 + fs + hs
    acc_ip(Q, d, d, tau)
    acc_lin(Lc, "f7", neg(ONE)); acc_lin(Lc, "h7", neg(ONE)); acc_lin(Lc, "fs", ONE); acc_lin(Lc, "hs", ONE)
    # minus lam * Qf_ij,  Qf_ij = f_i - f_j - <g_j, x_i - x_j> - 1/2 ||g_i - g_j||^2
    for key, val in cert["lambda"].items():
        i, j = key.split(",")
        assert i in PTS and j in PTS and i != j
        m = neg(parse(val))
        acc_lin(Lc, f"f{i}", m); acc_lin(Lc, f"f{j}", neg(m))
        acc_ip(Q, g[j], vadd(x[i], x[j], neg(ONE)), neg(m))
        gd = vadd(g[i], g[j], neg(ONE))
        acc_ip(Q, gd, gd, neg(mul(m, HALF)))
    # minus mu * Qh_ij,  Qh_ij = h_i - h_j - <s_j, x_i - x_j>
    for key, val in cert["mu"].items():
        i, j = key.split(",")
        assert i in PTS[1:] and j in PTS[1:] and i != j
        if j == "s":
            raise ValueError("certificate uses the subgradient at the comparison point")
        m = neg(parse(val))
        acc_lin(Lc, f"h{i}", m); acc_lin(Lc, f"h{j}", neg(m))
        acc_ip(Q, s[j], vadd(x[i], x[j], neg(ONE)), neg(m))
    # minus sos
    sc = parse(cert["sos_scale"])
    for sq in cert["sos"]:
        form = {k: parse(v) for k, v in sq["form"].items()}
        assert all(k in VEC for k in form)
        acc_ip(Q, form, form, neg(mul(sc, parse(sq["coef"]))))
    return Lc, Q


def check_identity(cert):
    Lc, Q = identity_residual(cert)
    bad = [k for k, v in Lc.items() if not is_zero(v)] + [k for k, v in Q.items() if not is_zero(v)]
    return not bad, bad


def check_signs(cert):
    bad = []
    for grp in ("lambda", "mu"):
        for k, v in cert[grp].items():
            if not is_positive(parse(v)):
                bad.append((grp, k, v))
    for n, sq in enumerate(cert["sos"]):
        if not is_positive(parse(sq["coef"])):
            bad.append(("sos", n, sq["coef"]))
    if not is_positive(parse(cert["sos_scale"])):
        bad.append(("sos_scale", cert["sos_scale"]))
    return not bad, bad


def check_steps(cert):
    want = [(0, 1), (2, 0), (0, 1), (2, 1), (0, 1), (2, 0), (0, 1)]
    got = [parse(a) for a in cert["steps"]]
    ok = got == [(Fr(a), Fr(b)) for a, b in want]
    # silver formula alpha_t = 1 + rho^(nu(t+1) - 1)
    rho = (Fr(1), Fr(1))
    rho_inv = (Fr(-1), Fr(1))
    assert mul(rho, rho_inv) == ONE
    for t in range(N):
        v, m = 0, t + 1
        while m % 2 == 0:
            m //= 2
            v += 1
        p = rho_inv if v == 0 else ONE
        for _ in range(v - 1):
            p = mul(p, rho)
        ok &= add(ONE, p) == got[t]
    return ok


def check_constant(cert):
    steps = [parse(a) for a in cert["steps"]]
    tau = parse(cert["tau"])
    tot = ZERO
    for a in steps:
        tot = add(tot, a)
    rho = (Fr(1), Fr(1))
    rho3 = mul(rho, mul(rho, rho))
    ok1 = mul(tau, mul((Fr(4), Fr(0)), tot)) == ONE
    ok2 = mul(tau, add(mul((Fr(4), Fr(0)), rho3), (Fr(-4), Fr(0)))) == ONE
    return ok1 and ok2, tot


def check_lower_bounds(cert):
    steps = [parse(a) for a in cert["steps"]]
    tau = parse(cert["tau"])
    tot = ZERO
    for a in steps:
        tot = add(tot, a)
    # a = 1/(2*sum alpha): verify by multiplication
    two_tau = mul((Fr(2), Fr(0)), tau)
    a = two_tau
    assert mul(a, mul((Fr(2), Fr(0)), tot)) == ONE and is_positive(a)
    out = []
    # (a) f = a x, h = indicator of [0, inf): prox = projection; F_* = 0 at x_* = 0
    x, clipped = ONE, False
    for al in steps:
        y = add(x, neg(mul(al, a)))
        if is_positive(y):
            x = y
        else:
            x, clipped = ZERO, True
    gap = mul(a, x)
    out.append(("linear + indicator", gap == tau and not clipped, x, gap))
    # (b) f = 0, h = a|x|: prox_{al*a|.|} = soft threshold at al*a; F_* = 0 at x_* = 0
    x, clipped = ONE, False
    for al in steps:
        t = mul(al, a)
        y = add(x, neg(t))
        if is_positive(y):
            x = y
        else:
            clipped = True
            y2 = add(neg(x), neg(t))
            x = add(x, t) if is_positive(y2) else ZERO
    gap = mul(a, x) if is_positive(x) else mul(a, neg(x))
    out.append(("zero + abs", gap == tau and not clipped, x, gap))
    return out


# ---------- floating-point end-to-end sanity check (not part of the proof) ---------------
def numeric_sanity(cert, trials=20, seed=0):
    rng = np.random.default_rng(seed)
    steps = [to_float(parse(a)) for a in cert["steps"]]
    tau = to_float(parse(cert["tau"]))
    lam = {tuple(k.split(",")): to_float(parse(v)) for k, v in cert["lambda"].items()}
    mu = {tuple(k.split(",")): to_float(parse(v)) for k, v in cert["mu"].items()}
    sos = [(to_float(parse(sq["coef"])), {k: to_float(parse(v)) for k, v in sq["form"].items()})
           for sq in cert["sos"]]
    sc = to_float(parse(cert["sos_scale"]))
    worst_id, worst_q, worst_bound = 0.0, np.inf, np.inf
    n = 8
    for trial in range(trials):
        B = rng.standard_normal((n, n))
        Qm = B @ B.T
        Qm = Qm / np.linalg.eigvalsh(Qm)[-1] * rng.uniform(0.3, 1.0)   # 0 < Q <= I
        c = rng.uniform(0.05, 0.5)
        xs = rng.standard_normal(n) * (rng.random(n) < 0.6)
        ss = np.where(xs != 0, c * np.sign(xs), c * rng.uniform(-1, 1, n))
        lin = -ss - Qm @ xs                                           # xs minimises F
        fun_f = lambda z: 0.5 * z @ Qm @ z + lin @ z
        grad = lambda z: Qm @ z + lin
        fun_h = lambda z: c * np.abs(z).sum()
        u = xs if trial < trials // 2 else xs + rng.standard_normal(n)  # arbitrary comparison point
        x = {"0": xs + rng.standard_normal(n) * 3, "s": u}
        g = {"0": grad(x["0"]), "s": grad(u)}
        s = {}
        for i, al in enumerate(steps):
            y = x[str(i)] - al * g[str(i)]
            x[str(i + 1)] = np.sign(y) * np.maximum(np.abs(y) - al * c, 0)
            g[str(i + 1)] = grad(x[str(i + 1)])
            s[str(i + 1)] = (x[str(i)] - x[str(i + 1)]) / al - g[str(i)]
        vec = {"d": x["0"] - u, "gs": g["s"]}
        vec.update({f"g{i}": g[str(i)] for i in range(N + 1)})
        vec.update({f"s{i}": s[str(i)] for i in range(1, N + 1)})
        Qf = lambda i, j: (fun_f(x[i]) - fun_f(x[j]) - g[j] @ (x[i] - x[j])
                           - 0.5 * np.sum((g[i] - g[j]) ** 2))
        Qh = lambda i, j: fun_h(x[i]) - fun_h(x[j]) - s[j] @ (x[i] - x[j])
        gap = fun_f(x[str(N)]) + fun_h(x[str(N)]) - fun_f(u) - fun_h(u)
        lhs = tau * np.sum(vec["d"] ** 2) - gap
        rhs = sum(l * Qf(*k) for k, l in lam.items()) + sum(m * Qh(*k) for k, m in mu.items())
        tot = 0.0
        for cf, form in sos:
            fv = sum(cc * vec[v] for v, cc in form.items())
            tot += cf * fv @ fv
        rhs += sc * tot
        worst_id = max(worst_id, abs(lhs - rhs) / (1 + abs(lhs)))
        allq = [Qf(i, j) for i in PTS for j in PTS if i != j]
        allq += [Qh(i, j) for i in PTS[1:] for j in PTS[1:-1] if i != j]   # Qh_{i,s} not available
        worst_q = min(worst_q, min(allq))
        worst_bound = min(worst_bound, lhs)
    return worst_id, worst_q, worst_bound


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else cert_paths.cert("silver7_certificate.json")
    print("certificate:", os.path.basename(path))
    with open(path, encoding="utf-8") as fh:
        cert = json.load(fh)
    ok_all = True

    ok = check_steps(cert)
    print(f"[0] steps are the silver schedule (sqrt2, 2, sqrt2, 2+sqrt2, sqrt2, 2, sqrt2): {'PASS' if ok else 'FAIL'}")
    ok_all &= ok

    ok, bad = check_identity(cert)
    print(f"[1] exact identity over Q(sqrt 2) (17 function values + 153 Gram entries): "
          f"{'PASS' if ok else 'FAIL'}")
    if not ok:
        print("    nonzero residual coefficients:", bad[:20])
    ok_all &= ok
    detected = 0
    keys = [("lambda", k) for k in cert["lambda"]] + [("mu", k) for k in cert["mu"]]
    for grp, k in keys:
        mut = json.loads(json.dumps(cert))
        mut[grp][k] = f"({mut[grp][k]}) + 1/1000"
        detected += not check_identity(mut)[0]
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

    ok = all(k.split(",")[1] != "s" for k in cert["mu"])
    print(f"[2b] no Qh_(i,s) used (bound valid for an arbitrary comparison point in dom h): "
          f"{'PASS' if ok else 'FAIL'}")
    ok_all &= ok

    ok, tot = check_constant(cert)
    print(f"[3] tau = 1/(4*sum alpha) = 1/(4 rho^3 - 4), sum alpha = {tot[0]} + {tot[1]}*sqrt(2), "
          f"tau = {cert['tau']} ~ {to_float(parse(cert['tau'])):.10f}: {'PASS' if ok else 'FAIL'}")
    ok_all &= ok

    for name, ok, x7, gap in check_lower_bounds(cert):
        print(f"[4] lower-bound instance '{name}': x_7 = {x7[0]} + {x7[1]}*sqrt(2), "
              f"gap - tau == 0 and no clipping: {'PASS' if ok else 'FAIL'}")
        ok_all &= ok

    eid, qmin, bmin = numeric_sanity(cert)
    ok = eid < 1e-9 and qmin > -1e-9 and bmin > -1e-9
    print(f"[5] float sanity on 20 random quadratic + l1 instances (seed 0; 10 with u = minimiser, "
          f"10 with arbitrary u): max rel. identity error {eid:.1e}, min Q {qmin:.1e}, "
          f"min (tau*||x0-u||^2 - gap) {bmin:.1e}: {'PASS' if ok else 'FAIL'}")
    ok_all &= ok

    print("OVERALL:", "PASS" if ok_all else "FAIL")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
