"""Exact check of the rank-two primal optimal point that was used when the three-step silver
certificate was searched for (a record of how the certificate was found; NOT part of the proof
of the three-step silver bound).

For the two lower-bound instances of the three-step silver schedule (R = 1),
    (a) f(x) = a x, h = indicator of [0, inf)     -> v_1 = (1, a,a,a,a,a, 0,0,0)
    (b) f = 0,      h(x) = a |x|                  -> v_2 = (1, 0,0,0,0,0, a,a,a)
with a = (sqrt 2 - 1)/4, it checks in exact arithmetic over Q(sqrt 2):
  [1] all 20 Qf and 12 Qh interpolation slacks are >= 0 on each instance (primal feasibility
      in Gram form), ||d||^2 = 1, and the objective equals tau = (sqrt 2 - 1)/8;
  [2] the slacks are linear in (G, function values), so every convex combination
      G_theta = theta v_1 v_1^T + (1 - theta) v_2 v_2^T (same combination of function values)
      has slack = theta * slack_1 + (1 - theta) * slack_2 >= 0; checked symbolically in theta;
  [3] v_1, v_2 are linearly independent, so G_theta has rank exactly 2 for 0 < theta < 1;
  [4] which inequalities have strictly positive slack on G_theta (their multipliers vanish in
      every optimal dual solution) and which are tight on both instances.

Usage (from the repository root):  python verify/thmB_rank2_check.py
"""
import sympy as sp

r2 = sp.sqrt(2)
STEPS = [r2, sp.Integer(2), r2]
A = (r2 - 1) / 4
TAU = (r2 - 1) / 8
FP = [0, 1, 2, 3, "*"]
HP = [1, 2, 3, "*"]


def instance(kind):
    """Return scalar data (E = R) of instance 'a' or 'b': x, g, s, f, h (dicts), d."""
    gval, sval = (A, 0) if kind == "a" else (0, A)
    x = {0: sp.Integer(1), "*": sp.Integer(0)}
    for i in range(3):
        x[i + 1] = sp.nsimplify(sp.expand(x[i] - STEPS[i] * (gval + sval)))
    g = {i: sp.sympify(gval) for i in FP}
    s = {i: sp.sympify(sval) for i in (1, 2, 3)}
    s["*"] = -g["*"]
    f = {i: sp.expand(gval * x[i]) for i in FP}
    h = {i: sp.expand(sval * x[i]) for i in HP}
    return x, g, s, f, h


def slacks(inst):
    x, g, s, f, h = inst
    out = {}
    for i in FP:
        for j in FP:
            if i != j:
                out[("f", i, j)] = sp.expand(f[i] - f[j] - g[j] * (x[i] - x[j])
                                             - sp.Rational(1, 2) * (g[i] - g[j]) ** 2)
    for i in HP:
        for j in HP:
            if i != j:
                out[("h", i, j)] = sp.expand(h[i] - h[j] - s[j] * (x[i] - x[j]))
    return out


def vec(inst):
    x, g, s, f, h = inst
    return sp.Matrix([x[0] - x["*"], g[0], g[1], g[2], g[3], g["*"], s[1], s[2], s[3]])


def main():
    ok = True
    insts = {k: instance(k) for k in "ab"}
    sl = {k: slacks(insts[k]) for k in "ab"}
    # [1]
    for k in "ab":
        x, g, s, f, h = insts[k]
        feas = all(sp.simplify(v) >= 0 for v in sl[k].values())
        gap = sp.simplify(f[3] + h[3] - f["*"] - h["*"] - TAU)
        norm = sp.simplify((x[0] - x["*"]) ** 2 - 1)
        good = feas and gap == 0 and norm == 0 and len(sl[k]) == 32
        ok &= good
        print(f"[1] instance ({k}): 32 slacks >= 0, ||d||^2 = 1, gap = tau: {'PASS' if good else 'FAIL'}")
    # [2]
    th = sp.Symbol("theta", positive=True)
    v1, v2 = vec(insts["a"]), vec(insts["b"])
    G = th * v1 * v1.T + (1 - th) * v2 * v2.T
    # every slack is <A, G> + <c, F> (linear in the Gram matrix and the function values), so on
    # (G_theta, F_theta) it equals theta * slack_a + (1 - theta) * slack_b
    comb = {l: sp.expand(th * sl["a"][l] + (1 - th) * sl["b"][l]) for l in sl["a"]}
    lin_ok = all(sp.simplify(c.subs(th, sp.Rational(1, 2))) >= 0 and sp.simplify(c.subs(th, 0)) >= 0
                 and sp.simplify(c.subs(th, 1)) >= 0 for c in comb.values())
    ok &= lin_ok
    print(f"[2] convex combination: all 32 slacks affine in theta and >= 0 at theta = 0, 1/2, 1: "
          f"{'PASS' if lin_ok else 'FAIL'}")
    # [3]
    rk = sp.Matrix.hstack(v1, v2).rank()
    rkG = G.subs(th, sp.Rational(1, 2)).rank()
    good = rk == 2 and rkG == 2
    ok &= good
    print(f"[3] rank[v_1 v_2] = {rk}, rank G_(1/2) = {rkG}: {'PASS' if good else 'FAIL'}")
    # [4]
    pos = sorted((l for l in comb if sp.simplify(comb[l].subs(th, sp.Rational(1, 2))) > 0), key=str)
    tight = sorted((l for l in comb if sp.simplify(sl["a"][l]) == 0 and sp.simplify(sl["b"][l]) == 0), key=str)
    print(f"[4] strictly positive slack on G_theta ({len(pos)}): " + ", ".join(f"Q{l[0]}_{l[1]}{l[2]}" for l in pos))
    print(f"    tight on both instances ({len(tight)}): " + ", ".join(f"Q{l[0]}_{l[1]}{l[2]}" for l in tight))
    need = {("h", 1, "*"), ("h", 2, "*"), ("h", 3, "*")} <= set(pos)
    need2 = all(("f", i, "*") in tight for i in (0, 1, 2, 3))
    ok &= need and need2
    print(f"    Qh_1*, Qh_2*, Qh_3* strictly positive: {'PASS' if need else 'FAIL'};  "
          f"Qf_0*..Qf_3* tight on both: {'PASS' if need2 else 'FAIL'}")
    print("OVERALL:", "PASS" if ok else "FAIL")


if __name__ == "__main__":
    main()
