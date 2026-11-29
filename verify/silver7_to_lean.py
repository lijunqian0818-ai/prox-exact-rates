"""Translate theory/checks/silver7_certificate.json into Lean 4 source (7-step silver, k = 3).

Adapted from thmB_to_lean.py (same method, N = 7, 17 Gram vectors).

Writes ProxExactRates/ProxExactRates/CertSilver7.lean (whole file: generated algebraic part
followed by a fixed, hand-written function-level part kept in this script).

How sqrt(2) is handled.  Every `sqrt(2)` in the JSON is replaced by a real symbol `r`.  With
`r` a free symbol the certificate identity is NOT a polynomial identity; instead

    LHS - RHS = (r^2 - 2) * q ,

where q is a quadratic form in the 17 vectors whose coefficients are polynomials in r.
This script computes q by exact polynomial division (the remainder must be zero, which is
itself an independent re-check of the certificate) and writes the identity with the explicit
correction term, so that Lean can prove it by `gram_expand; ring` with r an atom.  The Lean
theorem then uses the hypothesis `r ^ 2 = 2` to delete the correction term.

Conventions (same as silver7_verify.py):
  Qf_ij = f_i - f_j - <g_j, x_i - x_j> - 1/2 ||g_i - g_j||^2 >= 0
          Lean hypothesis  F{i}{j} : f_j + <g_j, x_i - x_j> + 1/2 * ||g_j - g_i||^2 <= f_i
  Qh_ij = h_i - h_j - <s_j, x_i - x_j> >= 0
          Lean hypothesis  H{i}{j} : h_j + <s_j, x_i - x_j> <= h_i

Usage (from the project root):  python theory/checks/silver7_to_lean.py
"""
import json
import os
import sys

import sympy as sp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cert_paths  # noqa: E402
OUT = os.path.join(cert_paths.LEAN_SRC_DIR, "CertSilver7.lean")

r = sp.Symbol("r")
N = 7
PTS = [str(i) for i in range(N + 1)] + ["s"]
VEC = ["d"] + [f"g{i}" for i in range(N + 1)] + ["gs"] + [f"s{i}" for i in range(1, N + 1)]
LEANVEC = {v: v for v in VEC}
LEANVEC["d"] = "(x0 - xs)"


def parse(s):
    """String in Q(sqrt 2) -> polynomial in r (sqrt(2) replaced by r, no reduction)."""
    e = sp.sympify(s, locals={"sqrt": lambda t: r if t == 2 else sp.sqrt(t)})
    e = sp.expand(e)
    if e.free_symbols - {r}:
        raise ValueError(f"unexpected symbols in {s}")
    return e


def lean(e):
    """Polynomial in r with rational coefficients -> Lean real expression (ascribed)."""
    s = str(sp.expand(e)).replace("**", "^")
    return f"({s} : ℝ)"


# ---------- symbolic re-computation with r as a free symbol ---------------------------
GRAM = {}
for i_, u_ in enumerate(VEC):
    for j_, w_ in enumerate(VEC):
        if i_ <= j_:
            GRAM[(u_, w_)] = GRAM[(w_, u_)] = sp.Symbol(f"G_{u_}_{w_}")


def vadd(a, b, t=1):
    out = dict(a)
    for k, v in b.items():
        out[k] = out.get(k, 0) + t * v
    return out


def ip(u, w):
    return sum(cu * cw * GRAM[(a, b)] for a, cu in u.items() for b, cw in w.items())


def compute_q(cert):
    steps = [parse(a) for a in cert["steps"]]
    tau = parse(cert["tau"])
    g = {str(i): {f"g{i}": sp.Integer(1)} for i in range(N + 1)}
    g["s"] = {"gs": sp.Integer(1)}
    s = {str(i): {f"s{i}": sp.Integer(1)} for i in range(1, N + 1)}
    x = {"s": {}, "0": {"d": sp.Integer(1)}}
    for i in range(N):
        x[str(i + 1)] = vadd(x[str(i)], vadd(g[str(i)], s[str(i + 1)]), -steps[i])
    f = {p: sp.Symbol(f"f{p}") for p in PTS}
    h = {p: sp.Symbol(f"h{p}") for p in PTS[1:]}
    lhs = tau * GRAM[("d", "d")] - (f["7"] + h["7"] - f["s"] - h["s"])
    rhs = 0
    for key, val in cert["lambda"].items():
        i, j = key.split(",")
        dg = vadd(g[i], g[j], -1)
        rhs += parse(val) * (f[i] - f[j] - ip(g[j], vadd(x[i], x[j], -1))
                             - sp.Rational(1, 2) * ip(dg, dg))
    for key, val in cert["mu"].items():
        i, j = key.split(",")
        if j == "s":
            raise ValueError("Qh_{i,*} with positive multiplier: template does not cover it")
        rhs += parse(val) * (h[i] - h[j] - ip(s[j], vadd(x[i], x[j], -1)))
    sos = 0
    for sq in cert["sos"]:
        form = {k: parse(v) for k, v in sq["form"].items()}
        sos += parse(sq["coef"]) * ip(form, form)
    rhs += parse(cert["sos_scale"]) * sos
    diff = sp.expand(lhs - rhs)
    syms = sorted(GRAM_SYMS | set(f.values()) | set(h.values()), key=str)
    quo, rem = sp.div(sp.Poly(diff, r, *syms), sp.Poly(r**2 - 2, r, *syms))
    if not rem.is_zero:
        raise SystemExit("CERTIFICATE FAILS: LHS - RHS is not divisible by r^2 - 2; remainder "
                         f"{rem.as_expr()}")
    q = sp.expand(quo.as_expr())
    if q.free_symbols & (set(f.values()) | set(h.values())):
        raise SystemExit("unexpected: correction term involves function values")
    return q, steps, tau


GRAM_SYMS = set(GRAM.values())


def q_to_lean(q):
    terms = []
    for i_, u in enumerate(VEC):
        for w in VEC[i_:]:
            c = sp.expand(q.coeff(GRAM[(u, w)]))
            if c != 0:
                terms.append(f"{lean(c)} * ⟪{LEANVEC[u]}, {LEANVEC[w]}⟫")
    chk = sp.expand(q - sum(q.coeff(G) * G for G in GRAM_SYMS))
    if chk != 0:
        raise SystemExit("unexpected: q is not linear in the Gram entries")
    return terms


def sqrt2_bounds(coefs):
    """Rational lo < sqrt 2 < hi (continued-fraction convergents) tight enough that every
    coefficient a + b*r (linear in r) is > 0 at both r = lo and r = hi, hence on [lo, hi]."""
    from fractions import Fraction as Fr
    ab = []
    for c in coefs:
        p = sp.Poly(c, r)
        if p.degree() > 1:
            raise SystemExit("coefficient not linear in r")
        a_, b_ = p.coeff_monomial(1), p.coeff_monomial(r)
        ab.append((Fr(int(a_.p), int(a_.q)), Fr(int(b_.p), int(b_.q))))
    p0, q0, p1, q1 = 1, 1, 3, 2            # convergents 1/1, 3/2, 7/5, 17/12, ...
    for _ in range(200):
        c0, c1 = Fr(p0, q0), Fr(p1, q1)
        lo, hi = min(c0, c1), max(c0, c1)
        assert lo * lo < 2 < hi * hi
        if all(a_ + b_ * lo > 0 and a_ + b_ * hi > 0 for a_, b_ in ab):
            return f"{lo.numerator} / {lo.denominator}", f"{hi.numerator} / {hi.denominator}"
        p0, q0, p1, q1 = p1, q1, 2 * p1 + p0, 2 * q1 + q0
    raise SystemExit("some coefficient is not positive")


# ---------- Lean text -------------------------------------------------------------------
def pt(i):
    return "xs" if i == "s" else f"x{i}"


def fv(i):
    return "fs" if i == "s" else f"f{i}"


def hv(i):
    return "hs" if i == "s" else f"h{i}"


def gv(i):
    return "gs" if i == "s" else f"g{i}"


def qf_lhs(i, j):
    return (f"{fv(j)} + ⟪{gv(j)}, {pt(i)} - {pt(j)}⟫ + 1 / 2 * ‖{gv(j)} - {gv(i)}‖ ^ 2", fv(i))


def qh_lhs(i, j):
    return (f"{hv(j)} + ⟪s{j}, {pt(i)} - {pt(j)}⟫", hv(i))


def form_to_lean(form):
    return " + ".join(f"{lean(parse(c))} • {LEANVEC[v]}" for v, c in form.items())


def generate(cert):
    q, steps, tau = compute_q(cert)
    if [sp.expand(a) for a in steps] != [r, 2, r, 2 + r, r, 2, r]:
        raise SystemExit("template assumes the silver steps (r, 2, r, 2 + r, r, 2, r)")
    if sp.expand(tau - (5 * r - 6) / 56) != 0:
        raise SystemExit("template assumes tau = (5 sqrt 2 - 6)/56")
    lam = [(k.split(","), parse(v)) for k, v in cert["lambda"].items()]
    mu = [(k.split(","), parse(v)) for k, v in cert["mu"].items()]
    sos = [(parse(sq["coef"]), sq["form"]) for sq in cert["sos"]]
    scale = parse(cert["sos_scale"])

    hyps, names = [], []
    for (i, j), _ in lam:
        a, b = qf_lhs(i, j)
        names.append(f"F{i}{j}")
        hyps.append(f"    (F{i}{j} : {a} ≤ {b})")
    for (i, j), _ in mu:
        a, b = qh_lhs(i, j)
        names.append(f"H{i}{j}")
        hyps.append(f"    (H{i}{j} : {a} ≤ {b})")

    rhs_lines = []
    for (i, j), c in lam:
        a, b = qf_lhs(i, j)
        rhs_lines.append(f"{lean(c)} * ({b} - ({a}))")
    for (i, j), c in mu:
        a, b = qh_lhs(i, j)
        rhs_lines.append(f"{lean(c)} * ({b} - ({a}))")
    for c, form in sos:
        rhs_lines.append(f"{lean(scale)} * ({lean(c)} * ‖{form_to_lean(form)}‖ ^ 2)")
    qterms = q_to_lean(q)
    rhs = "\n      + ".join(rhs_lines)
    qtxt = "\n          + ".join(qterms)

    lo, hi = sqrt2_bounds([c for _, c in lam + mu] + [c for c, _ in sos])
    pos_lines = []
    for n, ((i, j), c) in enumerate(lam + mu):
        pos_lines.append(f"  have p{n} := mul_nonneg (by linarith only [hlo, hhi] : (0 : ℝ) ≤ {lean(c)}) "
                         f"(sub_nonneg.mpr {names[n]})")
    for n, (c, form) in enumerate(sos):
        pos_lines.append(f"  have n{n} := mul_nonneg (by norm_num : (0 : ℝ) ≤ {lean(scale)})\n"
                         f"    (mul_nonneg (by linarith only [hlo, hhi] : (0 : ℝ) ≤ {lean(c)})\n"
                         f"    (sq_nonneg ‖{form_to_lean(form)}‖))")
    # explicit proof term for 0 <= sum (left-associated); a single big `linarith` over the
    # 22 products timed out at the default 200000 heartbeats
    allnames = [f"p{n}" for n in range(len(lam) + len(mu))] + [f"n{n}" for n in range(len(sos))]
    term = allnames[0]
    for nm in allnames[1:]:
        term = f"(add_nonneg {term} {nm})"
    pos_lines.append("  refine sub_nonneg.mp ?_\n  rw [key]\n  exact " + term)

    vars_ = ("{x0 x1 x2 x3 x4 x5 x6 x7 xs g0 g1 g2 g3 g4 g5 g6 g7 gs s1 s2 s3 s4 s5 s6 s7 : E}\n"
             "    {f0 f1 f2 f3 f4 f5 f6 f7 fs h1 h2 h3 h4 h5 h6 h7 hs r : ℝ}")
    lhs = "(5 * r - 6) / 56 * ‖x0 - xs‖ ^ 2 - (f7 + h7 - (fs + hs))"

    # function-level arguments: Qf_ij = I x_j x_i ; Qh_ij = (step j).2 x_i (x_i ∈ D)
    mem = {str(i): f"hp{i}.1" for i in range(1, N + 1)}
    mem["s"] = "hxs"
    args = []
    for (i, j), _ in lam:
        args.append(f"(I {pt(j)} {pt(i)})")
    for (i, j), _ in mu:
        args.append(f"(hp{j}.2 {pt(i)} {mem[i]})")
    argtxt = "\n    ".join(args)

    return TEMPLATE.format(vars=vars_, lhs=lhs, rhs=rhs, qtxt=qtxt, hyps="\n".join(hyps),
                           pos="\n".join(pos_lines), nlam=len(lam), nmu=len(mu), nsos=len(sos),
                           args=argtxt, lo=lo, hi=hi)


TEMPLATE = """import ProxExactRates.CertOneStep

/-!
# Seven proximal gradient steps with the silver schedule `(√2, 2, √2, 2+√2, √2, 2, √2)`: upper bound

**The algebraic part of this file (`silver7_identity`, `cert_silver7`) is generated by
`theory/checks/silver7_to_lean.py` from `theory/checks/silver7_certificate.json`.  Do not edit
it by hand; rerun the script.**

Certificate: {nlam} multipliers on smooth interpolation inequalities, {nmu} multipliers on
subgradient inequalities, {nsos} squares; all coefficients lie in `ℚ(√2)`.

`√2` is represented by a real number `r` with `0 < r` and `r ^ 2 = 2`.  With `r` a free
variable the certificate identity holds only up to a multiple of `r ^ 2 - 2`; the identity
`silver7_identity` is stated with this explicit correction term (computed by exact polynomial
division in the generator), and is a genuine polynomial identity proved by `gram_expand; ring`.

Conventions (as in `silver7_verify.py`): `Fij` is the inequality `Qf_ij ≥ 0`, `Hij` is
`Qh_ij ≥ 0`, with `s` standing for the comparison point.

No inequality `Qh_(i,*)` is used: the bound holds for an arbitrary comparison point `xs ∈ D`.
-/

set_option linter.style.longLine false

open InnerProductSpace Set
open scoped RealInnerProductSpace

namespace ProxExactRates

variable {{E : Type*}} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

set_option maxHeartbeats 0 in
set_option maxRecDepth 100000 in
/-- **Certificate identity (7-step silver)** with `r` a free real variable: a polynomial identity
in `r`, the function values and the Gram entries.  The last summand vanishes when `r ^ 2 = 2`. -/
theorem silver7_identity {vars}
    (hx1 : x1 = x0 - r • (g0 + s1)) (hx2 : x2 = x1 - (2 : ℝ) • (g1 + s2))
    (hx3 : x3 = x2 - r • (g2 + s3)) (hx4 : x4 = x3 - (2 + r) • (g3 + s4))
    (hx5 : x5 = x4 - r • (g4 + s5)) (hx6 : x6 = x5 - (2 : ℝ) • (g5 + s6))
    (hx7 : x7 = x6 - r • (g6 + s7)) :
    {lhs}
      = {rhs}
      + (r ^ 2 - 2) *
          ({qtxt}) := by
  subst hx7 hx6 hx5 hx4 hx3 hx2 hx1
  gram_expand
  ring

/-- Tight rational bounds for `√2`, enough to decide the sign of every certificate coefficient. -/
theorem silver7_sq_two_bounds {{r : ℝ}} (hr : 0 < r) (hr2 : r ^ 2 = 2) :
    ({lo} : ℝ) < r ∧ r < ({hi} : ℝ) := by
  have h2 : r * r = 2 := by rw [← hr2]; ring
  constructor
  · by_contra hc
    rw [not_lt] at hc
    have h3 : r * r ≤ ({lo} : ℝ) * ({lo} : ℝ) := mul_le_mul hc hc hr.le (by norm_num)
    rw [h2] at h3
    norm_num at h3
  · by_contra hc
    rw [not_lt] at hc
    have h3 : ({hi} : ℝ) * ({hi} : ℝ) ≤ r * r := mul_le_mul hc hc (by norm_num) hr.le
    rw [h2] at h3
    norm_num at h3

set_option maxHeartbeats 0 in
/-- **Algebraic certificate, 7-step silver.**  `r` plays the role of `√2`. -/
theorem cert_silver7 {vars}
    (hr : 0 < r) (hr2 : r ^ 2 = 2)
    (hstep1 : x0 - x1 = r • (g0 + s1)) (hstep2 : x1 - x2 = (2 : ℝ) • (g1 + s2))
    (hstep3 : x2 - x3 = r • (g2 + s3)) (hstep4 : x3 - x4 = (2 + r) • (g3 + s4))
    (hstep5 : x4 - x5 = r • (g4 + s5)) (hstep6 : x5 - x6 = (2 : ℝ) • (g5 + s6))
    (hstep7 : x6 - x7 = r • (g6 + s7))
{hyps} :
    f7 + h7 - (fs + hs) ≤ (5 * r - 6) / 56 * ‖x0 - xs‖ ^ 2 := by
  have hx1 : x1 = x0 - r • (g0 + s1) := by rw [← hstep1]; abel
  have hx2 : x2 = x1 - (2 : ℝ) • (g1 + s2) := by rw [← hstep2]; abel
  have hx3 : x3 = x2 - r • (g2 + s3) := by rw [← hstep3]; abel
  have hx4 : x4 = x3 - (2 + r) • (g3 + s4) := by rw [← hstep4]; abel
  have hx5 : x5 = x4 - r • (g4 + s5) := by rw [← hstep5]; abel
  have hx6 : x6 = x5 - (2 : ℝ) • (g5 + s6) := by rw [← hstep6]; abel
  have hx7 : x7 = x6 - r • (g6 + s7) := by rw [← hstep7]; abel
  have key := silver7_identity (f0 := f0) (f1 := f1) (f2 := f2) (f3 := f3) (f4 := f4) (f5 := f5)
    (f6 := f6) (f7 := f7) (fs := fs) (h1 := h1) (h2 := h2) (h3 := h3) (h4 := h4) (h5 := h5)
    (h6 := h6) (h7 := h7) (hs := hs) (gs := gs) (g7 := g7) (xs := xs)
    hx1 hx2 hx3 hx4 hx5 hx6 hx7
  rw [hr2, sub_self, zero_mul, add_zero] at key
  obtain ⟨hlo, hhi⟩ := silver7_sq_two_bounds hr hr2
{pos}

section FunctionLevel

variable {{f h : E → ℝ}} {{f' : E → E}} {{D : Set E}} {{x0 x1 x2 x3 x4 x5 x6 x7 xs : E}}

/-- **7-step silver, upper bound, function level, with `r` in place of `√2`** (`L = 1`).
Steps in certificate form (`IsProxGradStep`); `xs` is any point of `D`. -/
theorem silver7_rate_of_sq_two {{r : ℝ}} (hr : 0 < r) (hr2 : r ^ 2 = 2)
    (hconv : ConvexOn ℝ univ f) (hf : ∀ x, HasGradAt f (f' x) x) (hL : GradLipschitz f' 1)
    (hxs : xs ∈ D)
    (hp1 : IsProxGradStep f' h D r x0 x1) (hp2 : IsProxGradStep f' h D 2 x1 x2)
    (hp3 : IsProxGradStep f' h D r x2 x3) (hp4 : IsProxGradStep f' h D (2 + r) x3 x4)
    (hp5 : IsProxGradStep f' h D r x4 x5) (hp6 : IsProxGradStep f' h D 2 x5 x6)
    (hp7 : IsProxGradStep f' h D r x6 x7) :
    f x7 + h x7 - (f xs + h xs) ≤ (5 * r - 6) / 56 * ‖x0 - xs‖ ^ 2 := by
  have I : ∀ x y : E, f x + ⟪f' x, y - x⟫ + 1 / 2 * ‖f' x - f' y‖ ^ 2 ≤ f y := by
    intro x y
    have := smooth_convex_interp one_pos hconv hf hL x y
    rw [mul_one] at this
    exact this
  have st : ∀ {{α : ℝ}} (_ : α ≠ 0) (x p : E),
      x - p = α • (f' x + (α⁻¹ • (x - p) - f' x)) := by
    intro α hα x p
    rw [add_sub_cancel, smul_smul, mul_inv_cancel₀ hα, one_smul]
  have h2r : (2 + r) ≠ 0 := (add_pos two_pos hr).ne'
  exact cert_silver7 hr hr2 (st hr.ne' x0 x1) (st two_ne_zero x1 x2) (st hr.ne' x2 x3)
    (st h2r x3 x4) (st hr.ne' x4 x5) (st two_ne_zero x5 x6) (st hr.ne' x6 x7)
    {args}

/-- **7-step silver, upper bound, genuine prox, arbitrary comparison point `xs ∈ D`** (`L = 1`):
`F(x₇) - F(xs) ≤ (5√2 - 6)/56 · ‖x₀ - xs‖² = ‖x₀ - xs‖² / (4ρ³ - 4)`, `ρ = 1 + √2`. -/
theorem silver7_rate_prox
    (hconv : ConvexOn ℝ univ f) (hf : ∀ x, HasGradAt f (f' x) x) (hL : GradLipschitz f' 1)
    (hh : ConvexOn ℝ D h) (hxs : xs ∈ D)
    (hp1 : IsProxWithin h D (Real.sqrt 2) (x0 - Real.sqrt 2 • f' x0) x1)
    (hp2 : IsProxWithin h D 2 (x1 - (2 : ℝ) • f' x1) x2)
    (hp3 : IsProxWithin h D (Real.sqrt 2) (x2 - Real.sqrt 2 • f' x2) x3)
    (hp4 : IsProxWithin h D (2 + Real.sqrt 2) (x3 - (2 + Real.sqrt 2) • f' x3) x4)
    (hp5 : IsProxWithin h D (Real.sqrt 2) (x4 - Real.sqrt 2 • f' x4) x5)
    (hp6 : IsProxWithin h D 2 (x5 - (2 : ℝ) • f' x5) x6)
    (hp7 : IsProxWithin h D (Real.sqrt 2) (x6 - Real.sqrt 2 • f' x6) x7) :
    f x7 + h x7 - (f xs + h xs) ≤ (5 * Real.sqrt 2 - 6) / 56 * ‖x0 - xs‖ ^ 2 :=
  have hr0 : (0 : ℝ) < Real.sqrt 2 := Real.sqrt_pos.mpr two_pos
  have hr : Real.sqrt 2 ≠ 0 := hr0.ne'
  have h2r : (2 + Real.sqrt 2) ≠ 0 := (add_pos two_pos hr0).ne'
  silver7_rate_of_sq_two hr0 (Real.sq_sqrt two_pos.le) hconv hf hL hxs
    (isProxGradStep_of_prox hr hh hp1) (isProxGradStep_of_prox two_ne_zero hh hp2)
    (isProxGradStep_of_prox hr hh hp3) (isProxGradStep_of_prox h2r hh hp4)
    (isProxGradStep_of_prox hr hh hp5) (isProxGradStep_of_prox two_ne_zero hh hp6)
    (isProxGradStep_of_prox hr hh hp7)

/-- The constant: `(5√2 - 6)/56 · (4ρ³ - 4) = 1` with `ρ = 1 + √2`. -/
theorem silver7_const : (5 * Real.sqrt 2 - 6) / 56 * (4 * (1 + Real.sqrt 2) ^ 3 - 4) = 1 := by
  have h2 : Real.sqrt 2 ^ 2 = 2 := Real.sq_sqrt two_pos.le
  linear_combination (5 * Real.sqrt 2 ^ 2 + 9 * Real.sqrt 2 + 7) / 14 * h2

end FunctionLevel

end ProxExactRates
"""


def main():
    with open(cert_paths.cert("silver7_certificate.json"), encoding="utf-8") as fh:
        cert = json.load(fh)
    text = generate(cert)
    out = sys.argv[1] if len(sys.argv) > 1 else OUT
    with open(out, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    print(f"wrote {out} ({len(text.splitlines())} lines)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
