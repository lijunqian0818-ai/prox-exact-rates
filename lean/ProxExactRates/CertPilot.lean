import ProxExactRates.Prox

/-!
# One-step theorem, upper bound for short stepsizes `0 < α ≤ 3/2` (regime 1)

Target: `F(x⁺) - F(x_*) ≤ ‖x - x_*‖² / (4α)`.

Structure (the same three layers are used for every upper bound in this project):

1. `gram_expand`  : a tactic turning every `‖·‖²` / `⟪·,·⟫` of linear combinations into a
   polynomial in the Gram entries `⟪bᵢ, bⱼ⟫` of the basis vectors (atoms for `ring`).
2. `cert_regime1` : the *algebraic* statement.  Hypotheses are the interpolation / subgradient
   inequalities at abstract vectors and reals; the proof is one identity
   "target slack = Σ λ·(inequality slack) + Σ c·‖v‖²" checked by `gram_expand; ring`,
   followed by `nlinarith`/`linarith`.
3. `one_step_rate_short` : the *function-level* statement, obtained by feeding
   `smooth_convex_interp` and the subgradient relation into 2.

Certificate (from `certificates/thmA_certificate.json`, regime 1, multiplied by `4α`):
multipliers `λ(0,1) = λ(*,1) = λ(*,0) = 1/2`, `μ(*,1) = 1`, and
`‖d‖² - 4α(F₁ - F_*) = 4α Σ λ·slack + ‖α(g₀+g₁+2s₁) - d‖² + (α/2)‖2g_* - g₀ - g₁‖²
                          + (α(3-2α)/2)‖g₀ - g₁‖²`.
-/

open InnerProductSpace Set
open scoped RealInnerProductSpace

namespace ProxExactRates

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Expand norms squared and inner products of linear combinations into Gram entries, and
normalise the order inside each `⟪·,·⟫` so that `ring` can finish. -/
macro "gram_expand" : tactic =>
  `(tactic| (
    simp only [← real_inner_self_eq_norm_sq, inner_add_left, inner_add_right, inner_sub_left,
      inner_sub_right, real_inner_smul_left, real_inner_smul_right, inner_neg_left,
      inner_neg_right, inner_zero_left, inner_zero_right]
    try simp only [real_inner_comm]))

/-- **Algebraic certificate, regime 1** (`0 < α ≤ 3/2`), stated without division. -/
theorem cert_regime1 {x0 x1 xs g0 g1 gs s1 : E} {f0 f1 fs h1 hs α : ℝ}
    (hα : 0 < α) (hα' : α ≤ 3 / 2)
    (hstep : x0 - x1 = α • (g0 + s1))
    (H01 : f1 + ⟪g1, x0 - x1⟫ + 1 / 2 * ‖g1 - g0‖ ^ 2 ≤ f0)
    (Hs1 : f1 + ⟪g1, xs - x1⟫ + 1 / 2 * ‖g1 - gs‖ ^ 2 ≤ fs)
    (Hs0 : f0 + ⟪g0, xs - x0⟫ + 1 / 2 * ‖g0 - gs‖ ^ 2 ≤ fs)
    (Ms1 : h1 + ⟪s1, xs - x1⟫ ≤ hs) :
    4 * α * (f1 + h1 - (fs + hs)) ≤ ‖x0 - xs‖ ^ 2 := by
  have hx1 : x1 = x0 - α • (g0 + s1) := by rw [← hstep]; abel
  subst hx1
  have key : ‖x0 - xs‖ ^ 2 - 4 * α * (f1 + h1 - (fs + hs))
      = 2 * α * (f0 - (f1 + ⟪g1, x0 - (x0 - α • (g0 + s1))⟫ + 1 / 2 * ‖g1 - g0‖ ^ 2))
      + 2 * α * (fs - (f1 + ⟪g1, xs - (x0 - α • (g0 + s1))⟫ + 1 / 2 * ‖g1 - gs‖ ^ 2))
      + 2 * α * (fs - (f0 + ⟪g0, xs - x0⟫ + 1 / 2 * ‖g0 - gs‖ ^ 2))
      + 4 * α * (hs - (h1 + ⟪s1, xs - (x0 - α • (g0 + s1))⟫))
      + ‖α • (g0 + g1 + (2 : ℝ) • s1) - (x0 - xs)‖ ^ 2
      + α / 2 * ‖(2 : ℝ) • gs - g0 - g1‖ ^ 2
      + α * (3 - 2 * α) / 2 * ‖g0 - g1‖ ^ 2 := by
    gram_expand
    ring
  have n1 := sq_nonneg ‖α • (g0 + g1 + (2 : ℝ) • s1) - (x0 - xs)‖
  have n2 := mul_nonneg (by positivity : (0 : ℝ) ≤ α / 2) (sq_nonneg ‖(2 : ℝ) • gs - g0 - g1‖)
  have n3 := mul_nonneg (by nlinarith : (0 : ℝ) ≤ α * (3 - 2 * α) / 2) (sq_nonneg ‖g0 - g1‖)
  have p1 := mul_nonneg (by positivity : (0 : ℝ) ≤ 2 * α) (sub_nonneg.mpr H01)
  have p2 := mul_nonneg (by positivity : (0 : ℝ) ≤ 2 * α) (sub_nonneg.mpr Hs1)
  have p3 := mul_nonneg (by positivity : (0 : ℝ) ≤ 2 * α) (sub_nonneg.mpr Hs0)
  have p4 := mul_nonneg (by positivity : (0 : ℝ) ≤ 4 * α) (sub_nonneg.mpr Ms1)
  linarith

/-- **One proximal gradient step, short stepsizes** (function level, `L = 1`).
For `f` convex with 1-Lipschitz gradient, `h` with domain `D`, any comparison point `xs ∈ D`
and a proximal gradient step `p` from `x` with `0 < α ≤ 3/2`:
`F(p) - F(xs) ≤ ‖x - xs‖² / (4α)`. -/
theorem one_step_rate_short {f h : E → ℝ} {f' : E → E} {D : Set E} {α : ℝ} {x p xs : E}
    (hα : 0 < α) (hα' : α ≤ 3 / 2)
    (hconv : ConvexOn ℝ univ f) (hf : ∀ x, HasGradAt f (f' x) x) (hL : GradLipschitz f' 1)
    (hxs : xs ∈ D) (hp : IsProxGradStep f' h D α x p) :
    f p + h p - (f xs + h xs) ≤ ‖x - xs‖ ^ 2 / (4 * α) := by
  have I := smooth_convex_interp one_pos hconv hf hL
  have hstep : x - p = α • (f' x + (α⁻¹ • (x - p) - f' x)) := by
    rw [add_sub_cancel, smul_smul, mul_inv_cancel₀ hα.ne', one_smul]
  have H01 := I p x
  have Hs1 := I p xs
  have Hs0 := I x xs
  have Ms1 := hp.2 xs hxs
  norm_num at H01 Hs1 Hs0
  have := cert_regime1 hα hα' hstep H01 Hs1 Hs0 Ms1
  rw [le_div_iff₀ (by positivity)]
  linarith

/-- Same statement with the genuine prox: `p = prox_{αh}(x - α ∇f(x))`. -/
theorem one_step_rate_short_prox {f h : E → ℝ} {f' : E → E} {D : Set E} {α : ℝ} {x p xs : E}
    (hα : 0 < α) (hα' : α ≤ 3 / 2)
    (hconv : ConvexOn ℝ univ f) (hf : ∀ x, HasGradAt f (f' x) x) (hL : GradLipschitz f' 1)
    (hh : ConvexOn ℝ D h) (hxs : xs ∈ D) (hp : IsProxWithin h D α (x - α • f' x) p) :
    f p + h p - (f xs + h xs) ≤ ‖x - xs‖ ^ 2 / (4 * α) :=
  one_step_rate_short hα hα' hconv hf hL hxs (isProxGradStep_of_prox hα.ne' hh hp)

end ProxExactRates
