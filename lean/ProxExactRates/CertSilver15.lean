import ProxExactRates.Silver7Lower

/-!
# Proximal gradient descent with the silver schedule `π^(4)` (15 steps): exact constant

**This whole file is written by `verify/silverE_to_lean.py` (certificate part computed from
`certificates/silverE_chain_k4.json`, the rest a fixed template kept in the same script).
Do not edit by hand; rerun the script.**

Statement (`L = 1`; Proposition "silver schedules with 15 and 31 steps" of the paper, `k = 4`):
for `f` convex with 1-Lipschitz gradient, `h` convex on `D`, and every comparison point `xs ∈ D`,
`F(x_15) - F(xs) ≤ ‖x₀ - xs‖² / (4(ρ^4 - 1))`, `ρ = 1 + √2`, and the constant is attained.

Proof: the potential chain `‖x₀ - u‖² ≥ Φ₁(x₁) ≥ Φ₂(x₃) ≥ … ≥ 4(ρ^4 - 1)(F(x_15) - F(u))`.
Each link `silver15_link j` is an identity
`Φ_j - Φ_{j+1} = Σ λ·(interpolation slack) + R_j(w) + (r² - 2)·(correction)`,
with `λ ≥ 0` (checked by `norm_num` at rational bounds `lo < r < hi` of `r = √2`, via
`SilverE.lin_nonneg`), and
`R_j` a quadratic form in kernel-free coordinates `w` that is proved positive semidefinite in
`silver15_psd j` (rounded `LDLᵀ` squares with rational weights plus a diagonally dominant remainder
written as weighted squares `‖w_p ± w_q‖²`).  All identities are polynomial identities in `r`
and the Gram entries, proved by `gram_expand; ring`.

Conventions: `x i`, `g i = ∇f(x i)`, `s i` (the prox subgradient at `x i`), `fv i = f(x i)`,
`hv i = h(x i)`; `xs, gs, fs, hs` refer to the comparison point.  No inequality with a subgradient
at `xs`, and no value `h(x₀)`, is used.
-/

set_option linter.style.longLine false
set_option linter.unusedVariables false
set_option linter.unusedTactic false
set_option linter.unreachableTactic false

open InnerProductSpace Set
open scoped RealInnerProductSpace

namespace ProxExactRates


namespace SilverE

/-! ### The silver schedule -/

/-- `v2Aux k t` is the 2-adic valuation of `t`, computed with fuel `k` (structural recursion, so
that concrete values are checked by `decide`). -/
def v2Aux : ℕ → ℕ → ℕ
  | 0, _ => 0
  | k + 1, t => if t ≠ 0 ∧ t % 2 = 0 then v2Aux k (t / 2) + 1 else 0

/-- The 2-adic valuation `ν₂(t)` of `t ≥ 1` (fuel `t` is enough, see `v2_spec`). -/
def v2 (t : ℕ) : ℕ := v2Aux t t

theorem v2Aux_spec : ∀ (k t : ℕ), 0 < t → t ≤ k →
    2 ^ v2Aux k t ∣ t ∧ ¬ 2 ^ (v2Aux k t + 1) ∣ t
  | 0, t, h0, ht => by omega
  | k + 1, t, h0, ht => by
    rw [v2Aux]
    split_ifs with hc
    · obtain ⟨m, rfl⟩ : ∃ m, t = 2 * m := ⟨t / 2, by omega⟩
      rw [show 2 * m / 2 = m by omega]
      obtain ⟨h1, h2⟩ := v2Aux_spec k m (by omega) (by omega)
      refine ⟨?_, fun hd => h2 ?_⟩
      · rw [pow_succ, mul_comm]
        exact mul_dvd_mul_left 2 h1
      · rw [pow_succ, mul_comm] at hd
        exact Nat.dvd_of_mul_dvd_mul_left two_pos hd
    · refine ⟨by simp, ?_⟩
      intro hd
      rw [zero_add, pow_one] at hd
      omega

/-- `v2 t` is the exponent of `2` in `t ≥ 1`: `2 ^ v2 t ∣ t` and `¬ 2 ^ (v2 t + 1) ∣ t`. -/
theorem v2_spec {t : ℕ} (ht : 0 < t) : 2 ^ v2 t ∣ t ∧ ¬ 2 ^ (v2 t + 1) ∣ t :=
  v2Aux_spec t t ht le_rfl

/-- **Silver stepsize** `π_t` (`t ≥ 1`, `L = 1`): `√2` if `t` is odd, otherwise `1 + ρ ^ (ν₂(t) - 1)`
with `ρ = 1 + √2`.  The first `2^K - 1` values form the silver schedule `π^(K)`:
`√2, 2, √2, 2 + √2, √2, 2, √2, 1 + ρ², …`. -/
noncomputable def silverStep (t : ℕ) : ℝ :=
  if v2 t = 0 then Real.sqrt 2 else 1 + (1 + Real.sqrt 2) ^ (v2 t - 1)

theorem silverStep_pos (t : ℕ) : 0 < silverStep t := by
  unfold silverStep
  split_ifs
  · exact Real.sqrt_pos.mpr two_pos
  · positivity

theorem silverStep_v0 {t : ℕ} (ht : v2 t = 0) : silverStep t = Real.sqrt 2 := by
  rw [silverStep, ht, if_pos rfl]

theorem silverStep_v1 {t : ℕ} (ht : v2 t = 1) : silverStep t = 2 := by
  rw [silverStep, ht, if_neg (by norm_num), show (1 : ℕ) - 1 = 0 from rfl, pow_zero]
  norm_num

theorem silverStep_v2 {t : ℕ} (ht : v2 t = 2) : silverStep t = 2 + Real.sqrt 2 := by
  rw [silverStep, ht, if_neg (by norm_num), show (2 : ℕ) - 1 = 1 from rfl, pow_one]
  ring

theorem silverStep_v3 {t : ℕ} (ht : v2 t = 3) : silverStep t = 4 + 2 * Real.sqrt 2 := by
  have h2 : Real.sqrt 2 ^ 2 = 2 := Real.sq_sqrt two_pos.le
  rw [silverStep, ht, if_neg (by norm_num), show (3 : ℕ) - 1 = 2 from rfl]
  linear_combination h2

theorem silverStep_v4 {t : ℕ} (ht : v2 t = 4) : silverStep t = 8 + 5 * Real.sqrt 2 := by
  have h2 : Real.sqrt 2 ^ 2 = 2 := Real.sq_sqrt two_pos.le
  rw [silverStep, ht, if_neg (by norm_num), show (4 : ℕ) - 1 = 3 from rfl]
  linear_combination (Real.sqrt 2 + 3) * h2

/-! Inverse stepsizes, in the form used by the certificates. -/

theorem silverStep_inv_0 {t : ℕ} (ht : v2 t = 0) :
    (silverStep t)⁻¹ = ((1/2 : ℝ) * Real.sqrt 2) := by
  have h2 : Real.sqrt 2 ^ 2 = 2 := Real.sq_sqrt two_pos.le
  rw [silverStep_v0 ht]
  apply inv_eq_of_mul_eq_one_right
  linear_combination ((1/2 : ℝ)) * h2

theorem silverStep_inv_1 {t : ℕ} (ht : v2 t = 1) :
    (silverStep t)⁻¹ = (1/2 : ℝ) := by
  have h2 : Real.sqrt 2 ^ 2 = 2 := Real.sq_sqrt two_pos.le
  rw [silverStep_v1 ht]
  apply inv_eq_of_mul_eq_one_right
  linear_combination (0 : ℝ) * h2

theorem silverStep_inv_2 {t : ℕ} (ht : v2 t = 2) :
    (silverStep t)⁻¹ = ((1 : ℝ) + (-1/2 : ℝ) * Real.sqrt 2) := by
  have h2 : Real.sqrt 2 ^ 2 = 2 := Real.sq_sqrt two_pos.le
  rw [silverStep_v2 ht]
  apply inv_eq_of_mul_eq_one_right
  linear_combination ((-1/2 : ℝ)) * h2

theorem silverStep_inv_3 {t : ℕ} (ht : v2 t = 3) :
    (silverStep t)⁻¹ = ((1/2 : ℝ) + (-1/4 : ℝ) * Real.sqrt 2) := by
  have h2 : Real.sqrt 2 ^ 2 = 2 := Real.sq_sqrt two_pos.le
  rw [silverStep_v3 ht]
  apply inv_eq_of_mul_eq_one_right
  linear_combination ((-1/2 : ℝ)) * h2

theorem silverStep_inv_4 {t : ℕ} (ht : v2 t = 4) :
    (silverStep t)⁻¹ = ((4/7 : ℝ) + (-5/14 : ℝ) * Real.sqrt 2) := by
  have h2 : Real.sqrt 2 ^ 2 = 2 := Real.sq_sqrt two_pos.le
  rw [silverStep_v4 ht]
  apply inv_eq_of_mul_eq_one_right
  linear_combination ((-25/14 : ℝ)) * h2

/-! ### Potentials and `√2` bounds -/

/-- Chain potential `θ·(F - F_u) + M[d, q, b]` with `M` symmetric, given by its upper triangle. -/
noncomputable def chainPot {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (θ m00 m01 m02 m11 m12 m22 Fgap : ℝ) (d q b : E) : ℝ :=
  θ * Fgap + m00 * ‖d‖ ^ 2 + 2 * m01 * ⟪d, q⟫ + 2 * m02 * ⟪d, b⟫ + m11 * ‖q‖ ^ 2
    + 2 * m12 * ⟪q, b⟫ + m22 * ‖b‖ ^ 2

/-- Rational bounds for a positive square root of `2`. -/
theorem sqrt_two_between {r lo hi : ℝ} (hr : 0 < r) (hr2 : r ^ 2 = 2) (hlo0 : 0 ≤ lo)
    (hlo : lo * lo < 2) (hhi0 : 0 ≤ hi) (hhi : 2 < hi * hi) : lo < r ∧ r < hi := by
  have h2 : r * r = 2 := by rw [← hr2]; ring
  constructor
  · by_contra hc
    rw [not_lt] at hc
    have h3 : r * r ≤ lo * lo := mul_le_mul hc hc hr.le hlo0
    linarith
  · by_contra hc
    rw [not_lt] at hc
    have h3 : hi * hi ≤ r * r := mul_le_mul hc hc hhi0 hr.le
    linarith

/-- A function `a + b r` that is nonnegative at both ends of an interval containing `r` is
nonnegative at `r` (used to check the sign of the certificate coefficients). -/
theorem lin_nonneg {a b lo hi r : ℝ} (hlo : lo < r) (hhi : r < hi)
    (h1 : 0 ≤ a + b * lo) (h2 : 0 ≤ a + b * hi) : 0 ≤ a + b * r := by
  rcases le_total 0 b with hb | hb
  · linarith [mul_le_mul_of_nonneg_left hlo.le hb]
  · linarith [mul_le_mul_of_nonpos_left hhi.le hb]

/-! ### Lower-bound instance for an arbitrary schedule -/

/-- For positive stepsizes `α 1, …, α n` with sum `S > 0` and `R > 0`: on `ℝ`, with `f = 0`,
`h = b|·|`, `b = R/(2S)` and `x₀ = R`, every proximal gradient step subtracts `α_t b`
(soft thresholding on the positive side) and `x_n = R/2`. -/
theorem seq_lower {α : ℕ → ℝ} {n : ℕ} {R S : ℝ} (hα : ∀ t, 0 < α t)
    (hS : ∑ t ∈ Finset.range n, α (t + 1) = S) (hSpos : 0 < S) (hR : 0 < R) :
    ∃ x : ℕ → ℝ, x 0 = R ∧ x n = R / 2 ∧
      ∀ i, i < n → IsProxWithin (fun y : ℝ => R / (2 * S) * |y|) univ (α (i + 1))
        (x i - α (i + 1) • (0 : ℝ)) (x (i + 1)) := by
  have hS0 : S ≠ 0 := hSpos.ne'
  have hb0 : 0 ≤ R / (2 * S) := by positivity
  have hbS : R / (2 * S) * S = R / 2 := by field_simp
  refine ⟨fun i => R - R / (2 * S) * ∑ t ∈ Finset.range i, α (t + 1), by simp, ?_, ?_⟩
  · show R - R / (2 * S) * ∑ t ∈ Finset.range n, α (t + 1) = R / 2
    rw [hS, hbS]
    ring
  · intro i hi
    have hle : ∑ t ∈ Finset.range (i + 1), α (t + 1) ≤ S := by
      rw [← hS]
      exact Finset.sum_le_sum_of_subset_of_nonneg (Finset.range_subset_range.mpr (by omega))
        (fun t _ _ => (hα (t + 1)).le)
    rw [Finset.sum_range_succ] at hle
    have hm := mul_le_mul_of_nonneg_left hle hb0
    have hz : α (i + 1) * (R / (2 * S)) ≤ R - R / (2 * S) * ∑ t ∈ Finset.range i, α (t + 1) := by
      nlinarith
    have key := Silver3.isProx_mul_abs hb0 (hα (i + 1)) hz
    have e : R - R / (2 * S) * ∑ t ∈ Finset.range (i + 1), α (t + 1)
        = R - R / (2 * S) * ∑ t ∈ Finset.range i, α (t + 1) - α (i + 1) * (R / (2 * S)) := by
      rw [Finset.sum_range_succ]
      ring
    show IsProxWithin (fun y : ℝ => R / (2 * S) * |y|) univ (α (i + 1))
      (R - R / (2 * S) * ∑ t ∈ Finset.range i, α (t + 1) - α (i + 1) • (0 : ℝ))
      (R - R / (2 * S) * ∑ t ∈ Finset.range (i + 1), α (t + 1))
    rw [smul_zero, sub_zero, e]
    exact key

end SilverE

/-- The 15 stepsizes of the silver schedule `π^(4)`, listed. -/
theorem silver15_steps :
    (List.range 15).map (fun i => SilverE.silverStep (i + 1)) = [Real.sqrt 2, 2, Real.sqrt 2, 2 + Real.sqrt 2, Real.sqrt 2, 2, Real.sqrt 2, 4 + 2 * Real.sqrt 2, Real.sqrt 2, 2, Real.sqrt 2, 2 + Real.sqrt 2, Real.sqrt 2, 2, Real.sqrt 2] := by
  simp only [List.range_succ, List.range_zero, List.nil_append, List.map_cons,
    List.map_nil, List.cons_append, Nat.reduceAdd]
  rw [SilverE.silverStep_v0 (by decide : SilverE.v2 1 = 0), SilverE.silverStep_v1 (by decide : SilverE.v2 2 = 1), SilverE.silverStep_v0 (by decide : SilverE.v2 3 = 0), SilverE.silverStep_v2 (by decide : SilverE.v2 4 = 2), SilverE.silverStep_v0 (by decide : SilverE.v2 5 = 0), SilverE.silverStep_v1 (by decide : SilverE.v2 6 = 1), SilverE.silverStep_v0 (by decide : SilverE.v2 7 = 0), SilverE.silverStep_v3 (by decide : SilverE.v2 8 = 3), SilverE.silverStep_v0 (by decide : SilverE.v2 9 = 0), SilverE.silverStep_v1 (by decide : SilverE.v2 10 = 1), SilverE.silverStep_v0 (by decide : SilverE.v2 11 = 0), SilverE.silverStep_v2 (by decide : SilverE.v2 12 = 2), SilverE.silverStep_v0 (by decide : SilverE.v2 13 = 0), SilverE.silverStep_v1 (by decide : SilverE.v2 14 = 1), SilverE.silverStep_v0 (by decide : SilverE.v2 15 = 0)]

/-- Total length of the schedule: `∑ π_t = ρ^4 - 1`. -/
theorem silver15_sum_steps :
    ∑ t ∈ Finset.range 15, SilverE.silverStep (t + 1) = (1 + Real.sqrt 2) ^ 4 - 1 := by
  have h2 : Real.sqrt 2 ^ 2 = 2 := Real.sq_sqrt two_pos.le
  simp only [Finset.sum_range_succ, Finset.sum_range_zero, Nat.reduceAdd]
  rw [SilverE.silverStep_v0 (by decide : SilverE.v2 1 = 0), SilverE.silverStep_v1 (by decide : SilverE.v2 2 = 1), SilverE.silverStep_v0 (by decide : SilverE.v2 3 = 0), SilverE.silverStep_v2 (by decide : SilverE.v2 4 = 2), SilverE.silverStep_v0 (by decide : SilverE.v2 5 = 0), SilverE.silverStep_v1 (by decide : SilverE.v2 6 = 1), SilverE.silverStep_v0 (by decide : SilverE.v2 7 = 0), SilverE.silverStep_v3 (by decide : SilverE.v2 8 = 3), SilverE.silverStep_v0 (by decide : SilverE.v2 9 = 0), SilverE.silverStep_v1 (by decide : SilverE.v2 10 = 1), SilverE.silverStep_v0 (by decide : SilverE.v2 11 = 0), SilverE.silverStep_v2 (by decide : SilverE.v2 12 = 2), SilverE.silverStep_v0 (by decide : SilverE.v2 13 = 0), SilverE.silverStep_v1 (by decide : SilverE.v2 14 = 1), SilverE.silverStep_v0 (by decide : SilverE.v2 15 = 0)]
  linear_combination ((-8 : ℝ) + (-4 : ℝ) * Real.sqrt 2 + (-1 : ℝ) * Real.sqrt 2 ^ 2) * h2

/-- `4 (ρ^4 - 1)` in the form used by the certificate. -/
theorem silver15_const : 4 * ((1 + Real.sqrt 2) ^ 4 - 1) = ((64 : ℝ) + (48 : ℝ) * Real.sqrt 2) := by
  have h2 : Real.sqrt 2 ^ 2 = 2 := Real.sq_sqrt two_pos.le
  linear_combination ((32 : ℝ) + (16 : ℝ) * Real.sqrt 2 + (4 : ℝ) * Real.sqrt 2 ^ 2) * h2

section Certificate15

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Rational bounds for `r = √2`, tight enough to decide the sign of every coefficient below. -/
theorem silver15_bounds {r : ℝ} (hr : 0 < r) (hr2 : r ^ 2 = 2) :
    (1855077841/1311738121 : ℝ) < r ∧ r < (768398401/543339720 : ℝ) :=
  SilverE.sqrt_two_between hr hr2 (by norm_num) (by norm_num) (by norm_num) (by norm_num)

set_option maxHeartbeats 0 in
set_option maxRecDepth 100000 in
/-- **Link 0 of the chain** (`x_0 → x_1`, 1 step, 3 interpolation multipliers). -/
theorem silver15_link0 {x g s : ℕ → E} {xs gs : E} {fv hv : ℕ → ℝ} {fs hs r : ℝ}
    (hr : 0 < r) (hr2 : r ^ 2 = 2)
    (hF : ∀ i j : ℕ, fv j + ⟪g j, x i - x j⟫ + 1 / 2 * ‖g j - g i‖ ^ 2 ≤ fv i)
    (hFu : ∀ j : ℕ, fv j + ⟪g j, xs - x j⟫ + 1 / 2 * ‖g j - gs‖ ^ 2 ≤ fs)
    (hFu' : ∀ i : ℕ, fs + ⟪gs, x i - xs⟫ + 1 / 2 * ‖gs - g i‖ ^ 2 ≤ fv i)
    (hH : ∀ i j : ℕ, 1 ≤ i → i ≤ 15 → 1 ≤ j → j ≤ 15 → hv j + ⟪s j, x i - x j⟫ ≤ hv i)
    (hHu : ∀ j : ℕ, 1 ≤ j → j ≤ 15 → hv j + ⟪s j, xs - x j⟫ ≤ hs)
    (e1 : s 1 = ((1/2 : ℝ) * r) • (x 0 - x 1) - g 0) :
    SilverE.chainPot ((2 : ℝ) * r) (1 : ℝ) (0 : ℝ) (0 : ℝ) (2 : ℝ) (0 : ℝ) (-1 : ℝ) (fv 1 + hv 1 - (fs + hs)) (x 1 - xs) (g 1 + s 1) (g 1 - gs) ≤ ‖x 0 - xs‖ ^ 2 := by
  obtain ⟨hlo, hhi⟩ := silver15_bounds hr hr2
  have key : ‖x 0 - xs‖ ^ 2 - SilverE.chainPot ((2 : ℝ) * r) (1 : ℝ) (0 : ℝ) (0 : ℝ) (2 : ℝ) (0 : ℝ) (-1 : ℝ) (fv 1 + hv 1 - (fs + hs)) (x 1 - xs) (g 1 + s 1) (g 1 - gs)
      = ((2 : ℝ) * r) * (fs - (fv 0 + ⟪g 0, xs - x 0⟫ + 1 / 2 * ‖g 0 - gs‖ ^ 2))
      + ((2 : ℝ) * r) * (fv 0 - (fv 1 + ⟪g 1, x 0 - x 1⟫ + 1 / 2 * ‖g 1 - g 0‖ ^ 2))
      + ((2 : ℝ) * r) * (hs - (hv 1 + ⟪s 1, xs - x 1⟫))
      + ((-2 : ℝ) + (2 : ℝ) * r) * ‖g 0 + ((1/2 : ℝ) * r) • g 1 + ((-1 : ℝ) + (-1/2 : ℝ) * r) • gs‖ ^ 2
      + (r ^ 2 - 2) * (((-1/2 : ℝ)) * ⟪x 0, x 0⟫
          + ((1 : ℝ)) * ⟪x 0, xs⟫
          + ((1/2 : ℝ)) * ⟪x 1, x 1⟫
          + ((-1 : ℝ)) * ⟪x 1, xs⟫
          + ((-2 : ℝ)) * ⟪g 0, g 1⟫
          + ((2 : ℝ)) * ⟪g 0, gs⟫
          + ((1/2 : ℝ) + (-1/2 : ℝ) * r) * ⟪g 1, g 1⟫
          + ((1 : ℝ) + (1 : ℝ) * r) * ⟪g 1, gs⟫
          + ((-3/2 : ℝ) + (-1/2 : ℝ) * r) * ⟪gs, gs⟫) := by
    simp only [SilverE.chainPot, e1]
    gram_expand
    ring
  rw [show r ^ 2 - 2 = 0 by rw [hr2]; norm_num, zero_mul, add_zero] at key
  rw [← sub_nonneg, key]
  clear key
  refine (add_nonneg (add_nonneg (add_nonneg ?_ ?_) ?_) ?_)
  · exact (mul_nonneg (mul_nonneg (by norm_num) hr.le) (sub_nonneg.mpr (hFu 0)))
  · exact (mul_nonneg (mul_nonneg (by norm_num) hr.le) (sub_nonneg.mpr (hF 0 1)))
  · exact (mul_nonneg (mul_nonneg (by norm_num) hr.le) (sub_nonneg.mpr (hHu 1 (by norm_num) (by norm_num))))
  · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))

/-- Residual quadratic form of link 1 (`x_1 → x_3`) in the kernel-free coordinates `w`. -/
noncomputable def silver15_R1 (r : ℝ) (w0 w1 w2 w3 w4 w5 : E) : ℝ :=
  ((359327933098/361818977745 : ℝ) + (1849817/1853842 : ℝ) * r) * ⟪w0, w0⟫
  + ((-29642740438130926427/9466435266015264465 : ℝ) + (-12761738230314607139/12621913688020352620 : ℝ) * r) * ⟪w0, w1⟫
  + ((1380511/1324732 : ℝ) + (-391927/390345 : ℝ) * r) * ⟪w0, w2⟫
  + ((-4467787415330829064/585807719564752935 : ℝ) + (-3002560775602/7503717475115 : ℝ) * r) * ⟪w0, w3⟫
  + ((543116289580560253/278046648892356720 : ℝ) + (3274437/8095315 : ℝ) * r) * ⟪w0, w4⟫
  + (1618605/439952 : ℝ) * ⟪w0, w5⟫
  + ((-1474737655813978758890879/1029181375685913537370335 : ℝ) + (39867063957803235149/12621913688020352620 : ℝ) * r) * ⟪w1, w1⟫
  + ((1056085799793124065763/75501939805703097180 : ℝ) + (-822832420166344198217/75501939805703097180 : ℝ) * r) * ⟪w1, w2⟫
  + ((59415829555275582212/9466435266015264465 : ℝ) + (38520890751145750883/18932870532030528930 : ℝ) * r) * ⟪w1, w3⟫
  + ((-141424069059848154798402477059/48232848887395125749236619280 : ℝ) + (280770400342646221804292673/5359205431932791749915179920 : ℝ) * r) * ⟪w1, w4⟫
  + ((-19133045576302367/14168387339230896 : ℝ) + (-431049594463356895153/872739600526164988176 : ℝ) * r) * ⟪w1, w5⟫
  + ((-10380402953/628395820 : ℝ) + (513503404857609/41622802571012 : ℝ) * r) * ⟪w2, w2⟫
  + (-246282392791/315415377370 : ℝ) * ⟪w2, w3⟫
  + ((65320739518838655003101/20315521872058057549020 : ℝ) + (-9876955004433385/4722795779743632 : ℝ) * r) * ⟪w2, w4⟫
  + ((-414792267191652979/404677961476110252 : ℝ) + (-381320236309659552051/706503486140228799952 : ℝ) * r) * ⟪w2, w5⟫
  + ((69947429/8095315 : ℝ) + (-4820878/8095315 : ℝ) * r) * ⟪w3, w3⟫
  + ((-14108843922953/3561550024880 : ℝ) + (-3274437/8095315 : ℝ) * r) * ⟪w3, w4⟫
  + (-1043836175863/209502942640 : ℝ) * ⟪w3, w5⟫
  + ((-112220907588579904670501/7701864515669218911120 : ℝ) + (28571029870541640574637/2567288171889739637040 : ℝ) * r) * ⟪w4, w4⟫
  + ((29875256355298048979743357615938293/768110822080283768575630568241360 : ℝ) + (-113937298733517928000529/4364389892212557382968 : ℝ) * r) * ⟪w4, w5⟫
  + ((-200185703248091359406797758827/12580121997062336241404912760 : ℝ) + (113937298733517928000529/8728779784425114765936 : ℝ) * r) * ⟪w5, w5⟫

set_option maxHeartbeats 0 in
set_option maxRecDepth 100000 in
theorem silver15_psd1_c0 (w0 w1 w2 w3 w4 w5 : E) :
    ((30052997894043/12500000000000 : ℝ) * ‖w0 + (-47429045833117/50000000000000 : ℝ) • w1 + (-7857769482733/100000000000000 : ℝ) • w2 + (-85189098058873/50000000000000 : ℝ) • w3 + (52518819030887/100000000000000 : ℝ) • w4 + (38255845255567/50000000000000 : ℝ) • w5‖ ^ 2 + (5441140019429/6250000000000 : ℝ) * ‖w1 + (-102414688402689/100000000000000 : ℝ) • w2 + (79400460935187/100000000000000 : ℝ) • w3 + (-26563525943277/100000000000000 : ℝ) • w4 + (41379945151781/50000000000000 : ℝ) • w5‖ ^ 2 + (18637665591/50000000000000 : ℝ) * ‖w2 + (-583438770660323/50000000000000 : ℝ) • w3 + (-2351530400721101/100000000000000 : ℝ) • w4 + (-3140491060171183/100000000000000 : ℝ) • w5‖ ^ 2 + (10971407117571/50000000000000 : ℝ) * ‖w3 + (-15524312906481/100000000000000 : ℝ) • w4 + (-936309813303/3125000000000 : ℝ) • w5‖ ^ 2 + (4639966623497/20000000000000 : ℝ) * ‖w4 + (-31369849177487/100000000000000 : ℝ) • w5‖ ^ 2 + (1663053538561/12500000000000 : ℝ) * ‖w5‖ ^ 2)
      = ((30052997894043/12500000000000 : ℝ)) * ⟪w0, w0⟫
      + ((-1425385014539134125426422031/312500000000000000000000000 : ℝ)) * ⟪w0, w1⟫
      + ((-236149529716450202452059519/625000000000000000000000000 : ℝ)) * ⟪w0, w2⟫
      + ((-2560187784558732888229993539/312500000000000000000000000 : ℝ)) * ⟪w0, w3⟫
      + ((1578347957732872441170306141/625000000000000000000000000 : ℝ)) * ⟪w0, w4⟫
      + ((1149702836900389944121887381/312500000000000000000000000 : ℝ)) * ⟪w0, w5⟫
      + ((94810351281559733853685219870174838200627/31250000000000000000000000000000000000000 : ℝ)) * ⟪w1, w1⟫
      + ((-44524919096131679002446773514418174709277/31250000000000000000000000000000000000000 : ℝ)) * ⟪w1, w2⟫
      + ((143028715053000161241545612704447782231063/15625000000000000000000000000000000000000 : ℝ)) * ⟪w1, w3⟫
      + ((-89313124034629516627256675495747286271497/31250000000000000000000000000000000000000 : ℝ)) * ⟪w1, w4⟫
      + ((-32013900989099971077851346255375594196577/15625000000000000000000000000000000000000 : ℝ)) * ⟪w1, w5⟫
      + ((23208783546043090112965934517788450348409/25000000000000000000000000000000000000000 : ℝ)) * ⟪w2, w2⟫
      + ((-610015025178197107380091892003537102739/781250000000000000000000000000000000000 : ℝ)) * ⟪w2, w3⟫
      + ((16107220616591863814931511553659564300521/62500000000000000000000000000000000000000 : ℝ)) * ⟪w2, w4⟫
      + ((-11176782325350329010658034540587598557959/6250000000000000000000000000000000000000 : ℝ)) * ⟪w2, w5⟫
      + ((974779754499234301898519934911346441535029/125000000000000000000000000000000000000000 : ℝ)) * ⟪w3, w3⟫
      + ((-566682797813076437963991001193822624455263/125000000000000000000000000000000000000000 : ℝ)) * ⟪w3, w4⟫
      + ((-622805199481876821721878262861434335870181/125000000000000000000000000000000000000000 : ℝ)) * ⟪w3, w5⟫
      + ((291995436327793108857174009606510065813059/250000000000000000000000000000000000000000 : ℝ)) * ⟪w4, w4⟫
      + ((493706978918284257612241732153658892782957/250000000000000000000000000000000000000000 : ℝ)) * ⟪w4, w5⟫
      + ((509387658922896706677464572514597849184223/200000000000000000000000000000000000000000 : ℝ)) * ⟪w5, w5⟫ := by
  gram_expand
  ring

set_option maxHeartbeats 0 in
set_option maxRecDepth 100000 in
/-- The residual form of link 1 is positive semidefinite: 6 rounded `LDLᵀ` squares plus a
diagonally dominant remainder written as 21 weighted squares. -/
theorem silver15_psd1 {r : ℝ} (hr : 0 < r) (hr2 : r ^ 2 = 2) (w0 w1 w2 w3 w4 w5 : E) :
    0 ≤ silver15_R1 r w0 w1 w2 w3 w4 w5 := by
  obtain ⟨hlo, hhi⟩ := silver15_bounds hr hr2
  have key : silver15_R1 r w0 w1 w2 w3 w4 w5
      = ((30052997894043/12500000000000 : ℝ) * ‖w0 + (-47429045833117/50000000000000 : ℝ) • w1 + (-7857769482733/100000000000000 : ℝ) • w2 + (-85189098058873/50000000000000 : ℝ) • w3 + (52518819030887/100000000000000 : ℝ) • w4 + (38255845255567/50000000000000 : ℝ) • w5‖ ^ 2 + (5441140019429/6250000000000 : ℝ) * ‖w1 + (-102414688402689/100000000000000 : ℝ) • w2 + (79400460935187/100000000000000 : ℝ) • w3 + (-26563525943277/100000000000000 : ℝ) • w4 + (41379945151781/50000000000000 : ℝ) • w5‖ ^ 2 + (18637665591/50000000000000 : ℝ) * ‖w2 + (-583438770660323/50000000000000 : ℝ) • w3 + (-2351530400721101/100000000000000 : ℝ) • w4 + (-3140491060171183/100000000000000 : ℝ) • w5‖ ^ 2 + (10971407117571/50000000000000 : ℝ) * ‖w3 + (-15524312906481/100000000000000 : ℝ) • w4 + (-936309813303/3125000000000 : ℝ) • w5‖ ^ 2 + (4639966623497/20000000000000 : ℝ) * ‖w4 + (-31369849177487/100000000000000 : ℝ) • w5‖ ^ 2 + (1663053538561/12500000000000 : ℝ) * ‖w5‖ ^ 2)
      + ((2113679048427612611866694410000725320702009/197217401375318009687500000000000000000000000 : ℝ) + (-572936851372239773/75731482128122115720 : ℝ) * r) * ‖w0‖ ^ 2
      + ((-23536774918772008051091742034222343663797150066835195685852133529/2278135857638089861366626953125000000000000000000000000000000000 : ℝ) + (47239975869136237420799858447431/6466307474542318690583394732270 : ℝ) * r) * ‖w1‖ ^ 2
      + ((-3347757893729486032660377758356327356491899714765526676166241803139/148242443351724982145077237500000000000000000000000000000000000000 : ℝ) + (1082159111056724617358916797/67767974103645706123463880 : ℝ) * r) * ‖w2‖ ^ 2
      + ((872803642272047555380771957950874588209356507729831193264102894839/383168877027511803262407375000000000000000000000000000000000000000 : ℝ) + (-19748772958336178012875619/12261404064880377704397036 : ℝ) * r) * ‖w3‖ ^ 2
      + ((-326083902231829912566434013704242769041332174851032174058559213762079999515913536944567/9805678388919841268688887076356993633308030500000000000000000000000000000000000000000 : ℝ) + (66546878772878160501463867103761886278843/2830028811024902824584304117250326908720 : ℝ) * r) * ‖w4‖ ^ 2
      + ((-318996552106174669446513194610351475790565125010372177496974082582017081767/8647890363830576490747772154043000000000000000000000000000000000000000000 : ℝ) + (42072672451940707666604649529/1613017402703270232941611248 : ℝ) * r) * ‖w5‖ ^ 2
      + ((-845991716473405050653841181289124495033485683/1183304408251908058125000000000000000000000000 : ℝ) + (12761738230314607139/25243827376040705240 : ℝ) * r) * ‖w0 - w1‖ ^ 2
      + ((-293913553450083127398680427680977/413978750000000000000000000000000 : ℝ) + (391927/780690 : ℝ) * r) * ‖w0 - w2‖ ^ 2
      + ((-20718840087800843552997308195048669436257393/73225964945594116875000000000000000000000000 : ℝ) + (1501280387801/7503717475115 : ℝ) * r) * ‖w0 - w3‖ ^ 2
      + ((1242583493073376376689818842749908967232719/4344478888943073750000000000000000000000000 : ℝ) + (-3274437/16190630 : ℝ) * r) * ‖w0 - w4‖ ^ 2
      + (22293519537315357/17185625000000000000000000000000 : ℝ) * ‖w0 - w5‖ ^ 2
      + ((1818219950249253071827314353700867743302794576852491248926943/235943561892822178687500000000000000000000000000000000000000 : ℝ) + (-822832420166344198217/151003879611406194360 : ℝ) * r) * ‖w1 + w2‖ ^ 2
      + ((-85119947085877614046615045311845610063730708476790336615259/59165220412595402906250000000000000000000000000000000000000 : ℝ) + (38520890751145750883/37865741064061057860 : ℝ) * r) * ‖w1 + w3‖ ^ 2
      + ((-1395946786209896148586327209336223138936986849905262057302893691723/37681913193277441991591108812500000000000000000000000000000000000000 : ℝ) + (280770400342646221804292673/10718410863865583499830359840 : ℝ) * r) * ‖w1 + w4‖ ^ 2
      + ((9664469520226937783279651533172512121835290446013490187/27672631521935343750000000000000000000000000000000000000 : ℝ) + (-431049594463356895153/1745479201052329976352 : ℝ) * r) * ‖w1 + w5‖ ^ 2
      + (1765787946590385842705936478185438357/49283652714062500000000000000000000000000000000000 : ℝ) * ‖w2 - w3‖ ^ 2
      + ((-187765981359648972825690114004541993468540297849495933001548029/126972011700362859681375000000000000000000000000000000000000000 : ℝ) + (9876955004433385/9445591559487264 : ℝ) * r) * ‖w2 - w4‖ ^ 2
      + ((-482636454334289821358482954924967159316313554775924023917/1264618629612844537500000000000000000000000000000000000000 : ℝ) + (381320236309659552051/1413006972280457599904 : ℝ) * r) * ‖w2 - w5‖ ^ 2
      + ((3183295528513817465249924085574438472886860426211793/11129843827750000000000000000000000000000000000000000 : ℝ) + (-3274437/16190630 : ℝ) * r) * ‖w3 + w4‖ ^ 2
      + (879968759302096716523999199212806617723/654696695750000000000000000000000000000000000000000 : ℝ) * ‖w3 + w5‖ ^ 2
      + ((88619905192260194951899892459020899114327755247372712620681403137604118731/4800692638001773553597691051508500000000000000000000000000000000000000000 : ℝ) + (-113937298733517928000529/8728779784425114765936 : ℝ) * r) * ‖w4 + w5‖ ^ 2 := by
    rw [silver15_psd1_c0 w0 w1 w2 w3 w4 w5]
    simp only [silver15_R1]
    gram_expand
    ring
  rw [key]
  clear key
  refine (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg ?_ ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_)
  · exact (by positivity)
  · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
  · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
  · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
  · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
  · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
  · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
  · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
  · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
  · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
  · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
  · exact (mul_nonneg (by norm_num) (sq_nonneg _))
  · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
  · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
  · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
  · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
  · exact (mul_nonneg (by norm_num) (sq_nonneg _))
  · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
  · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
  · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
  · exact (mul_nonneg (by norm_num) (sq_nonneg _))
  · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))

set_option maxHeartbeats 0 in
set_option maxRecDepth 100000 in
/-- **Link 1 of the chain** (`x_1 → x_3`, 2 steps, 16 interpolation multipliers). -/
theorem silver15_link1 {x g s : ℕ → E} {xs gs : E} {fv hv : ℕ → ℝ} {fs hs r : ℝ}
    (hr : 0 < r) (hr2 : r ^ 2 = 2)
    (hF : ∀ i j : ℕ, fv j + ⟪g j, x i - x j⟫ + 1 / 2 * ‖g j - g i‖ ^ 2 ≤ fv i)
    (hFu : ∀ j : ℕ, fv j + ⟪g j, xs - x j⟫ + 1 / 2 * ‖g j - gs‖ ^ 2 ≤ fs)
    (hFu' : ∀ i : ℕ, fs + ⟪gs, x i - xs⟫ + 1 / 2 * ‖gs - g i‖ ^ 2 ≤ fv i)
    (hH : ∀ i j : ℕ, 1 ≤ i → i ≤ 15 → 1 ≤ j → j ≤ 15 → hv j + ⟪s j, x i - x j⟫ ≤ hv i)
    (hHu : ∀ j : ℕ, 1 ≤ j → j ≤ 15 → hv j + ⟪s j, xs - x j⟫ ≤ hs)
    (e2 : s 2 = (1/2 : ℝ) • (x 1 - x 2) - g 1)
    (e3 : s 3 = ((1/2 : ℝ) * r) • (x 2 - x 3) - g 2) :
    SilverE.chainPot ((11826274367227/771618316716 : ℝ) + (-35563251/9241115 : ℝ) * r) ((3808338987/628395820 : ℝ) + (-224976025/62839582 : ℝ) * r) (43007/834984 : ℝ) ((-4427915/6282962 : ℝ) + (9741413/18848886 : ℝ) * r) (7186441/543595 : ℝ) (-885583/554379 : ℝ) (238342/428905 : ℝ) (fv 3 + hv 3 - (fs + hs)) (x 3 - xs) (g 3 + s 3) (g 3 - gs) ≤ SilverE.chainPot ((2 : ℝ) * r) (1 : ℝ) (0 : ℝ) (0 : ℝ) (2 : ℝ) (0 : ℝ) (-1 : ℝ) (fv 1 + hv 1 - (fs + hs)) (x 1 - xs) (g 1 + s 1) (g 1 - gs) := by
  obtain ⟨hlo, hhi⟩ := silver15_bounds hr hr2
  have key : SilverE.chainPot ((2 : ℝ) * r) (1 : ℝ) (0 : ℝ) (0 : ℝ) (2 : ℝ) (0 : ℝ) (-1 : ℝ) (fv 1 + hv 1 - (fs + hs)) (x 1 - xs) (g 1 + s 1) (g 1 - gs) - SilverE.chainPot ((11826274367227/771618316716 : ℝ) + (-35563251/9241115 : ℝ) * r) ((3808338987/628395820 : ℝ) + (-224976025/62839582 : ℝ) * r) (43007/834984 : ℝ) ((-4427915/6282962 : ℝ) + (9741413/18848886 : ℝ) * r) (7186441/543595 : ℝ) (-885583/554379 : ℝ) (238342/428905 : ℝ) (fv 3 + hv 3 - (fs + hs)) (x 3 - xs) (g 3 + s 3) (g 3 - gs)
      = ((51300741/8095315 : ℝ) + (-12916193/8095315 : ℝ) * r) * (fs - (fv 1 + ⟪g 1, xs - x 1⟫ + 1 / 2 * ‖g 1 - gs‖ ^ 2))
      + ((14108843922953/3561550024880 : ℝ) + (3274437/8095315 : ℝ) * r) * (fv 1 - (fv 2 + ⟪g 2, x 1 - x 2⟫ + 1 / 2 * ‖g 2 - g 1‖ ^ 2))
      + (1618605/439952 : ℝ) * (fv 1 - (fv 3 + ⟪g 3, x 1 - x 3⟫ + 1 / 2 * ‖g 3 - g 1‖ ^ 2))
      + ((1018855686154328090030387/113374221445366336126620 : ℝ) + (-3743001978192/880114551485 : ℝ) * r) * (fs - (fv 2 + ⟪g 2, xs - x 2⟫ + 1 / 2 * ‖g 2 - gs‖ ^ 2))
      + ((-19133045576302367/14168387339230896 : ℝ) + (28571029870541640574637/2567288171889739637040 : ℝ) * r) * (fv 2 - (fv 3 + ⟪g 3, x 2 - x 3⟫ + 1 / 2 * ‖g 3 - g 2‖ ^ 2))
      + (2624/925653 : ℝ) * (fs - (fv 3 + ⟪g 3, xs - x 3⟫ + 1 / 2 * ‖g 3 - gs‖ ^ 2))
      + (620669/476195 : ℝ) * (fv 3 - (fv 1 + ⟪g 1, x 3 - x 1⟫ + 1 / 2 * ‖g 1 - g 3‖ ^ 2))
      + ((-1621081127179081602519949/113374221445366336126620 : ℝ) + (653665479535971390236461/43643898922125573829680 : ℝ) * r) * (fv 3 - (fv 2 + ⟪g 2, x 3 - x 2⟫ + 1 / 2 * ‖g 2 - g 3‖ ^ 2))
      + (350/926921 : ℝ) * (hs - (hv 1 + ⟪s 1, xs - x 1⟫))
      + ((-4982089294/361818977745 : ℝ) + (1849817/926921 : ℝ) * r) * (hv 1 - (hv 2 + ⟪s 2, x 1 - x 2⟫))
      + (783854/390345 : ℝ) * (hv 1 - (hv 3 + ⟪s 3, x 1 - x 3⟫))
      + ((5308816349633742349/1262191368802035262 : ℝ) + (795496620313/20425549245330 : ℝ) * r) * (hs - (hv 2 + ⟪s 2, xs - x 2⟫))
      + ((1848242/926921 : ℝ) + (-4025/926921 : ℝ) * r) * (hv 2 - (hv 1 + ⟪s 1, x 2 - x 1⟫))
      + ((43736360014642/10212774622665 : ℝ) + (41646595110973/20425549245330 : ℝ) * r) * (hv 2 - (hv 3 + ⟪s 3, x 2 - x 3⟫))
      + ((5842069467420423818418295/525357597556043290797876 : ℝ) + (-44450396376138824909/7550193980570309718 : ℝ) * r) * (hs - (hv 3 + ⟪s 3, xs - x 3⟫))
      + (1380511/662366 : ℝ) * (hv 3 - (hv 2 + ⟪s 2, x 3 - x 2⟫))
      + silver15_R1 r (x 1 - xs + ((-32 : ℝ) + (-23 : ℝ) * r) • gs + ((-32 : ℝ) + (-23 : ℝ) * r) • s 1) (x 2 - xs + ((-30 : ℝ) + (-23 : ℝ) * r) • gs + ((-30 : ℝ) + (-23 : ℝ) * r) • s 1) (x 3 - xs + ((-30 : ℝ) + (-22 : ℝ) * r) • gs + ((-30 : ℝ) + (-22 : ℝ) * r) • s 1) (g 1 - gs) (g 2 - gs) (g 3 - gs)
      + (r ^ 2 - 2) * (((22720238579357/40851098490660 : ℝ)) * ⟪x 1, gs⟫
          + ((22720238579357/40851098490660 : ℝ)) * ⟪x 1, s 1⟫
          + ((-5075462140272991733/2220645288403032270 : ℝ)) * ⟪x 2, x 2⟫
          + ((567383407419257562389/75501939805703097180 : ℝ)) * ⟪x 2, x 3⟫
          + ((-44450396376138824909/15100387961140619436 : ℝ)) * ⟪x 2, xs⟫
          + ((-8888136568720690146401/75501939805703097180 : ℝ)) * ⟪x 2, gs⟫
          + ((-8888136568720690146401/75501939805703097180 : ℝ)) * ⟪x 2, s 1⟫
          + ((-14868923/2843420 : ℝ)) * ⟪x 3, x 3⟫
          + ((44450396376138824909/15100387961140619436 : ℝ)) * ⟪x 3, xs⟫
          + ((23024878671267890370455/85568865113130176804 : ℝ)) * ⟪x 3, gs⟫
          + ((23024878671267890370455/85568865113130176804 : ℝ)) * ⟪x 3, s 1⟫
          + ((-12999248236560010461493/85568865113130176804 : ℝ)) * ⟪xs, gs⟫
          + ((-12999248236560010461493/85568865113130176804 : ℝ)) * ⟪xs, s 1⟫
          + ((1243196606770156506511/33070251037791725790 : ℝ)) * ⟪g 1, gs⟫
          + ((1243196606770156506511/33070251037791725790 : ℝ)) * ⟪g 1, s 1⟫
          + ((-924121717726685570217982020012881467/26030673672724204826978762840444880 : ℝ)) * ⟪g 2, gs⟫
          + ((-924121717726685570217982020012881467/26030673672724204826978762840444880 : ℝ)) * ⟪g 2, s 1⟫
          + ((-344710340610235259052385/14836573208944804798992 : ℝ)) * ⟪g 3, gs⟫
          + ((-344710340610235259052385/14836573208944804798992 : ℝ)) * ⟪g 3, s 1⟫
          + ((-133901360641374437287677282479/59296977340689992858030895 : ℝ) + (-68989457692403087560971/42784432556565088402 : ℝ) * r) * ⟪gs, gs⟫
          + ((-269056406926979261436166238833/59296977340689992858030895 : ℝ) + (-68989457692403087560971/21392216278282544201 : ℝ) * r) * ⟪gs, s 1⟫
          + ((-731386179593408971922578/320883244174238163015 : ℝ) + (-68989457692403087560971/42784432556565088402 : ℝ) * r) * ⟪s 1, s 1⟫) := by
    simp only [SilverE.chainPot, silver15_R1, e2, e3]
    gram_expand
    ring
  rw [show r ^ 2 - 2 = 0 by rw [hr2]; norm_num, zero_mul, add_zero] at key
  rw [← sub_nonneg, key]
  clear key
  refine (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg ?_ ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_)
  · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sub_nonneg.mpr (hFu 1)))
  · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sub_nonneg.mpr (hF 1 2)))
  · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hF 1 3)))
  · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sub_nonneg.mpr (hFu 2)))
  · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sub_nonneg.mpr (hF 2 3)))
  · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hFu 3)))
  · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hF 3 1)))
  · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sub_nonneg.mpr (hF 3 2)))
  · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hHu 1 (by norm_num) (by norm_num))))
  · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sub_nonneg.mpr (hH 1 2 (by norm_num) (by norm_num) (by norm_num) (by norm_num))))
  · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hH 1 3 (by norm_num) (by norm_num) (by norm_num) (by norm_num))))
  · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sub_nonneg.mpr (hHu 2 (by norm_num) (by norm_num))))
  · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sub_nonneg.mpr (hH 2 1 (by norm_num) (by norm_num) (by norm_num) (by norm_num))))
  · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sub_nonneg.mpr (hH 2 3 (by norm_num) (by norm_num) (by norm_num) (by norm_num))))
  · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sub_nonneg.mpr (hHu 3 (by norm_num) (by norm_num))))
  · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hH 3 2 (by norm_num) (by norm_num) (by norm_num) (by norm_num))))
  · exact (silver15_psd1 hr hr2 _ _ _ _ _ _)

/-- Residual quadratic form of link 2 (`x_3 → x_7`) in the kernel-free coordinates `w`. -/
noncomputable def silver15_R2 (r : ℝ) (w0 w1 w2 w3 w4 w5 w6 w7 w8 w9 : E) : ℝ :=
  (((132151254744077096676745769171821998546476151300379/1804522250578908198666765695921290687492892303520 : ℝ) + (-407196663321371629239090180419510799639036806373002195499721/8184242750389393890619051175969328501301024422760994401680 : ℝ) * r) * ⟪w0, w0⟫
  + ((-1906612770937818115891946789511078551325055937268081116504537/16368485500778787781238102351938657002602048845521988803360 : ℝ) + (3870645812695973667996358118906312138074086915124627467325951/49105456502336363343714307055815971007806146536565966410080 : ℝ) * r) * ⟪w0, w1⟫
  + ((-1412376853853051478965568053417882354934685697/1941970615234984310415029446764512278779867360 : ℝ) + (1774993266039085737065791699543198688443273435/776788246093993724166011778705804911511946944 : ℝ) * r) * ⟪w0, w2⟫
  + ((6519431964645279033493261370437805057582862017/1941970615234984310415029446764512278779867360 : ℝ) + (-2126683169696801936258934920809021604813858591/431549025607774291203339877058780506395526080 : ℝ) * r) * ⟪w0, w3⟫
  + ((3777/103723 : ℝ) + (-3777/207446 : ℝ) * r) * ⟪w0, w4⟫
  + ((-3889902308141809524613611349594814663845423219939700688313184178094687/103010447774477664542023747491300868191895816161441761056606483718640 : ℝ) + (3239538364011688618132175190750050702510624603793851261251610299202437/206020895548955329084047494982601736383791632322883522113212967437280 : ℝ) * r) * ⟪w0, w5⟫
  + (164737768511/121110174810 : ℝ) * ⟪w0, w6⟫
  + ((-2180006984415383712706378525277990245023083546618935905461923/3358903242594756871614537435446044710144019967754197742740400 : ℝ) + (-6640168878227216280835622773493258233290520075957/4898872613861852458025113727725099845184279472480 : ℝ) * r) * ⟪w0, w7⟫
  + (1723079/407329 : ℝ) * ⟪w0, w8⟫
  + (826573/159900 : ℝ) * ⟪w0, w9⟫
  + ((4836896332025823163278251807765835773/98096073322093777244975867844328080 : ℝ) + (-29432996583506196618405932904542693843/1033746218429729647632414737968995360 : ℝ) * r) * ⟪w1, w1⟫
  + ((-13924238286263105597408951191999/5846277234276434320731007630560 : ℝ) + (-1849005390028901393933/179684361196270147620 : ℝ) * r) * ⟪w1, w2⟫
  + ((-127142014498216997578061975171/512454578197657034195930662560 : ℝ) + (702128490539361418757/242156937504034826460 : ℝ) * r) * ⟪w1, w3⟫
  + ((-3777/103723 : ℝ) + (2112720584/71958764757 : ℝ) * r) * ⟪w1, w4⟫
  + ((620168165895215826247526047807624349621/17240058969123983390493686680438355760 : ℝ) + (-1326924389392823775595982461/99505112853032876556844056 : ℝ) * r) * ⟪w1, w5⟫
  + ((-944675958617467929624605/81797456070696982666453 : ℝ) + (-12891457439817001844811/2635145162872620628786 : ℝ) * r) * ⟪w1, w6⟫
  + ((79238375211461664851051/97678330684691200137264 : ℝ) + (12891457439817001844811/2635145162872620628786 : ℝ) * r) * ⟪w1, w7⟫
  + ((1915218326577979473643641329445109273/257879749372370891515678747426161840 : ℝ) + (712847846511687354191/72065896935125696460 : ℝ) * r) * ⟪w2, w2⟫)
  + (((-8812234742100759338541106471335129444501307978617814979/1756248992308729540937337175735903498946048258595995664 : ℝ) + (-940672032736047944361475868664299063818649/51106876697175437713706415984997152973260 : ℝ) * r) * ⟪w2, w3⟫
  + ((-535759214544301381224251226579252407/15902080256039816568224186248985835 : ℝ) + (474126998347799058290992048322/18859699134272618136353291695 : ℝ) * r) * ⟪w2, w4⟫
  + (-146908/192197 : ℝ) * ⟪w2, w5⟫
  + ((8021993983013778826813199648986141967/615897198252584707612461185416636890 : ℝ) + (1285988756850236535786944770755256711561003/142428074787504971389504486511153530723170 : ℝ) * r) * ⟪w2, w6⟫
  + ((-1098543464033799321596645753270358357971099251863118937268730552788454377444737/11810399406094535726483495500954344471799805675988712024585703650223140379400 : ℝ) + (63319612694984095188798788636574310941683619547180134452942742878923/2027323918930285375006613594495948007104424063941428073551866738900 : ℝ) * r) * ⟪w2, w7⟫
  + ((10100606008523715330666579509750796068464171879/150472845308054213400413054993625863252523300 : ℝ) + (-28980618637503273598770485000085348259/719798253783676694496026137695284700 : ℝ) * r) * ⟪w2, w8⟫
  + (2732967/196382 : ℝ) * ⟪w2, w9⟫
  + ((50642471238386098267837561596095995198450946063/7608245136461946814176512400112091828798179410 : ℝ) + (487437895654507631110897315048088924213882/38330157522881578285279811988747864729945 : ℝ) * r) * ⟪w3, w3⟫
  + ((78493680636783565858651087516030227614887/5044473800901206651588644586089535564535 : ℝ) + (-11469858427701000562631083/489326386276656773395890 : ℝ) * r) * ⟪w3, w4⟫
  + (-1602806/859197 : ℝ) * ⟪w3, w5⟫
  + ((-134963960539556638366/40918873499116230915 : ℝ) + (-223597899937651261228/54049422701344272345 : ℝ) * r) * ⟪w3, w6⟫
  + ((-187028459288314499900271904026562421379239/38816388970041462068388275869677927353235 : ℝ) + (563542183734927338865602151556236165136495/15332063009152631314111924795499145891978 : ℝ) * r) * ⟪w3, w7⟫
  + ((44543894778899603271760197737768711/8246705937038938162785811926440100 : ℝ) + (-379870813922517749819489487894151119/11829307133099544169776908261276150 : ℝ) * r) * ⟪w3, w8⟫
  + ((11092761135345658401069/2098685405603837410100 : ℝ) + (-1167235141205711262763600901/60986748544144713218800950 : ℝ) * r) * ⟪w3, w9⟫
  + ((-250626179149445542294669847/11254506884363105788105470 : ℝ) + (380047681889608705751/17739221054663950035 : ℝ) * r) * ⟪w4, w4⟫
  + (88047269077/56517418024 : ℝ) * ⟪w4, w5⟫
  + (330637478902/641153336307 : ℝ) * ⟪w4, w6⟫
  + ((122309002919716206682640557178126402875798452102486609338539613/1208888610818778966943295696856037933231078035581852023634520 : ℝ) + (-299704210219764272414381415169420700769591965887/4112239433054557964497175998103496087845514100 : ℝ) * r) * ⟪w4, w7⟫)
  + (((-47788270063739037698334662789426278567/620591386935152524924612967056115550 : ℝ) + (588399905225819554256018104274033994089237323478971/8129897359148861095810916948250611765670581375700 : ℝ) * r) * ⟪w4, w8⟫
  + ((-675150694773425053704329/14285374591513768105350 : ℝ) + (4843732266373331229052196122/140269521651532840403242185 : ℝ) * r) * ⟪w4, w9⟫
  + ((105814252553548055379747085241/8330986021843190756844055080 : ℝ) + (86198655555573/10070745340240 : ℝ) * r) * ⟪w5, w5⟫
  + (-2254773/561397 : ℝ) * ⟪w5, w6⟫
  + ((2957411347275519117319/814191785901614997825 : ℝ) + (-122923623/18526192 : ℝ) * r) * ⟪w5, w7⟫
  + (-1723079/407329 : ℝ) * ⟪w5, w8⟫
  + (-147324149431/21781897800 : ℝ) * ⟪w5, w9⟫
  + ((676931373056303619/115708490509906939 : ℝ) + (12891457439817001844811/2635145162872620628786 : ℝ) * r) * ⟪w6, w6⟫
  + ((-4254311709964528469696/1317572581436310314393 : ℝ) + (-12891457439817001844811/1317572581436310314393 : ℝ) * r) * ⟪w6, w7⟫
  + (-14465/22774 : ℝ) * ⟪w6, w8⟫
  + (-497203/924173 : ℝ) * ⟪w6, w9⟫
  + ((7198907205131189060146605602447068355504679466871311679/83286769416976141252706246849360308293298136110533300 : ℝ) + (-258703294617966887572746027366399524772483764573273/7314197718185311429938196790143172766602102055900 : ℝ) * r) * ⟪w7, w7⟫
  + ((-5310724111687696708012630902128967267324101/70677710337272998309259302486437699977700 : ℝ) + (28980618637503273598770485000085348259/719798253783676694496026137695284700 : ℝ) * r) * ⟪w7, w8⟫
  + ((-7795091294296677346683351691163567022060405749/163388085975638378535692401268146338649566712 : ℝ) + (241130366142283642071249163308188308697/16555359837024563973408601166991548100 : ℝ) * r) * ⟪w7, w9⟫
  + ((-96460161927197805070269253539761/2342049303126008698393019026100 : ℝ) + (7188544082162983697965702736/154258099354044658276522725 : ℝ) * r) * ⟪w8, w8⟫
  + ((8874734731572571972042994189604470063419501/43699590922158420714431445028237243853700 : ℝ) + (-3144301807712096075243424448616750938756911/23559236779090999436419767495479233325900 : ℝ) * r) * ⟪w8, w9⟫
  + ((-51717578895001395729773409371434291/692316630513867009880783479961425 : ℝ) + (421844513827529678677611495161/7095872570286054280720045350 : ℝ) * r) * ⟪w9, w9⟫)

set_option maxHeartbeats 0 in
set_option maxRecDepth 100000 in
theorem silver15_psd2_c0 (w0 w1 w2 w3 w4 w5 w6 w7 w8 w9 : E) :
    ((287095830071177/100000000000000 : ℝ) * ‖w0 + (-3488707637131/4000000000000 : ℝ) • w1 + (10903353835623/25000000000000 : ℝ) • w2 + (-12581701242763/20000000000000 : ℝ) • w3 + (23218510993/12500000000000 : ℝ) • w4 + (-135187140075369/50000000000000 : ℝ) • w5 + (23689487626439/100000000000000 : ℝ) • w6 + (-357499712247/800000000000 : ℝ) • w7 + (73672087913783/100000000000000 : ℝ) • w8 + (45013820548719/50000000000000 : ℝ) • w9‖ ^ 2 + (171452045923163/25000000000000 : ℝ) * ‖w1 + (-336060144189/312500000000 : ℝ) • w2 + (1279400317331/25000000000000 : ℝ) • w3 + (21010887539/20000000000000 : ℝ) • w4 + (1628269901397/6250000000000 : ℝ) • w5 + (-125990853486751/100000000000000 : ℝ) • w6 + (400388373041/1000000000000 : ℝ) • w7 + (26898730532539/100000000000000 : ℝ) • w8 + (32870376379099/100000000000000 : ℝ) • w9‖ ^ 2 + (323458417802971/25000000000000 : ℝ) * ‖w2 + (-110977887703493/100000000000000 : ℝ) • w3 + (1447323025333/20000000000000 : ℝ) • w4 + (38062310565129/100000000000000 : ℝ) • w5 + (5113996967811/20000000000000 : ℝ) • w6 + (-161611723599483/100000000000000 : ℝ) • w7 + (11892186712929/25000000000000 : ℝ) • w8 + (15951179158761/25000000000000 : ℝ) • w9‖ ^ 2 + (377569930726861/50000000000000 : ℝ) * ‖w3 + (-5133100420131/5000000000000 : ℝ) • w4 + (-1463596083211/25000000000000 : ℝ) • w5 + (-217516525383/50000000000000 : ℝ) • w6 + (-3786153625111/50000000000000 : ℝ) • w7 + (-6324640537409/4000000000000 : ℝ) • w8 + (-578740607477/20000000000000 : ℝ) • w9‖ ^ 2 + (277795422139/100000000000000 : ℝ) * ‖w4 + (-337518164071167/50000000000000 : ℝ) • w5 + (-3364384598779/1250000000000 : ℝ) • w6 + (-77975503067959/10000000000000 : ℝ) • w7 + (-621631419884229/50000000000000 : ℝ) • w8 + (-1519267090529473/100000000000000 : ℝ) • w9‖ ^ 2 + (5304824677673/4000000000000 : ℝ) * ‖w5 + (14517340742367/25000000000000 : ℝ) • w6 + (423755476269/781250000000 : ℝ) • w7 + (-2860690617391/25000000000000 : ℝ) • w8 + (-31720833153113/100000000000000 : ℝ) • w9‖ ^ 2 + (20397977229821/50000000000000 : ℝ) * ‖w6 + (6047690380067/25000000000000 : ℝ) • w7 + (-15312923074873/50000000000000 : ℝ) • w8 + (-5450204487753/100000000000000 : ℝ) • w9‖ ^ 2 + (32253994623899/100000000000000 : ℝ) * ‖w7 + (-2523935678181/100000000000000 : ℝ) • w8 + (-142649237767/625000000000 : ℝ) • w9‖ ^ 2 + (37079885950651/100000000000000 : ℝ) * ‖w8 + (-52592548464211/100000000000000 : ℝ) • w9‖ ^ 2 + (6753103467607/50000000000000 : ℝ) * ‖w9‖ ^ 2)
      = (((287095830071177/100000000000000 : ℝ)) * ⟪w0, w0⟫
      + ((-1001593414957779007218073187/200000000000000000000000000 : ℝ)) * ⟪w0, w1⟫
      + ((3130307419997936768048138271/1250000000000000000000000000 : ℝ)) * ⟪w0, w2⟫
      + ((-3612153961998602727646142051/1000000000000000000000000000 : ℝ)) * ⟪w0, w3⟫
      + ((6665937686552083146948761/625000000000000000000000000 : ℝ)) * ⟪w0, w4⟫
      + ((-38811664194886540680414539313/2500000000000000000000000000 : ℝ)) * ⟪w0, w5⟫
      + ((6801153114073381310157048703/5000000000000000000000000000 : ℝ)) * ⟪w0, w6⟫
      + ((-102636676637759387028604719/40000000000000000000000000 : ℝ)) * ⟪w0, w7⟫
      + ((21150949232684257026329332591/5000000000000000000000000000 : ℝ)) * ⟪w0, w8⟫
      + ((12923280175109485446966172263/2500000000000000000000000000 : ℝ)) * ⟪w0, w9⟫
      + ((14467197535145754392399439101857396706497/1600000000000000000000000000000000000000 : ℝ)) * ⟪w1, w1⟫
      + ((-84672022473994264264488120246283981740501/5000000000000000000000000000000000000000 : ℝ)) * ⟪w1, w2⟫
      + ((15409503378820167554443389562632188095681/4000000000000000000000000000000000000000 : ℝ)) * ⟪w1, w3⟫
      + ((12768088836516809771701111359361955309/2500000000000000000000000000000000000000 : ℝ)) * ⟪w1, w4⟫
      + ((171136335642896143162393431464234138031003/10000000000000000000000000000000000000000 : ℝ)) * ⟪w1, w5⟫
      + ((-369349468376908026744053789039167618191093/20000000000000000000000000000000000000000 : ℝ)) * ⟪w1, w6⟫
      + ((1236756150873989506707781642730286221189/160000000000000000000000000000000000000 : ℝ)) * ⟪w1, w7⟫
      + ((-1017977062876645783840036421/20000000000000000000000000000000000000000 : ℝ)) * ⟪w1, w8⟫
      + ((-636279205225152138241097453/10000000000000000000000000000000000000000 : ℝ)) * ⟪w1, w9⟫)
      + (((1338474311037535460408361116285657780416633/62500000000000000000000000000000000000000 : ℝ)) * ⟪w2, w2⟫
      + ((-31047628726948979496210598448089566663709/1000000000000000000000000000000000000000 : ℝ)) * ⟪w2, w3⟫
      + ((29089860165213056677696764116813046518503/15625000000000000000000000000000000000000 : ℝ)) * ⟪w2, w4⟫
      + ((-47772597907358407318601759889969775117239/62500000000000000000000000000000000000000 : ℝ)) * ⟪w2, w5⟫
      + ((3224235215767593060474119286585031709605209/125000000000000000000000000000000000000000 : ℝ)) * ⟪w2, w6⟫
      + ((-48844654141665058048183620279140828095209/1000000000000000000000000000000000000000 : ℝ)) * ⟪w2, w7⟫
      + ((1273313389658836193282552992704302224297833/125000000000000000000000000000000000000000 : ℝ)) * ⟪w2, w8⟫
      + ((869786627593153700015148052142830182501969/62500000000000000000000000000000000000000 : ℝ)) * ⟪w2, w9⟫
      + ((24640509829773950201436852865091538397299493/1000000000000000000000000000000000000000000 : ℝ)) * ⟪w3, w3⟫
      + ((-439724342952224052411868942988576024512717/25000000000000000000000000000000000000000 : ℝ)) * ⟪w3, w4⟫
      + ((-466367433778297090955250247047468603024631/250000000000000000000000000000000000000000 : ℝ)) * ⟪w3, w5⟫
      + ((-4574406226749374611410401905852795024565853/500000000000000000000000000000000000000000 : ℝ)) * ⟪w3, w6⟫
      + ((23581129816281771677743849606494889778550121/500000000000000000000000000000000000000000 : ℝ)) * ⟪w3, w7⟫
      + ((-4001277802103515420181947105778791644611077/100000000000000000000000000000000000000000 : ℝ)) * ⟪w3, w8⟫
      + ((-5445320937209358384260498316488885575306433/250000000000000000000000000000000000000000 : ℝ)) * ⟪w3, w9⟫
      + ((1003667396190314181400702609082646554463759/125000000000000000000000000000000000000000 : ℝ)) * ⟪w4, w4⟫
      + ((194734809540511478424631475102154843499359/125000000000000000000000000000000000000000 : ℝ)) * ⟪w4, w5⟫
      + ((16115366840643383020209582671591070174877/31250000000000000000000000000000000000000 : ℝ)) * ⟪w4, w6⟫
      + ((-9472894923621709569959962425625672619223/5000000000000000000000000000000000000000 : ℝ)) * ⟪w4, w7⟫)
      + (((3168631992137703177726399893142418915893031/125000000000000000000000000000000000000000 : ℝ)) * ⟪w4, w8⟫
      + ((196674653517995564411627684088892277058661/125000000000000000000000000000000000000000 : ℝ)) * ⟪w4, w9⟫
      + ((6201481327832919315205778989223622746321479/250000000000000000000000000000000000000000 : ℝ)) * ⟪w5, w5⟫
      + ((-200818048546745972528758158920651514322113/50000000000000000000000000000000000000000 : ℝ)) * ⟪w5, w6⟫
      + ((-1437789469671430046418063492489341268699601/250000000000000000000000000000000000000000 : ℝ)) * ⟪w5, w7⟫
      + ((-1057547461634137701583184017041170684761409/250000000000000000000000000000000000000000 : ℝ)) * ⟪w5, w8⟫
      + ((-338180242106806068925850473551398092272353/50000000000000000000000000000000000000000 : ℝ)) * ⟪w5, w9⟫
      + ((12768795572011081777251692545595076896270601/1000000000000000000000000000000000000000000 : ℝ)) * ⟪w6, w6⟫
      + ((-8532959009968707081967529990728432328336841/500000000000000000000000000000000000000000 : ℝ)) * ⟪w6, w7⟫
      + ((-317577061561325621666729348691624547810919/500000000000000000000000000000000000000000 : ℝ)) * ⟪w6, w8⟫
      + ((-134499438957802272729220684092876963619797/250000000000000000000000000000000000000000 : ℝ)) * ⟪w6, w9⟫
      + ((36414340768530955007263469978418836939889857/1000000000000000000000000000000000000000000 : ℝ)) * ⟪w7, w7⟫
      + ((-9100373988871546315755402819739166334575173/500000000000000000000000000000000000000000 : ℝ)) * ⟪w7, w8⟫
      + ((-3388862843323026881690101744756363909295129/125000000000000000000000000000000000000000 : ℝ)) * ⟪w7, w9⟫
      + ((12358570785017115149980663925978035073379203/500000000000000000000000000000000000000000 : ℝ)) * ⟪w8, w8⟫
      + ((3584741812827795006543879859243910506706259/250000000000000000000000000000000000000000 : ℝ)) * ⟪w8, w9⟫
      + ((9371750660547961492314231202430526968694819/1000000000000000000000000000000000000000000 : ℝ)) * ⟪w9, w9⟫) := by
  gram_expand
  ring

set_option maxHeartbeats 0 in
set_option maxRecDepth 100000 in
/-- The residual form of link 2 is positive semidefinite: 10 rounded `LDLᵀ` squares plus a
diagonally dominant remainder written as 55 weighted squares. -/
theorem silver15_psd2 {r : ℝ} (hr : 0 < r) (hr2 : r ^ 2 = 2) (w0 w1 w2 w3 w4 w5 w6 w7 w8 w9 : E) :
    0 ≤ silver15_R2 r w0 w1 w2 w3 w4 w5 w6 w7 w8 w9 := by
  obtain ⟨hlo, hhi⟩ := silver15_bounds hr hr2
  have key : silver15_R2 r w0 w1 w2 w3 w4 w5 w6 w7 w8 w9
      = (((287095830071177/100000000000000 : ℝ) * ‖w0 + (-3488707637131/4000000000000 : ℝ) • w1 + (10903353835623/25000000000000 : ℝ) • w2 + (-12581701242763/20000000000000 : ℝ) • w3 + (23218510993/12500000000000 : ℝ) • w4 + (-135187140075369/50000000000000 : ℝ) • w5 + (23689487626439/100000000000000 : ℝ) • w6 + (-357499712247/800000000000 : ℝ) • w7 + (73672087913783/100000000000000 : ℝ) • w8 + (45013820548719/50000000000000 : ℝ) • w9‖ ^ 2 + (171452045923163/25000000000000 : ℝ) * ‖w1 + (-336060144189/312500000000 : ℝ) • w2 + (1279400317331/25000000000000 : ℝ) • w3 + (21010887539/20000000000000 : ℝ) • w4 + (1628269901397/6250000000000 : ℝ) • w5 + (-125990853486751/100000000000000 : ℝ) • w6 + (400388373041/1000000000000 : ℝ) • w7 + (26898730532539/100000000000000 : ℝ) • w8 + (32870376379099/100000000000000 : ℝ) • w9‖ ^ 2 + (323458417802971/25000000000000 : ℝ) * ‖w2 + (-110977887703493/100000000000000 : ℝ) • w3 + (1447323025333/20000000000000 : ℝ) • w4 + (38062310565129/100000000000000 : ℝ) • w5 + (5113996967811/20000000000000 : ℝ) • w6 + (-161611723599483/100000000000000 : ℝ) • w7 + (11892186712929/25000000000000 : ℝ) • w8 + (15951179158761/25000000000000 : ℝ) • w9‖ ^ 2 + (377569930726861/50000000000000 : ℝ) * ‖w3 + (-5133100420131/5000000000000 : ℝ) • w4 + (-1463596083211/25000000000000 : ℝ) • w5 + (-217516525383/50000000000000 : ℝ) • w6 + (-3786153625111/50000000000000 : ℝ) • w7 + (-6324640537409/4000000000000 : ℝ) • w8 + (-578740607477/20000000000000 : ℝ) • w9‖ ^ 2 + (277795422139/100000000000000 : ℝ) * ‖w4 + (-337518164071167/50000000000000 : ℝ) • w5 + (-3364384598779/1250000000000 : ℝ) • w6 + (-77975503067959/10000000000000 : ℝ) • w7 + (-621631419884229/50000000000000 : ℝ) • w8 + (-1519267090529473/100000000000000 : ℝ) • w9‖ ^ 2 + (5304824677673/4000000000000 : ℝ) * ‖w5 + (14517340742367/25000000000000 : ℝ) • w6 + (423755476269/781250000000 : ℝ) • w7 + (-2860690617391/25000000000000 : ℝ) • w8 + (-31720833153113/100000000000000 : ℝ) • w9‖ ^ 2 + (20397977229821/50000000000000 : ℝ) * ‖w6 + (6047690380067/25000000000000 : ℝ) • w7 + (-15312923074873/50000000000000 : ℝ) • w8 + (-5450204487753/100000000000000 : ℝ) • w9‖ ^ 2 + (32253994623899/100000000000000 : ℝ) * ‖w7 + (-2523935678181/100000000000000 : ℝ) • w8 + (-142649237767/625000000000 : ℝ) • w9‖ ^ 2 + (37079885950651/100000000000000 : ℝ) * ‖w8 + (-52592548464211/100000000000000 : ℝ) • w9‖ ^ 2 + (6753103467607/50000000000000 : ℝ) * ‖w9‖ ^ 2)
      + ((44011856934546818798102427685221742783626783968592072218063404222536027728025676824661632383130840001324963/392382940052804856886070007746979170744862449442550271086958554852446099896790000000000000000000000000000 : ℝ) + (-32680283696027166997099952407087660251857828127035764556216492333144513/412041791097910658168094989965203472767583264645767044226425934874560 : ℝ) * r) * ‖w0‖ ^ 2
      + ((39313639366435638177895563022722233045527771820364325054110855512693863708675147008392867267058911745423337523/408981404479273632726905667845736060578692902951514181952099299651160000000000000000000000000000000000000000 : ℝ) + (-222391478702850464621257553138883100123751021873433841924225637945984053/3271851235834189061815245342765888484629543223612113455616794397209280 : ℝ) * r) * ‖w1‖ ^ 2
      + ((-2489551563313603504107344739240857168727137314394041641922193011142073976135393040360411711275097964820995968493481509878352431083440361/23184483643031763964544277859270128786663151966148507042845167216835741765443788239337863928250000000000000000000000000000000000000000 : ℝ) + (2382632033864494730110886008746660465078253121350930683479065127780582896897403922002658469762507822849/31379648365765031238812588231660925968358706047375341024590450302685230244590267516036251874915811200 : ℝ) * r) * ‖w2‖ ^ 2
      + ((-1146128574795437465630708060341018339322367886214381808416721361954155707335390341224105739776174562219999557774994230265023/25033519868456333837168525367633654887074035901869720931404089013981558601211061000000000000000000000000000000000000000000 : ℝ) + (1018202902872558878384471221018466065903630524882482994466451092674753782944135039829/31451209894896364491921773700730260842809538922647635931658082415787919110862684800 : ℝ) * r) * ‖w3‖ ^ 2
      + ((-320132961171963598898687604538324475143456157165872605473724372492671076735906200263888107390141559625509567/3581256825818067775161441217520865735150150663571802523997099170750000000000000000000000000000000000000000 : ℝ) + (551411191884764400569792038095263993100444279908329547/8723596267417282491052282224953106745619124889039350 : ℝ) * r) * ‖w4‖ ^ 2
      + ((-3690225891216437876440828936995562505000711048307455463106110986467527649183678483407305917231483473890845507/405419977157804380995697238861531166697055863138141953263641371248250000000000000000000000000000000000000000 : ℝ) + (4292530071525910406686004320212962232854934181562999213/666926160502456365512455266492766140027748094888742720 : ℝ) * r) * ‖w5‖ ^ 2
      + ((-75788762541254884583164724460674813346713218071786412262729385426910230630159291373/2848561495750099427790089730223070614463400000000000000000000000000000000000000000 : ℝ) + (2679540421652353681946864846856243529664593/142428074787504971389504486511153530723170 : ℝ) * r) * ‖w6‖ ^ 2
      + ((-906730212912004309758028101577207573555263493344569484352198430449646791427531349169026710364581732289191990187865793666648644783616599227540017159106290261/10293938163274637615907729523702809258872810931802764355227998685981816807766604288238177086025050374024670261187000000000000000000000000000000000000000000 : ℝ) + (361782753043573740279260499137904234458254479727396257335887940208471442202117411350906456463223248440925761569/5808525534140967493716934362317276819266137889527532852431130679670585588938658781016780375763060686589435200 : ℝ) * r) * ‖w7‖ ^ 2
      + ((121641983679540503709850517960898809245146171850176868548878550138470250447565504043627279/2678497963307090701460582737917191339998710464500000000000000000000000000000000000000000 : ℝ) + (-379870813922517749819489487894151119/11829307133099544169776908261276150 : ℝ) * r) * ‖w8‖ ^ 2
      + ((-198844375693802623303099105299130302847077416166167076515311370347/18269281559976992278639000000000000000000000000000000000000000000 : ℝ) + (342927599/44557900 : ℝ) * r) * ‖w9‖ ^ 2
      + ((-2280799918107198160457489180833499732153403570327811566267459000073375563497206053073/40921213751946969453095255879846642506505122113804972008400000000000000000000000000 : ℝ) + (3870645812695973667996358118906312138074086915124627467325951/98210913004672726687428614111631942015612293073131932820160 : ℝ) * r) * ‖w0 + w1‖ ^ 2
      + ((-49027725585027150270998628900620455649963027729107311387286408026998341/30343290863046629850234835105695504355935427500000000000000000000000000 : ℝ) + (1774993266039085737065791699543198688443273435/1553576492187987448332023557411609823023893888 : ℝ) * r) * ‖w0 + w2‖ ^ 2
      + ((84588305103444948184462971843701276476371420155318687601373737459364721/24274632690437303880187868084556403484748342000000000000000000000000000 : ℝ) + (-2126683169696801936258934920809021604813858591/863098051215548582406679754117561012791052160 : ℝ) * r) * ‖w0 + w3‖ ^ 2
      + ((-1669213945337758279749033662797/129653750000000000000000000000000 : ℝ) + (3777/414892 : ℝ) * r) * ‖w0 - w4‖ ^ 2
      + ((71584360784582488738947876119513318193235756638395662213005892018988420579219901998159116113821/6438152985904854033876484218206304261993488510090110066037905232415000000000000000000000000000 : ℝ) + (-3239538364011688618132175190750050702510624603793851261251610299202437/412041791097910658168094989965203472767583264645767044226425934874560 : ℝ) * r) * ‖w0 - w5‖ ^ 2
      + (308164090699697401377143/121110174810000000000000000000000000000 : ℝ) * ‖w0 - w6‖ ^ 2
      + ((643865966477760462270111624745409857250292036187795525222209816763247729090808579869/671780648518951374322907487089208942028803993550839548548080000000000000000000000000 : ℝ) + (-6640168878227216280835622773493258233290520075957/9797745227723704916050227455450199690368558944960 : ℝ) * r) * ‖w0 + w7‖ ^ 2
      + (45730277700714959439/4073290000000000000000000000000000 : ℝ) * ‖w0 - w8‖ ^ 2)
      + ((67229698909448537/7995000000000000000000000000000 : ℝ) * ‖w0 - w9‖ ^ 2
      + ((2658718287115873432790819454678757534723352368787913922070787129983191/365392327142277145045687976910000000000000000000000000000000000000000 : ℝ) + (-1849005390028901393933/359368722392540295240 : ℝ) * r) * ‖w1 + w2‖ ^ 2
      + ((52532741326384548928772462930121190760484838740994549383270768777521/25622728909882851709796533128000000000000000000000000000000000000000 : ℝ) + (-702128490539361418757/484313875008069652920 : ℝ) * r) * ‖w1 - w3‖ ^ 2
      + ((-10766844478390033059950154373527100090515407/518615000000000000000000000000000000000000000 : ℝ) + (1056360292/71958764757 : ℝ) * r) * ‖w1 + w4‖ ^ 2
      + ((-40641014258860427066040746922018280287611884701585953206801626543317934704659/4310014742280995847623421670109588940000000000000000000000000000000000000000 : ℝ) + (1326924389392823775595982461/199010225706065753113688112 : ℝ) * r) * ‖w1 - w5‖ ^ 2
      + ((11318327741946060104857360301139970003999439524166951027634503129/3271898242827879306658120000000000000000000000000000000000000000 : ℝ) + (-12891457439817001844811/5270290325745241257572 : ℝ) * r) * ‖w1 + w6‖ ^ 2
      + ((-6757883515472595143476673080954834778466251431693240291580431/1953566613693824002745280000000000000000000000000000000000000 : ℝ) + (12891457439817001844811/5270290325745241257572 : ℝ) * r) * ‖w1 + w7‖ ^ 2
      + (1017977062876645783840036421/40000000000000000000000000000000000000000 : ℝ) * ‖w1 + w8‖ ^ 2
      + (636279205225152138241097453/20000000000000000000000000000000000000000 : ℝ) * ‖w1 + w9‖ ^ 2
      + ((2857195745198684331323204096274295472538024598215300424814302412445106364385330130258219384861/219531124038591192617167146966987937368256032324499458000000000000000000000000000000000000000 : ℝ) + (-940672032736047944361475868664299063818649/102213753394350875427412831969994305946520 : ℝ) * r) * ‖w2 + w3‖ ^ 2
      + ((1766765403647780557331727265411507565789018027629141135605447007972262481001/99388001600248853551401164056161468750000000000000000000000000000000000000 : ℝ) + (-237063499173899529145496024161/18859699134272618136353291695 : ℝ) * r) * ‖w2 - w4‖ ^ 2
      + (563811413302445572520868207984083/24024625000000000000000000000000000000000000000 : ℝ) * ‖w2 + w5‖ ^ 2
      + ((98304818802185614104706285958838703723877186985546491011795151835396240556001/15397429956314617690311529635415922250000000000000000000000000000000000000000 : ℝ) + (-1285988756850236535786944770755256711561003/284856149575009942779008973022307061446340 : ℝ) * r) * ‖w2 - w6‖ ^ 2
      + ((2608342948840926576546525106560403711950453859459912346063960431835355576537988418467866632588222614499774422088527/118103994060945357264834955009543444717998056759887120245857036502231403794000000000000000000000000000000000000000 : ℝ) + (-63319612694984095188798788636574310941683619547180134452942742878923/4054647837860570750013227188991896014208848127882856147103733477800 : ℝ) * r) * ‖w2 - w7‖ ^ 2
      + ((10709766623546562002775603747082124261010208466674804951032895673146977944680920279911/376182113270135533501032637484064658131308250000000000000000000000000000000000000000 : ℝ) + (-28980618637503273598770485000085348259/1439596507567353388992052275390569400 : ℝ) * r) * ‖w2 + w8‖ ^ 2
      + (645041812597612043361549949161921/12273875000000000000000000000000000000000000000 : ℝ) * ‖w2 + w9‖ ^ 2
      + ((836103988712116106664353504993334988098722885624573929060899406922134822976338319/50444738009012066515886445860895355645350000000000000000000000000000000000000000 : ℝ) + (-11469858427701000562631083/978652772553313546791780 : ℝ) * r) * ‖w3 + w4‖ ^ 2
      + (11525657478146512443881312953881307/429598500000000000000000000000000000000000000000 : ℝ) * ‖w3 + w5‖ ^ 2
      + ((23939513891229787587996258969020205555964350104608476714389099/8183774699823246183000000000000000000000000000000000000000000 : ℝ) + (-111798949968825630614/54049422701344272345 : ℝ) * r) * ‖w3 + w6‖ ^ 2)
      + (((201769707389198572186257239275207257679948569637210540950233394136891137561063798287/7763277794008292413677655173935585470647000000000000000000000000000000000000000000 : ℝ) + (-563542183734927338865602151556236165136495/30664126018305262628223849590998291783956 : ℝ) * r) * ‖w3 - w7‖ ^ 2
      + ((-374517508842391344377710950333163145545900407391304944566782581410976369877/16493411874077876325571623852880200000000000000000000000000000000000000000 : ℝ) + (379870813922517749819489487894151119/23658614266199088339553816522552300 : ℝ) * r) * ‖w3 - w8‖ ^ 2
      + ((-142012058635867049626169432230768749087746981309386500165891733/10493427028019187050500000000000000000000000000000000000000000 : ℝ) + (1167235141205711262763600901/121973497088289426437601900 : ℝ) * r) * ‖w3 - w9‖ ^ 2
      + (13823611894257062029174153696447380827/1766169313250000000000000000000000000000000000000000 : ℝ) * ‖w4 - w5‖ ^ 2
      + (2203029810647936262748950610950483359239/40072083519187500000000000000000000000000000000000000 : ℝ) * ‖w4 - w6‖ ^ 2
      + ((15574917234580758629514518899451618739746249873137950784606948535445646959578690851983590325711959449/302222152704694741735823924214009483307769508895463005908630000000000000000000000000000000000000000 : ℝ) + (-299704210219764272414381415169420700769591965887/8224478866109115928994351996206992175691028200 : ℝ) * r) * ‖w4 + w7‖ ^ 2
      + ((-158799189613104244764362863942536516949929493713508744811293018266574363514641/3102956934675762624623064835280577750000000000000000000000000000000000000000 : ℝ) + (588399905225819554256018104274033994089237323478971/16259794718297722191621833896501223531341162751400 : ℝ) * r) * ‖w4 + w8‖ ^ 2
      + ((1744068158896777589484920065529862051255877731840946530655558727/71426872957568840526750000000000000000000000000000000000000000 : ℝ) + (-2421866133186665614526098061/140269521651532840403242185 : ℝ) * r) * ‖w4 - w9‖ ^ 2
      + (2451260272755856423001814108728139/56139700000000000000000000000000000000000000000 : ℝ) * ‖w5 - w6‖ ^ 2
      + ((-76399568515247892875844811038363713034327283951682339847734713/16283835718032299956500000000000000000000000000000000000000000 : ℝ) + (122923623/37052384 : ℝ) * r) * ‖w5 - w7‖ ^ 2
      + (28324151823237522636986146820033439/203664500000000000000000000000000000000000000000 : ℝ) * ‖w5 - w8‖ ^ 2
      + (1467611186846035109218535043185942383/10890948900000000000000000000000000000000000000000 : ℝ) * ‖w5 - w9‖ ^ 2
      + ((9115636975072427912714965656103945284202989718017293099514452513/1317572581436310314393000000000000000000000000000000000000000000 : ℝ) + (-12891457439817001844811/2635145162872620628786 : ℝ) * r) * ‖w6 + w7‖ ^ 2
      + (1185146080952906448471274077065347/11387000000000000000000000000000000000000000000 : ℝ) * ‖w6 - w8‖ ^ 2
      + (51000205017932719833617900601347119/462086500000000000000000000000000000000000000000 : ℝ) * ‖w6 - w9‖ ^ 2
      + ((20121684590975315552874862846629620427593515177342675158626403426627597780389263579/706777103372729983092593024864376999777000000000000000000000000000000000000000000 : ℝ) + (-28980618637503273598770485000085348259/1439596507567353388992052275390569400 : ℝ) * r) * ‖w7 - w8‖ ^ 2
      + ((52585824772821952524127190356738221210361694538087589676037756328195431472011852231769/5105877686738699329240387539629573082798959750000000000000000000000000000000000000000 : ℝ) + (-241130366142283642071249163308188308697/33110719674049127946817202333983096200 : ℝ) * r) * ‖w7 - w9‖ ^ 2
      + ((-20620319321110117618344662318328026536346309796694684828575988590011008354209296917/218497954610792103572157225141186219268500000000000000000000000000000000000000000 : ℝ) + (3144301807712096075243424448616750938756911/47118473558181998872839534990958466651800 : ℝ) * r) * ‖w8 - w9‖ ^ 2) := by
    rw [silver15_psd2_c0 w0 w1 w2 w3 w4 w5 w6 w7 w8 w9]
    simp only [silver15_R2]
    gram_expand
    ring
  rw [key]
  clear key
  refine (add_nonneg (add_nonneg ?_ ?_) ?_)
  · refine (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg ?_ ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_)
    · exact (by positivity)
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (by norm_num) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (by norm_num) (sq_nonneg _))
  · refine (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg ?_ ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_)
    · exact (mul_nonneg (by norm_num) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (by norm_num) (sq_nonneg _))
    · exact (mul_nonneg (by norm_num) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (by norm_num) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (by norm_num) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (by norm_num) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
  · refine (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg ?_ ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_)
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (by norm_num) (sq_nonneg _))
    · exact (mul_nonneg (by norm_num) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (by norm_num) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (by norm_num) (sq_nonneg _))
    · exact (mul_nonneg (by norm_num) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (by norm_num) (sq_nonneg _))
    · exact (mul_nonneg (by norm_num) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))

set_option maxHeartbeats 0 in
set_option maxRecDepth 100000 in
/-- **Link 2 of the chain** (`x_3 → x_7`, 4 steps, 42 interpolation multipliers). -/
theorem silver15_link2 {x g s : ℕ → E} {xs gs : E} {fv hv : ℕ → ℝ} {fs hs r : ℝ}
    (hr : 0 < r) (hr2 : r ^ 2 = 2)
    (hF : ∀ i j : ℕ, fv j + ⟪g j, x i - x j⟫ + 1 / 2 * ‖g j - g i‖ ^ 2 ≤ fv i)
    (hFu : ∀ j : ℕ, fv j + ⟪g j, xs - x j⟫ + 1 / 2 * ‖g j - gs‖ ^ 2 ≤ fs)
    (hFu' : ∀ i : ℕ, fs + ⟪gs, x i - xs⟫ + 1 / 2 * ‖gs - g i‖ ^ 2 ≤ fv i)
    (hH : ∀ i j : ℕ, 1 ≤ i → i ≤ 15 → 1 ≤ j → j ≤ 15 → hv j + ⟪s j, x i - x j⟫ ≤ hv i)
    (hHu : ∀ j : ℕ, 1 ≤ j → j ≤ 15 → hv j + ⟪s j, xs - x j⟫ ≤ hs)
    (e4 : s 4 = ((1 : ℝ) + (-1/2 : ℝ) * r) • (x 3 - x 4) - g 3)
    (e5 : s 5 = ((1/2 : ℝ) * r) • (x 4 - x 5) - g 4)
    (e6 : s 6 = (1/2 : ℝ) • (x 5 - x 6) - g 5)
    (e7 : s 7 = ((1/2 : ℝ) * r) • (x 6 - x 7) - g 6) :
    SilverE.chainPot ((316350873738799/4758373470035 : ℝ) + (-289614587/11270345 : ℝ) * r) ((16244859347/518435870 : ℝ) + (-5568244831/259217935 : ℝ) * r) (287687/844406 : ℝ) ((234634673/22278950 : ℝ) + (-342927599/44557900 : ℝ) * r) (23083113/490015 : ℝ) (18048821/968650 : ℝ) (-17204190/989017 : ℝ) (fv 7 + hv 7 - (fs + hs)) (x 7 - xs) (g 7 + s 7) (g 7 - gs) ≤ SilverE.chainPot ((11826274367227/771618316716 : ℝ) + (-35563251/9241115 : ℝ) * r) ((3808338987/628395820 : ℝ) + (-224976025/62839582 : ℝ) * r) (43007/834984 : ℝ) ((-4427915/6282962 : ℝ) + (9741413/18848886 : ℝ) * r) (7186441/543595 : ℝ) (-885583/554379 : ℝ) (238342/428905 : ℝ) (fv 3 + hv 3 - (fs + hs)) (x 3 - xs) (g 3 + s 3) (g 3 - gs) := by
  obtain ⟨hlo, hhi⟩ := silver15_bounds hr hr2
  have key : SilverE.chainPot ((11826274367227/771618316716 : ℝ) + (-35563251/9241115 : ℝ) * r) ((3808338987/628395820 : ℝ) + (-224976025/62839582 : ℝ) * r) (43007/834984 : ℝ) ((-4427915/6282962 : ℝ) + (9741413/18848886 : ℝ) * r) (7186441/543595 : ℝ) (-885583/554379 : ℝ) (238342/428905 : ℝ) (fv 3 + hv 3 - (fs + hs)) (x 3 - xs) (g 3 + s 3) (g 3 - gs) - SilverE.chainPot ((316350873738799/4758373470035 : ℝ) + (-289614587/11270345 : ℝ) * r) ((16244859347/518435870 : ℝ) + (-5568244831/259217935 : ℝ) * r) (287687/844406 : ℝ) ((234634673/22278950 : ℝ) + (-342927599/44557900 : ℝ) * r) (23083113/490015 : ℝ) (18048821/968650 : ℝ) (-17204190/989017 : ℝ) (fv 7 + hv 7 - (fs + hs)) (x 7 - xs) (g 7 + s 7) (g 7 - gs)
      = (((-750216086895607201/105111390339686952 : ℝ) + (105576644266461/10070745340240 : ℝ) * r) * (fs - (fv 3 + ⟪g 3, xs - x 3⟫ + 1 / 2 * ‖g 3 - gs‖ ^ 2))
      + (2254773/561397 : ℝ) * (fv 3 - (fv 4 + ⟪g 4, x 3 - x 4⟫ + 1 / 2 * ‖g 4 - g 3‖ ^ 2))
      + ((-2957411347275519117319/814191785901614997825 : ℝ) + (122923623/18526192 : ℝ) * r) * (fv 3 - (fv 5 + ⟪g 5, x 3 - x 5⟫ + 1 / 2 * ‖g 5 - g 3‖ ^ 2))
      + (1723079/407329 : ℝ) * (fv 3 - (fv 6 + ⟪g 6, x 3 - x 6⟫ + 1 / 2 * ‖g 6 - g 3‖ ^ 2))
      + (826573/159900 : ℝ) * (fv 3 - (fv 7 + ⟪g 7, x 3 - x 7⟫ + 1 / 2 * ‖g 7 - g 3‖ ^ 2))
      + (1463995/446038 : ℝ) * (fs - (fv 4 + ⟪g 4, xs - x 4⟫ + 1 / 2 * ‖g 4 - gs‖ ^ 2))
      + ((676931373056303619/115708490509906939 : ℝ) + (12891457439817001844811/2635145162872620628786 : ℝ) * r) * (fv 4 - (fv 5 + ⟪g 5, x 4 - x 5⟫ + 1 / 2 * ‖g 5 - g 4‖ ^ 2))
      + ((151143831787893024593441577445250033847/2997415129593868416223878353995524680 : ℝ) + (-6750847084622639/208796575376240 : ℝ) * r) * (fs - (fv 5 + ⟪g 5, xs - x 5⟫ + 1 / 2 * ‖g 5 - gs‖ ^ 2))
      + ((-3453905835027600839857/1317572581436310314393 : ℝ) + (12891457439817001844811/2635145162872620628786 : ℝ) * r) * (fv 5 - (fv 4 + ⟪g 4, x 5 - x 4⟫ + 1 / 2 * ‖g 4 - g 5‖ ^ 2))
      + ((5310724111687696708012630902128967267324101/70677710337272998309259302486437699977700 : ℝ) + (-28980618637503273598770485000085348259/719798253783676694496026137695284700 : ℝ) * r) * (fv 5 - (fv 6 + ⟪g 6, x 5 - x 6⟫ + 1 / 2 * ‖g 6 - g 5‖ ^ 2))
      + (2732967/196382 : ℝ) * (fv 5 - (fv 7 + ⟪g 7, x 5 - x 7⟫ + 1 / 2 * ‖g 7 - g 5‖ ^ 2))
      + (1104820/321043 : ℝ) * (fs - (fv 6 + ⟪g 6, xs - x 6⟫ + 1 / 2 * ‖g 6 - gs‖ ^ 2))
      + (14465/22774 : ℝ) * (fv 6 - (fv 4 + ⟪g 4, x 6 - x 4⟫ + 1 / 2 * ‖g 4 - g 6‖ ^ 2))
      + ((11092761135345658401069/2098685405603837410100 : ℝ) + (7188544082162983697965702736/154258099354044658276522725 : ℝ) * r) * (fv 6 - (fv 7 + ⟪g 7, x 6 - x 7⟫ + 1 / 2 * ‖g 7 - g 6‖ ^ 2))
      + (1087938/949789 : ℝ) * (fs - (fv 7 + ⟪g 7, xs - x 7⟫ + 1 / 2 * ‖g 7 - gs‖ ^ 2))
      + (868711/544888 : ℝ) * (fv 7 - (fv 3 + ⟪g 3, x 7 - x 3⟫ + 1 / 2 * ‖g 3 - g 7‖ ^ 2))
      + (497203/924173 : ℝ) * (fv 7 - (fv 4 + ⟪g 4, x 7 - x 4⟫ + 1 / 2 * ‖g 4 - g 7‖ ^ 2))
      + ((56230071367663513545053819927896215100247/1663982299555339883855876824435501610632 : ℝ) + (-241130366142283642071249163308188308697/16555359837024563973408601166991548100 : ℝ) * r) * (fv 7 - (fv 5 + ⟪g 5, x 7 - x 5⟫ + 1 / 2 * ‖g 5 - g 7‖ ^ 2))
      + ((-883188289745555502547041878637523/11486264541915499545144514372950 : ℝ) + (6139270673885686081833573019246816623585101/70677710337272998309259302486437699977700 : ℝ) * r) * (fv 7 - (fv 6 + ⟪g 6, x 7 - x 6⟫ + 1 / 2 * ‖g 6 - g 7‖ ^ 2))
      + (37437/521446 : ℝ) * (hs - (hv 3 + ⟪s 3, xs - x 3⟫))
      + ((343728174588123260562075327449705628214384592685897449115229/8184242750389393890619051175969328501301024422760994401680 : ℝ) + (-412063285428019170441766998395984696258522053702479418342213/16368485500778787781238102351938657002602048845521988803360 : ℝ) * r) * (hv 3 - (hv 4 + ⟪s 4, x 3 - x 4⟫))
      + (573007/215730 : ℝ) * (hv 3 - (hv 5 + ⟪s 5, x 3 - x 5⟫)))
      + (((-2896744555445381614578772973189163747729540737/970985307617492155207514723382256139389933680 : ℝ) + (574720782150789629904293551482687153091533557/71924837601295715200556646176463417732587680 : ℝ) * r) * (hv 3 - (hv 6 + ⟪s 6, x 3 - x 6⟫))
      + ((-35570817396333264289567524167067846717050174513245943815303/4092121375194696945309525587984664250650512211380497200840 : ℝ) + (7121214383252951815072332172580716115731523683207/601507416859636066222255231973763562497630767840 : ℝ) * r) * (hs - (hv 4 + ⟪s 4, xs - x 4⟫))
      + ((28431186108740590038408020702/1126667544286531907211240195 : ℝ) + (-1326924389392823775595982461/99505112853032876556844056 : ℝ) * r) * (hv 4 - (hv 3 + ⟪s 3, x 4 - x 3⟫))
      + (4028528/706927 : ℝ) * (hv 4 - (hv 5 + ⟪s 5, x 4 - x 5⟫))
      + (4253887/844176 : ℝ) * (hv 4 - (hv 6 + ⟪s 6, x 4 - x 6⟫))
      + (2883299/864366 : ℝ) * (hs - (hv 5 + ⟪s 5, xs - x 5⟫))
      + (169009/586920 : ℝ) * (hv 5 - (hv 3 + ⟪s 3, x 5 - x 3⟫))
      + (146908/192197 : ℝ) * (hv 5 - (hv 4 + ⟪s 4, x 5 - x 4⟫))
      + ((3668672702652519279189758692469/557570603132436966257040443640 : ℝ) + (223597899937651261228/54049422701344272345 : ℝ) * r) * (hv 5 - (hv 6 + ⟪s 6, x 5 - x 6⟫))
      + (5084571/634442 : ℝ) * (hv 5 - (hv 7 + ⟪s 7, x 5 - x 7⟫))
      + ((21548646383012392854830218627210115414208747692834088068510309448349/399578423466419012710340844924823572580891992320336343420876691080 : ℝ) + (-1092311345218022814964901622359469103585650286038213/32424709353423006293280703778066943909015235853984 : ℝ) * r) * (hs - (hv 6 + ⟪s 6, xs - x 6⟫))
      + (187379/265821 : ℝ) * (hv 6 - (hv 3 + ⟪s 3, x 6 - x 3⟫))
      + (1602806/859197 : ℝ) * (hv 6 - (hv 4 + ⟪s 4, x 6 - x 4⟫))
      + ((28269737728297711/7186945376151090 : ℝ) + (223597899937651261228/54049422701344272345 : ℝ) * r) * (hv 6 - (hv 5 + ⟪s 5, x 6 - x 5⟫))
      + ((-2457877353803848663/217085806280400810 : ℝ) + (693968651419466392333093/21275060272898120582430 : ℝ) * r) * (hv 6 - (hv 7 + ⟪s 7, x 6 - x 7⟫))
      + (2036563/810435 : ℝ) * (hs - (hv 7 + ⟪s 7, xs - x 7⟫))
      + (39192/859577 : ℝ) * (hv 7 - (hv 3 + ⟪s 3, x 7 - x 3⟫))
      + (3777/103723 : ℝ) * (hv 7 - (hv 4 + ⟪s 4, x 7 - x 4⟫))
      + (15475/693759 : ℝ) * (hv 7 - (hv 5 + ⟪s 5, x 7 - x 5⟫))
      + ((-1071518429088602762448502453158504814/15902080256039816568224186248985835 : ℝ) + (28535522208539784380184233/489326386276656773395890 : ℝ) * r) * (hv 7 - (hv 6 + ⟪s 6, x 7 - x 6⟫))
      + silver15_R2 r (x 3 - xs + ((-30 : ℝ) + (-22 : ℝ) * r) • gs + ((-30 : ℝ) + (-22 : ℝ) * r) • s 3) (x 4 - xs + ((-28 : ℝ) + (-21 : ℝ) * r) • gs + ((-28 : ℝ) + (-21 : ℝ) * r) • s 3) (x 5 - xs + ((-28 : ℝ) + (-20 : ℝ) * r) • gs + ((-28 : ℝ) + (-20 : ℝ) * r) • s 3) (x 6 - xs + ((-26 : ℝ) + (-20 : ℝ) * r) • gs + ((-26 : ℝ) + (-20 : ℝ) * r) • s 3) (x 7 - xs + ((-26 : ℝ) + (-19 : ℝ) * r) • gs + ((-26 : ℝ) + (-19 : ℝ) * r) • s 3) (g 3 - gs) (g 4 - gs) (g 5 - gs) (g 6 - gs) (g 7 - gs))
      + (r ^ 2 - 2) * ((((412063285428019170441766998395984696258522053702479418342213/32736971001557575562476204703877314005204097691043977606720 : ℝ)) * ⟪x 3, x 3⟫
          + ((-630340939768111435311280964379101292297644604753881077499873/32736971001557575562476204703877314005204097691043977606720 : ℝ)) * ⟪x 3, x 4⟫
          + ((-7121214383252951815072332172580716115731523683207/1203014833719272132444510463947527124995261535680 : ℝ)) * ⟪x 3, xs⟫
          + ((-28829039984736188218672656937847537895024311773933043445221933/49105456502336363343714307055815971007806146536565966410080 : ℝ)) * ⟪x 3, gs⟫
          + ((-28829039984736188218672656937847537895024311773933043445221933/49105456502336363343714307055815971007806146536565966410080 : ℝ)) * ⟪x 3, s 3⟫
          + ((1326924389392823775595982461/199010225706065753113688112 : ℝ)) * ⟪x 4, x 4⟫
          + ((-111798949968825630614/54049422701344272345 : ℝ)) * ⟪x 4, x 5⟫
          + ((111798949968825630614/54049422701344272345 : ℝ)) * ⟪x 4, x 6⟫
          + ((7121214383252951815072332172580716115731523683207/1203014833719272132444510463947527124995261535680 : ℝ)) * ⟪x 4, xs⟫
          + ((19989949987045645841171445575379646792863560257700241040415332363273681/51122675559909204090863208480717007572336612868939272744012412456395 : ℝ)) * ⟪x 4, gs⟫
          + ((19989949987045645841171445575379646792863560257700241040415332363273681/51122675559909204090863208480717007572336612868939272744012412456395 : ℝ)) * ⟪x 4, s 3⟫
          + ((111798949968825630614/54049422701344272345 : ℝ)) * ⟪x 5, x 5⟫
          + ((-111798949968825630614/54049422701344272345 : ℝ)) * ⟪x 5, x 6⟫
          + ((1008796726251954968193786147971151789120884294700151691648220568933475225975201/2972524768635110273227535768231911197423188843442043755622970777575898418528 : ℝ)) * ⟪x 5, gs⟫
          + ((1008796726251954968193786147971151789120884294700151691648220568933475225975201/2972524768635110273227535768231911197423188843442043755622970777575898418528 : ℝ)) * ⟪x 5, s 3⟫
          + ((9643351585640311704047/2127506027289812058243 : ℝ)) * ⟪x 6, x 6⟫
          + ((-19286703171280623408094/2127506027289812058243 : ℝ)) * ⟪x 6, x 7⟫
          + ((-74360229326257681173316182041830619958925004434579204253517011961023179016736151/211049258573092829399155039544465695017046407884385106649230925207888787715488 : ℝ)) * ⟪x 6, gs⟫
          + ((-74360229326257681173316182041830619958925004434579204253517011961023179016736151/211049258573092829399155039544465695017046407884385106649230925207888787715488 : ℝ)) * ⟪x 6, s 3⟫)
          + (((9643351585640311704047/2127506027289812058243 : ℝ)) * ⟪x 7, x 7⟫
          + ((360960338479463247715685556038987/425497478281661539418988972165 : ℝ)) * ⟪x 7, gs⟫
          + ((360960338479463247715685556038987/425497478281661539418988972165 : ℝ)) * ⟪x 7, s 3⟫
          + ((-356559260264251376360437400827602631277320239045426502006423805450458345713058504949/557735393515020937635080873178889161879168867948657628241367288277772158216287648 : ℝ)) * ⟪xs, gs⟫
          + ((-356559260264251376360437400827602631277320239045426502006423805450458345713058504949/557735393515020937635080873178889161879168867948657628241367288277772158216287648 : ℝ)) * ⟪xs, s 3⟫
          + ((6787875822306739254632193350759856718559383106149671015396346857171917/103010447774477664542023747491300868191895816161441761056606483718640 : ℝ)) * ⟪g 3, gs⟫
          + ((6787875822306739254632193350759856718559383106149671015396346857171917/103010447774477664542023747491300868191895816161441761056606483718640 : ℝ)) * ⟪g 3, s 3⟫
          + ((-12891457439817001844811/2635145162872620628786 : ℝ)) * ⟪g 4, gs⟫
          + ((-12891457439817001844811/2635145162872620628786 : ℝ)) * ⟪g 4, s 3⟫
          + ((42642048458838329126056810188947856260209143942667002926574115995828711730797853541619729773510776701879547/889241508594759261132414936055921129710063975739058918008440091805049845214124124466745311659990919563600 : ℝ)) * ⟪g 5, gs⟫
          + ((42642048458838329126056810188947856260209143942667002926574115995828711730797853541619729773510776701879547/889241508594759261132414936055921129710063975739058918008440091805049845214124124466745311659990919563600 : ℝ)) * ⟪g 5, s 3⟫
          + ((-588399905225819554256018104274033994089237323478971/8129897359148861095810916948250611765670581375700 : ℝ)) * ⟪g 6, gs⟫
          + ((-588399905225819554256018104274033994089237323478971/8129897359148861095810916948250611765670581375700 : ℝ)) * ⟪g 6, s 3⟫
          + ((38338096565630575264866084872/140269521651532840403242185 : ℝ)) * ⟪g 7, gs⟫
          + ((38338096565630575264866084872/140269521651532840403242185 : ℝ)) * ⟪g 7, s 3⟫
          + ((-2878400791132321616986263460848107366837741451234792217865253768754890785755627704981089823811/352299088299615934169745245020055859228775600147783018943011637525550261237848594153607900 : ℝ) + (-473018720603345631049123473990376546141186785396058013490307635048545975430881107/84812252098013649100333524927014080142594943441797529095069959496415932443680 : ℝ) * r) * ⟪gs, gs⟫
          + ((-33885747267630045836670487401444708907937302975776590312453866328550898199115053617945189699681/2113794529797695605018471470120335155372653600886698113658069825153301567427091564921647400 : ℝ) + (-473018720603345631049123473990376546141186785396058013490307635048545975430881107/42406126049006824550166762463507040071297471720898764547534979748207966221840 : ℝ) * r) * ⟪gs, s 3⟫
          + ((-928232776868218851184082359643684090675968538029502534298931557244875837978840554567/118089251766097786072418300948556780448020568383385885071357841306248983337673320 : ℝ) + (-473018720603345631049123473990376546141186785396058013490307635048545975430881107/84812252098013649100333524927014080142594943441797529095069959496415932443680 : ℝ) * r) * ⟪s 3, s 3⟫)) := by
    simp only [SilverE.chainPot, silver15_R2, e4, e5, e6, e7]
    gram_expand
    ring
  rw [show r ^ 2 - 2 = 0 by rw [hr2]; norm_num, zero_mul, add_zero] at key
  rw [← sub_nonneg, key]
  clear key
  refine (add_nonneg ?_ ?_)
  · refine (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg ?_ ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_)
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sub_nonneg.mpr (hFu 3)))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hF 3 4)))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sub_nonneg.mpr (hF 3 5)))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hF 3 6)))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hF 3 7)))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hFu 4)))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sub_nonneg.mpr (hF 4 5)))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sub_nonneg.mpr (hFu 5)))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sub_nonneg.mpr (hF 5 4)))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sub_nonneg.mpr (hF 5 6)))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hF 5 7)))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hFu 6)))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hF 6 4)))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sub_nonneg.mpr (hF 6 7)))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hFu 7)))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hF 7 3)))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hF 7 4)))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sub_nonneg.mpr (hF 7 5)))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sub_nonneg.mpr (hF 7 6)))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hHu 3 (by norm_num) (by norm_num))))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sub_nonneg.mpr (hH 3 4 (by norm_num) (by norm_num) (by norm_num) (by norm_num))))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hH 3 5 (by norm_num) (by norm_num) (by norm_num) (by norm_num))))
  · refine (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg ?_ ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_)
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sub_nonneg.mpr (hH 3 6 (by norm_num) (by norm_num) (by norm_num) (by norm_num))))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sub_nonneg.mpr (hHu 4 (by norm_num) (by norm_num))))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sub_nonneg.mpr (hH 4 3 (by norm_num) (by norm_num) (by norm_num) (by norm_num))))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hH 4 5 (by norm_num) (by norm_num) (by norm_num) (by norm_num))))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hH 4 6 (by norm_num) (by norm_num) (by norm_num) (by norm_num))))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hHu 5 (by norm_num) (by norm_num))))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hH 5 3 (by norm_num) (by norm_num) (by norm_num) (by norm_num))))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hH 5 4 (by norm_num) (by norm_num) (by norm_num) (by norm_num))))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sub_nonneg.mpr (hH 5 6 (by norm_num) (by norm_num) (by norm_num) (by norm_num))))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hH 5 7 (by norm_num) (by norm_num) (by norm_num) (by norm_num))))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sub_nonneg.mpr (hHu 6 (by norm_num) (by norm_num))))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hH 6 3 (by norm_num) (by norm_num) (by norm_num) (by norm_num))))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hH 6 4 (by norm_num) (by norm_num) (by norm_num) (by norm_num))))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sub_nonneg.mpr (hH 6 5 (by norm_num) (by norm_num) (by norm_num) (by norm_num))))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sub_nonneg.mpr (hH 6 7 (by norm_num) (by norm_num) (by norm_num) (by norm_num))))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hHu 7 (by norm_num) (by norm_num))))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hH 7 3 (by norm_num) (by norm_num) (by norm_num) (by norm_num))))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hH 7 4 (by norm_num) (by norm_num) (by norm_num) (by norm_num))))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hH 7 5 (by norm_num) (by norm_num) (by norm_num) (by norm_num))))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sub_nonneg.mpr (hH 7 6 (by norm_num) (by norm_num) (by norm_num) (by norm_num))))
    · exact (silver15_psd2 hr hr2 _ _ _ _ _ _ _ _ _ _)

/-- Residual quadratic form of link 3 (`x_7 → x_15`) in the kernel-free coordinates `w`. -/
noncomputable def silver15_R3 (r : ℝ) (w0 w1 w2 w3 w4 w5 w6 w7 w8 w9 w10 w11 w12 w13 w14 w15 w16 w17 : E) : ℝ :=
  (((813120044559909394061911753395545234308041158419452535217/6659203168985707879804795157567796171350566834002511500 : ℝ) + (-3944043557760431531237306657009660641718698667403330178183/46614422182899955158633566102974573199453967838017580500 : ℝ) * r) * ⟪w0, w0⟫
  + ((-174955285053345748659405087476976733847815451/1321666756276939311295178130446506130983375 : ℝ) + (1780906797767298171454178633146144222189433664009721492012029/19734862249409423614129182414441469683327214803033261789125 : ℝ) * r) * ⟪w0, w1⟫
  + ((2127001/1303808 : ℝ) + (-761659/817939 : ℝ) * r) * ⟪w0, w2⟫
  + ((-2127001/1303808 : ℝ) + (1039144/745025 : ℝ) * r) * ⟪w0, w3⟫
  + ((5700691/744129 : ℝ) + (-5793671683427/1108789416450 : ℝ) * r) * ⟪w0, w4⟫
  + ((-5700691/744129 : ℝ) + (1965011665193/322466813892 : ℝ) * r) * ⟪w0, w5⟫
  + ((6606445/1660632 : ℝ) + (-980771/433348 : ℝ) * r) * ⟪w0, w6⟫
  + ((443043657040708354846820591696033062109610223/22395254316803427266458519117982534915331000 : ℝ) + (-1593061302161167148025013090903371616052492243337344735307885211244423/140632684165830326117219288020015154120542649700041230636767467232000 : ℝ) * r) * ⟪w0, w7⟫
  + ((-320443096120312565458074839485585709764/13485982636010523262503985902946911125 : ℝ) + (1593061302161167148025013090903371616052492243337344735307885211244423/140632684165830326117219288020015154120542649700041230636767467232000 : ℝ) * r) * ⟪w0, w8⟫
  + ((-20221186312066893076598280373664634405501217647733624817237/426777505174537254862102115365277129769859035409222394625 : ℝ) + (1777461335429674255829721296330168374118992330282477091459/142259168391512418287367371788425709923286345136407464875 : ℝ) * r) * ⟪w0, w9⟫
  + (177393405121/246898976845 : ℝ) * ⟪w0, w10⟫
  + (381218914001/477970145664 : ℝ) * ⟪w0, w11⟫
  + (46918196953/187127184225 : ℝ) * ⟪w0, w12⟫
  + ((-28368618587851011855418407900249141106917337/1239669785149673659249913380789549296010740 : ℝ) + (400/23 : ℝ) * r) * ⟪w0, w13⟫
  + (124393937891/179478224442 : ℝ) * ⟪w0, w14⟫
  + (261830531957/323435482428 : ℝ) * ⟪w0, w15⟫
  + ((91022722191326962233454667900443277064475236049534196427869592522503496623/2911166878574770665789497871658323697872293120115703494796404955436016000 : ℝ) + (-320443096120312565458074839485585709764/13485982636010523262503985902946911125 : ℝ) * r) * ⟪w0, w16⟫
  + (3297746/412819 : ℝ) * ⟪w0, w17⟫
  + ((3666096004540858751279829317763857789005664206110609247/88118000345746607105167421744753446501803341848804500 : ℝ) + (-2179705783415994097124843610598165525526846665295096861/88118000345746607105167421744753446501803341848804500 : ℝ) * r) * ⟪w1, w1⟫
  + ((-51837664722585417169311027950812101919/15383817532043288145283616690122291618 : ℝ) + (-2514633577055714025660662875168550045/315375615551961628290799298336103894 : ℝ) * r) * ⟪w1, w2⟫
  + ((-636656/588971 : ℝ) + (1529825333559/709418562044 : ℝ) * r) * ⟪w1, w3⟫
  + ((18494441787856417339650843778554451639/3711600549918110063410009402924231442 : ℝ) + (-433616208526795682560707610424809343982458863754288/1212375780898593205488915807090163854258655492214271 : ℝ) * r) * ⟪w1, w4⟫
  + ((-529464/994693 : ℝ) + (346714192772277343/544032230468628132 : ℝ) * r) * ⟪w1, w5⟫
  + ((487631/484750 : ℝ) + (-72139438627/275648790097 : ℝ) * r) * ⟪w1, w6⟫)
  + (((-487631/484750 : ℝ) + (69891914164/49053565365 : ℝ) * r) * ⟪w1, w7⟫
  + ((-2279738899/1657891340 : ℝ) * r) * ⟪w1, w8⟫
  + ((1359037376392768416755853088013460852777809709865428386/22029500086436651776291855436188361625450835462201125 : ℝ) + (-2694710176593491231/125235838243654210 : ℝ) * r) * ⟪w1, w9⟫
  + ((-210921230443646943681222062779257810374/28914261666040063546820778067298936965 : ℝ) + (-374979898636730999117382099523708972/106560261282221546444641416003842115 : ℝ) * r) * ⟪w1, w10⟫
  + ((32887448515808019543941766689965418556733368770042838877927187/20624124474047932593639790779467290620717763515761856726740940 : ℝ) + (374979898636730999117382099523708972/106560261282221546444641416003842115 : ℝ) * r) * ⟪w1, w11⟫
  + (-257887193972/454794003985 : ℝ) * ⟪w1, w12⟫
  + (-434909503855/885594077067 : ℝ) * ⟪w1, w13⟫
  + (-225556/337937 : ℝ) * ⟪w1, w14⟫
  + (-166679044927/83005439125 : ℝ) * ⟪w1, w15⟫
  + (-92311254981/33262620580 : ℝ) * ⟪w1, w16⟫
  + ((73056872621423727046672603256893370987415855675470169128955524134912265/25071812012813668918294309822299427314723419838413374791622464359938304 : ℝ) + (21193537253130183414022714107330413066197777417644533761220536835276063381/1898610791120584991764043837014755730691270753521934108071064231665666560 : ℝ) * r) * ⟪w2, w2⟫
  + ((-4269461877700199230533516760683153065701713673972545907784361574709293143021/312316428267118272006577430667656178631095300499635608107392085723706460640 : ℝ) + (-159357775932059162993478899947821005058924382317842271716987962195093377402148033952483/57125306701144711086385481955707238204802887250786682205621380607478344553369220576640 : ℝ) * r) * ⟪w2, w3⟫
  + ((88555750855522969345890805390892467960466143828049051353423456613820707150814107/21919616201499428802509630393978781241044792570266425519409206144432614233557760 : ℝ) + (-375886586428452650607355462382554686137971985305030479203908318952849673852040130823780769/43992405329377073384503161851405725785593790343529901338603859818630035854844981812072192 : ℝ) * r) * ⟪w2, w4⟫
  + ((473099951197/355006744136 : ℝ) + (-167811407534759/5390329851179856 : ℝ) * r) * ⟪w2, w5⟫
  + ((408260826197/1286583189912 : ℝ) + (-6053228453/77415468029 : ℝ) * r) * ⟪w2, w6⟫
  + ((63514915165/587797242264 : ℝ) + (-2680/73023 : ℝ) * r) * ⟪w2, w7⟫
  + ((459835/1127714 : ℝ) + (-225/17276 : ℝ) * r) * ⟪w2, w8⟫
  + ((609804855938695532909861917131662503/40148377807454339645864660100965883 : ℝ) + (116248518100999276513655384534077/26119821743419095584135070640358 : ℝ) * r) * ⟪w2, w10⟫
  + ((-760396360237788281988248588556970458436673572746214027172529035717045861526794134178685000376867423112216656541/44812846922430723503865994279799227889629643191935223760685809661499546331325517309831485113067029333529360000 : ℝ) + (-533259804170385879604134237419769293339820911894390482785963045819031331116593942985574150879687898294658660265887/50624728454062892721367383999471650829776995378212361242263984668367872109372811324014245413115568676324013920000 : ℝ) * r) * ⟪w2, w11⟫
  + ((-126108327023135670196360587254041534721804495580905529127240841387550514541830191465451834109075452580554913995403241518840213209501488321404269411367229081181840508530038079/34538926864867914615019982317662807534494964951417366344690887986590772970689705786963906194835781497602546965743820295777455248942121210063373994827659788832817599694160000 : ℝ) + (19811826024164410587921738493566418491438769511180001095845881188147699716270107631958261747009624793580000498219859686880898173675138091825191/3256918431106205226936411470365667185315775696411761416566748493885644656197289969914719109288966614110039449668991296206889015452382526560000 : ℝ) * r) * ⟪w2, w12⟫
  + (2584098288023/492637006664 : ℝ) * ⟪w2, w13⟫
  + (10692315005/69497779613 : ℝ) * ⟪w2, w14⟫
  + (-136117567/9642546126 : ℝ) * ⟪w2, w15⟫
  + (5377/754379 : ℝ) * ⟪w2, w16⟫)
  + ((23542/613417 : ℝ) * ⟪w2, w17⟫
  + ((3760750882248795226542252624632243987563597107/191313053410592485000691479059077047217665280 : ℝ) + (618450304881005808929476493848701955345832015123754747040756497848168223739/53211332433055151712393322700136507976722422920007062720912723774178209280 : ℝ) * r) * ⟪w3, w3⟫
  + ((-60751073771617358314357246942788810853628065624519036411016938176759043574510695037559319278885694834491881858976790685749/8378709037185836030488272284177401697839908083978803646915351012592896978337558000439393652262219014827441332481952608000 : ℝ) + (-71690156952775322579039792476086794316581417288556867450104912170827004195256140104635386900600660358156869901288582702545747181/1705075684519427580932504050437693107678240737828086349396270444865225854911734016065963968628973960110395887469034555773651200 : ℝ) * r) * ⟪w3, w4⟫
  + ((-15970257113119769980663404638923078627073985932136094740806075887795304129199082971385698559788848239420019/1391891085078053893093420280800568502435391308045618951670477043302114842820843161513103424498677158352000 : ℝ) + (2035141986603567458102012856354361775849672042479832547784002523830282939287268267579423667002167996011/130233144068955312334780141927136626508073289759439155213483241694637265951399322023050205963068464000 : ℝ) * r) * ⟪w3, w5⟫
  + ((-43625373497/1560842564108 : ℝ) + (-224516168579/387959955518 : ℝ) * r) * ⟪w3, w6⟫
  + ((-70851148708/178274316419 : ℝ) + (552249786423/1088459102606 : ℝ) * r) * ⟪w3, w7⟫
  + ((-459835/1127714 : ℝ) + (-244197845659/605987633500 : ℝ) * r) * ⟪w3, w8⟫
  + (-2401919/763918 : ℝ) * ⟪w3, w10⟫
  + ((167474707202876103673465300958136538004267902687/8060349132243647711714264986882078486058089280 : ℝ) + (12412837671675875178535858108468781046150436707/1339191373874147395004840353413539330523656960 : ℝ) * r) * ⟪w3, w11⟫
  + ((-91857580345162728700777846949848019252018682917869706075596349269122398384294895491335293882404594804503685448130328245638303349913427598799913737269894818590285356145183475965419/3110319759120980341317992931237957214811284260578903364599876915337964861166571340440788300073109227082608015140219114946286276458405410190017968601730680411662936886123229480000 : ℝ) + (-21100747258010330956644587809439459138961732464339487409521494927147326803091727878960763658390360547968008590576471998610256459334436271202296217959683363993/722549374723989352971064934364135159990899455782004194296064513260252843179581440057019715443231366945617390395365850348162474471043128836614733721691040000 : ℝ) * r) * ⟪w3, w12⟫
  + ((107773592888538595523761263734391100753816927743708322783921979422314970846935842965426546436216621171110722983395539008334843792513273409836702518/7323629268228172898636270561833736895813613582753602320275525614492258044189994934927284269893006135417894693295659744703993798326780406634481875 : ℝ) + (4405831905511871982668593022733950844531884188176568824571146680681354880264136518235676939584690191917161259835065287/221017795989589956787345379371580407793041824003566809229556891815401444330183500715344869286523327506155033744235000 : ℝ) * r) * ⟪w3, w13⟫
  + (-939460253797/729235543922 : ℝ) * ⟪w3, w14⟫
  + (-105034144765/187711925509 : ℝ) * ⟪w3, w15⟫
  + (-630170460778/649944335309 : ℝ) * ⟪w3, w16⟫
  + (1235/944029 : ℝ) * ⟪w3, w17⟫
  + ((2667778261119737385707289799379724160840074916187847698534486354398048827882542020092252693566922308769238205216726393344016501857903027787991535081050950257309978668511390126397403053983/161141328922109637420560910109669949933450190526860402086229973735538490354874444322610496121735125069810485078040408767916085709411827074005782723688833147298255387406921831715034192000 : ℝ) + (301407298173308897832899531487034077089343682865968085755010789409999861298714809074795720694534862382925274725557935810512874822059664528614325956988484988981606495205289115296818401748811/12757506678682357656941736627391202779462385328243873821781149616351857364219803844003883714100484514798416487963448963945860246224985345288204921448200397692573166528019717919963789344000 : ℝ) * r) * ⟪w4, w4⟫
  + ((-7536941381022362482837292953768690409134218636664568029000829755678781926999545742978443069559213359096706850563252061403745548275254756434079352184955748203590852189/146287758882003310457525038397560942699901733097805011522022695507078110508907970675486237425602876590114290986422089021974582140172823361028230429242548019221127360 : ℝ) + (53455242163377704848872355473478032176623184837974033947637998951330367160070600100146408181116372762155826824304574015864041195705784853252725344420815345898221135493597970955573727135036830860048347/2630021963055310291487356841578511979751951218632983568637258453134396159232564310768227830886580838866737022942128216779721586594367039575959406473004862554980839003582735282604981547084211608096000 : ℝ) * r) * ⟪w4, w5⟫
  + ((53914806706158451680795497065029225701597990675630434510842715947508139388883052936194724358251147928366344500188051050504806906607850547162601891931921232133149897/3828778275431370399853198813324984172096215318637492863946704872005052388504772710853735847467545390119193519619844727610877687246990749430404841578168710697232000 : ℝ) + (-60113585762462469606055728222037271747123323278708095850482836128213824325530547769019601499568481361822979417306642346429622639895828426872465920256979621872871197/4473622268731469804598548686632420546491841421926918941887653635997297055884847063211824472055767984363204375462345694091013201148495007396421571338009688332025600 : ℝ) * r) * ⟪w4, w6⟫
  + ((-1791079906269/372929360296 : ℝ) + (22322201687637931/19206874127742936 : ℝ) * r) * ⟪w4, w7⟫
  + ((4049732/470559 : ℝ) + (-91895946855070871/15781845688001000 : ℝ) * r) * ⟪w4, w8⟫
  + ((-126778614478288534690336153898250982471592/128622948734519806462933731233045780180907 : ℝ) + (-116248518100999276513655384534077/26119821743419095584135070640358 : ℝ) * r) * ⟪w4, w10⟫
  + (-4429411130033/843626432781 : ℝ) * ⟪w4, w11⟫
  + ((566462387683548683790918440811966823781288085763853932316167663073022789132941358715419961556693667089417366309552619666419388055935936571162732244845304099146003270205047282381053947/8987768849923192912185817043650362025744222742918282978726654623542187232394987576603446632994268684619432616125186648944917955367212798846976288837392949207298181378523175183760000 : ℝ) + (77727005250016119363759014627874195773023919501160319922926792685535937484315301443130818153659899356022942193328049327402505925898514977434817647479753456211529048823617388790657743809629687093153878450970013408337/5627896984102592825707553835661460533909913382915354562975275060089531713497854061485479945284967269023446824365902862939996005252815475050896161116376167085918711282350593895468307442123488505955923410774843920000 : ℝ) * r) * ⟪w4, w12⟫
  + ((-5357372090442766044216834541120339621927529417432725770764315044321369736182642885138296520006056092770651223910689061788444082711199785715902992309180248487910919034533354104171643674368356222961842569801880655877679250526401748882028693671024290736712291059908992252987195716233553198842735858736886699/166817271111863587547129664355132908871810938586032118766240472258493344000243427502922093420404642068556828526390430944495471750861361863433036986427317088905355096993921866300204127539103884541369860004870373538386286112605138314407365793995958326479581044676233142482874388309017594526840280367700000 : ℝ) + (-45402171388764138627752397033397202089266522747155417809443948980527999223155455218862088696075338020520804497906760765704145124823938954914844142945295352725314639419400293522582742146985183803346998227432605450631772381499495405930322391145216766499610830575744272737528927710623347528695308953561565870174413/1040211386235528164932476892922874582397627838518963520891168566866640489946024194818294288419412381231746448364370938241641935914268198013485570833514109942568000582085224124824215397226388615234845834065188155572227650466442310675415269235696646452376644942027027609568000304016686827046263678031585158280000 : ℝ) * r) * ⟪w4, w13⟫)
  + (((-6389766551209290212322561557591182190687712047876886950527856290122973068404549323994919931852504105042452537716841757626119754634333351904318628551812543722933920574797826875483431494466201/159541068295306615644218719477500596208211564387282261550892017000080196173640185076874133570248304598675917763222508612702687311664422397910293943091025673417689701458840452391849135958400 : ℝ) + (16101546199931932546162961946530080893495310211296769674096716869802260107015590848248398064194110089496303110441018002426308927926385862400230111573011084150067146713406250760957421533399/523752309090439811395699801649514862621418399890294485977332399324969504607643579035060888161513362253779397683302135568396618786005850245958550284572312721274025716624319039858287344000 : ℝ) * r) * ⟪w4, w14⟫
  + ((8534502317923710275844311288104160152443224967190649839857612968173344646055987410617004606693264826725747769841033286056018708585609028804812252475504296562883/3854123295826089114805814959829728468652586602837844699377981617105255387185165411625629550984848808784369928377978685480192906765545681587339710306694240603125 : ℝ) + (29157237809453382388352034232161029324610685278703414450104060188475853836798614282830742647217568684503492218679627987846823271/8227318504394772378204890205661841615000955061997012004260077048256973009188548989976923985971685943487279357343194139813739400 : ℝ) * r) * ⟪w4, w15⟫
  + (5116457851873/649387555260 : ℝ) * ⟪w4, w16⟫
  + (2985259/565065 : ℝ) * ⟪w4, w17⟫
  + ((66899443098051370340137915474312409611052430432129247637248157614324419014989689490097763278413214124850539390790838757216965018104213757011454142995276642282314785987461/1346941734506800597851721945793439541362000623658024017528308061778665497367375829134225987629222626609783611536415189007943329585596818063564629153886493765491269648000 : ℝ) + (-136958884470741043827006332417716811764852037826680477657445936963625057654688956889042880832016636289752906460055741602607852344834148063975751192418029737575376317365453348911/10684214323417507778260761593485051247744536972783761227939389828118560224355599056890092295774124323970442890428628901618700360813496147498773161149924094316131755642272944000 : ℝ) * r) * ⟪w5, w5⟫
  + ((-8419716450073995014296869268292271312058462389436336459088492187667094841753088268335220383266139476812806614416771664452450410133911437765732368113025772892724249/365920534481785982270352334140616202927610321827825658325908857231252093073882706631709020387341167820249264112852293314792506240388393302206523320990482840528000 : ℝ) + (-5127011701544652323301461217900850950852887321557876189788149911117960498207007446516383798097435320585694581205263752178719617871811890434049203293529207/222612497880049460203126404100754694152320754313576004213939823081168777371665001795777910079667024353577844747858042433235129879048216310079432281376000 : ℝ) * r) * ⟪w5, w6⟫
  + ((-182432769377/26941065601 : ℝ) + (569228592214158857/180475871735479076 : ℝ) * r) * ⟪w5, w7⟫
  + ((-4049732/470559 : ℝ) + (902481686373620350/116278337895452301 : ℝ) * r) * ⟪w5, w8⟫
  + (38922471037/260830533546 : ℝ) * ⟪w5, w10⟫
  + (-2451693/919678 : ℝ) * ⟪w5, w11⟫
  + ((-509523233011435610261283423888502040214670628088308607444094163818718841216319736328115650357800397464050073/17688460977161613954278341046756587317266276325061665219828114111828175417417983016153713549212903383176000 : ℝ) + (28178022683857121469308587869040037542313019496580902853628623229576865254627687819334254928027792621/3026909603313450779715118293142966347863907385075252320204412943012912873464067122434381217118768000 : ℝ) * r) * ⟪w5, w12⟫
  + ((643007099576084434224094541406634559935474504028860891190765312863606569438063670205405774962879431661593199568516304340598660753832928654173086389794674761701486487/15932286851417126061047585820284258762237294177556773544748364450162100799469181214556365553346511650277791699865698337372318830415236931118910605328341159681371200 : ℝ) + (10844281932023494446751825653207579245809527138282483334160629613665773565570468302625513351714815211994655794760791907791123946147743778774049042696911798731438143/1125546987864496005457989295775146886155632848980033999514023931007383159620573124426686541231983833333262811077566511909641433313765596360356269688119456434221600 : ℝ) * r) * ⟪w5, w13⟫
  + ((337894703813078445075223642636233224781515819594920911739043672360152919025794289136601320000660073343251405655377967104662557482477347440714585625701843092696192005340494174471/86997233614721545323576037803964353373521087172430604512976472071502075402165758540620048175363836174271984859888787523350918442491950703596303442624768727378493052477793492000 : ℝ) + (-2640891528999851899449065642845968612319693793679847212507489015216730472513476496298421567141807838263478003114609309030888884261081831924796611942343224480049071228727342861092662737203399/64421534018124096801671075602890328102434463186506221775211885116971249066740160221312489243866143557214865915046162674912784110678719580252901685002394464716705163144791241902569343312000 : ℝ) * r) * ⟪w5, w14⟫
  + ((-16645634897005929230614515389117466554350999884101962235940040763/1109049380830506290252412475920208269492391299105262665980271240 : ℝ) + (2859533222855737242712301744251/129683602275771230025194987208 : ℝ) * r) * ⟪w5, w15⟫
  + (584283788355/417407335033 : ℝ) * ⟪w5, w16⟫
  + (678343/985381 : ℝ) * ⟪w5, w17⟫
  + ((5069709173152606874379605603771706400102382772405147565734028128696970586322479680976581271850744875325752009787284104068763134440085548898017951/1377296481969977052897066185557862020054917950337426329256767937885635662797897494540593664861694610175390929229292701521634221052135470412472000 : ℝ) + (4246962850631875348149785439174465104928909860227870064910523580679175004205970619633518246373811415783881976993405681432612988459457752260493832092652561483370388954827747/115388815992268809190977963229970920291644012026437849930776952864038462579967121266790790585656344585827574585759667723892903638200091895085578995245311213669186201888000 : ℝ) * r) * ⟪w6, w6⟫
  + ((-44386440394663575811500644250992106091453585123334940155426963784091976431045406803497396355245949412731561023838865943355078784739289883737580301241/1296697091845093995761529872379015934641304151883680140468661878160568263810964533160078123593988241587927052050794492628588186436164502683934138560 : ℝ) + (17663434372343759694060635663573704213905039015244645862115936444862545616494663796090904192011627927002680489631376965654785486075492581187106558871/3015574632197893013398906679951199848003032911357395675508515995722251776304568681767623543241833119971923376862312773554856247525963959730079392000 : ℝ) * r) * ⟪w6, w7⟫
  + ((144563376829222836175636849388976637618003993013516451639325075772774247955264105245711358385892679775992007269542608084702189172312279006646370892709/6483485459225469978807649361895079673206520759418400702343309390802841319054822665800390617969941207939635260253972463142940932180822513419670692800 : ℝ) + (-193578669880688577279675606296570154529570988992683227179493203399797756105573928505613531105552943387439784399686438543496650819917865123961730637/5509185927879908211588264742231448080219671801349705317027071751542542651191589978162374659446778440701563716917170806086536884208541881649888000 : ℝ) * r) * ⟪w6, w8⟫
  + (-46692760971/352941090295 : ℝ) * ⟪w6, w10⟫
  + (-178999214960/392689086483 : ℝ) * ⟪w6, w11⟫
  + (-129711/976474 : ℝ) * ⟪w6, w12⟫
  + (-25150853011/320998845996 : ℝ) * ⟪w6, w13⟫
  + ((614452359767118548022360257752634397343258900624713130639787879210877865460410023175674261851928044832367477118660343174602116756764380379832784805390381785565409/12120464203167911909076289650779777495784612802450332039503698150472368607287410197051503668178810862679835254446297388109726555668956595688197145538559270192000 : ℝ) + (73000895919241429477210002592122734170764716106419450971607117786177982385159590346848354400901023224186061979137036863509626774526257/7121169157804706763224738855703081573919051522265914420730615231505885628724661425870394528511185321155099966909940034360911840072000 : ℝ) * r) * ⟪w6, w14⟫)
  + (((3613425535812186318040667814298767097957388979083689832481664225396550249486786624092381352489842106362942550839401015596434224536188239251303660230987311097/207163697792276962781722390679058796566293302001913398395624364648737118256681250824020340840413933190470854635552924793737595326385564204367746926443782500 : ℝ) + (-3770866880140567742843365815175938220894637072342175507376952473094485049574380426795772684902188923228738877669372586559740401337779031171569213/48849470147344690148373038123913849014727403420963188057508606451379855284836890531550134119669415516267172514091770730218633746626435439965000 : ℝ) * r) * ⟪w6, w15⟫
  + ((-922208907267465543370356729723579330355225075817986111176664403673179599499267393196134444209992190508919950702405277139008281458602749342562530928710261248998148733325738238354360411520623812248297053395671927162862045189046004137902842207/12486456879759494276797724281749558942662953973052726885962079568439424321323163154301928774055851319245882909486843819513476925727663920433993706621337855260795217498169697332878035336314156993805381457581504490815220836478366546739920000 : ℝ) + (6866300594219745141561564052851931586064891183036838552944159809002401223065491975919176875187764395437390017099475011723959747293839410359433659978938402748804622765852212240988078641337018044150311998388661863589198434667082828420771967134588953/125811127154910638645264321169559701243277827026321377014281354785041312996126074491342282267908273614288529737218812897077285250387704846610570138084625063624094869790554282550367334691046769500261615094843942815104488677568721125316948092920000 : ℝ) * r) * ⟪w6, w16⟫
  + ((163017582026181469399741900989081671/25009486105967946008905602144216195 : ℝ) + (402852951852146055837888050435833549385361899101597844527723850837963/32577206659571011929539155163909188261433836690229731923700025385000 : ℝ) * r) * ⟪w6, w17⟫
  + ((1379623060853597476064224895378080873912367/27023892420454012325938989883842715979250 : ℝ) + (13035896728093206802309846852311977788879559662023154749349604825563/356995934138056548053144476521207464836366544822952264089843058000 : ℝ) * r) * ⟪w7, w7⟫
  + ((-2902309165609085409836730392034899067599779/36031856560605349767918653178456954639000 : ℝ) + (-117420296816708271154723737817692056156146169805343010054443558343321381123719782257/1561457356566791355123620533509095766830212572963450314760650493140063281353363000 : ℝ) * r) * ⟪w7, w8⟫
  + (3907872622/62195952813 : ℝ) * ⟪w7, w10⟫
  + (-182253/790726 : ℝ) * ⟪w7, w11⟫
  + (37223480638/142599283679 : ℝ) * ⟪w7, w12⟫
  + (-367750/726233 : ℝ) * ⟪w7, w13⟫
  + (-1149390221933/216988875130 : ℝ) * ⟪w7, w14⟫
  + ((19137515187328372440046798696443459916831117/332076921341437990966328707185723180334500 : ℝ) + (825882492740880467399060232950864232322579/36031856560605349767918653178456954639000 : ℝ) * r) * ⟪w7, w15⟫
  + ((-56985270844565541219071845417951425876786769516796603222566196347501521713551457990098404046183973282581569362440873810202522982170692349/537016622229920694006188617554593740429796929265119129280928197453265551539289625233161760910457860860378323841990612569599349360203750 : ℝ) + (-545497081480362078455232731263136147391890580153992352991895395068761291469015690372648519999305421485933/9316009821451270297381055401620030858987053826142289738352495209525096261854506342157714636302329452500 : ℝ) * r) * ⟪w7, w16⟫
  + ((895853665841689709609048915806850929740532417131534024014353777/16530259188867560836640423939526532509472902709829868814042500 : ℝ) + (1160852967807262516779991397431807487163462262029429287809877367642037/32577206659571011929539155163909188261433836690229731923700025385000 : ℝ) * r) * ⟪w7, w17⟫
  + ((48 : ℝ) + (14506382024404681642897062924238/289293977595953477629394243625 : ℝ) * r) * ⟪w8, w8⟫
  + (-28847771/1443846019 : ℝ) * ⟪w8, w10⟫
  + (-433562146736/561390125625 : ℝ) * ⟪w8, w11⟫
  + (-2413584017/19285319750 : ℝ) * ⟪w8, w12⟫
  + (-4043499550190/469848926469 : ℝ) * ⟪w8, w13⟫
  + (-3124867835729/421576480808 : ℝ) * ⟪w8, w14⟫
  + (-6488913444319/360288390840 : ℝ) * ⟪w8, w15⟫
  + ((6361395588692611979628560063182331189/51765975057042319333526176560013875 : ℝ) + (48 : ℝ) * r) * ⟪w8, w16⟫
  + ((-2579999710694921075065056117898019607197/29337673468432542678137550978567967500 : ℝ) + (-48 : ℝ) * r) * ⟪w8, w17⟫
  + ((53590272668329936798917573/911715127008801811919350 : ℝ) + (681626587/22540690 : ℝ) * r) * ⟪w9, w9⟫
  + (-779049/301855 : ℝ) * ⟪w9, w10⟫)
  + ((-2976998/733191 : ℝ) * ⟪w9, w11⟫
  + (-763625/251169 : ℝ) * ⟪w9, w12⟫
  + ((228246438149125237999625640849084569317/14993405802417407375937801681033723540 : ℝ) + (-400/23 : ℝ) * r) * ⟪w9, w13⟫
  + (-4323541/828333 : ℝ) * ⟪w9, w14⟫
  + (-6829349/779066 : ℝ) * ⟪w9, w15⟫
  + (-1426035/165604 : ℝ) * ⟪w9, w16⟫
  + (-3297746/412819 : ℝ) * ⟪w9, w17⟫
  + ((52145923787328313634933255181784106/11840029031357949604960157333760235 : ℝ) + (374979898636730999117382099523708972/106560261282221546444641416003842115 : ℝ) * r) * ⟪w10, w10⟫
  + ((-618639861590336471043806718060854195501657811315225803731/105051646723087890203285683570841131162915135969828005420 : ℝ) + (-374979898636730999117382099523708972/106560261282221546444641416003842115 : ℝ) * r) * ⟪w10, w11⟫
  + (-589292/979465 : ℝ) * ⟪w10, w12⟫
  + (-36677/890319 : ℝ) * ⟪w10, w13⟫
  + (-216692/966963 : ℝ) * ⟪w10, w14⟫
  + (-2307951123/148183758565 : ℝ) * ⟪w10, w15⟫
  + (-5787274363/42174312196 : ℝ) * ⟪w10, w16⟫
  + (-4057/668602 : ℝ) * ⟪w10, w17⟫
  + ((288184606218349620856148194217166765328209257014496273164579288721284721131/14379299766282780333191351413667255243334152813982545837016450461290447500 : ℝ) + (2797721641719483608656804963198629291029641186815258394704651599137635769/2212199964043504666644823294410346960512946586766545513387146224813915000 : ℝ) * r) * ⟪w11, w11⟫
  + ((-2759278509134463164345733280423968932459409575486987237024506199141851624216011640430927878529132392/221595894884608703338525305527769474883231040990682377214493994862300875326323477658018425834991875 : ℝ) + (-2797721641719483608656804963198629291029641186815258394704651599137635769/2212199964043504666644823294410346960512946586766545513387146224813915000 : ℝ) * r) * ⟪w11, w12⟫
  + (-4610041322569/628129029627 : ℝ) * ⟪w11, w13⟫
  + (-121701/732257 : ℝ) * ⟪w11, w14⟫
  + (-7755511075/47089346844 : ℝ) * ⟪w11, w15⟫
  + (-5377/754379 : ℝ) * ⟪w11, w16⟫
  + (-49832497009/610733300625 : ℝ) * ⟪w11, w17⟫
  + ((1289390866831725568714006249716247335965384051345250468132193823440960363434478648074287462525135068091200474526438353/82881673496096233795254517264342652922390684001337553461083834430775541623818812768254325982446247814808137654088125 : ℝ) + (4405831905511871982668593022733950844531884188176568824571146680681354880264136518235676939584690191917161259835065287/221017795989589956787345379371580407793041824003566809229556891815401444330183500715344869286523327506155033744235000 : ℝ) * r) * ⟪w12, w12⟫
  + ((-1243010944916590676493989213191076697240985672584920840812015808974484504549411904953320540725842290619495389252265781823171861/133785714805976914943612688072075883067970321381529222285705836648887757341330518181854199283713969376102019447254652262320460 : ℝ) + (-1347181162951699221431323562807019643104374115030037733831005872263120449321725923796538022084232266702684062253633461/34897546735198414229580849374460064388375024842668443562561614497168649104765815902422874097872104343077110591195000 : ℝ) * r) * ⟪w12, w13⟫)
  + ((-57795989453/175971549804 : ℝ) * ⟪w12, w14⟫
  + (-4011/832586 : ℝ) * ⟪w12, w15⟫
  + (-52144846677/170298721237 : ℝ) * ⟪w12, w16⟫
  + (-10772673659/263662579555 : ℝ) * ⟪w12, w17⟫
  + ((14835634452685237301567079409077543833903227086317733067464604348599195929733102319035083507711588303089075464061632720787045684061365458070001015164478137735632097/1310836823896608879649383011145508912736460833206453686088954388578374235783116235706669382111116261027552167621853716054458422015649067211063242646715900252318750 : ℝ) + (244732551715067633610081604618554142011623198697884119812300773503571981527952177586525781364910461358867402864916839449909265938560755649630027444829943116171595421/5528975240759333159831038157905753912233720692196666999856581488877607058051279937693902238660962347890612386230923861701803040451505077881507121314417753240628750 : ℝ) * r) * ⟪w13, w13⟫
  + ((46049645588822127355856170652097931/3439474120666192770878848125690465 : ℝ) + (-2859533222855737242712301744251/129683602275771230025194987208 : ℝ) * r) * ⟪w13, w14⟫
  + ((-2311791265880833188800381348000849230591173898239189496630809020353389034402363202542468118455459682939158313460155290949475404919460582019675098168701807766/180130082840958222505685473827122799949489161827003600276277007763257975066685822101557722553000458432957512737913599782526269614679104593653416175981596875 : ℝ) + (-29157237809453382388352034232161029324610685278703414450104060188475853836798614282830742647217568684503492218679627987846823271/8227318504394772378204890205661841615000955061997012004260077048256973009188548989976923985971685943487279357343194139813739400 : ℝ) * r) * ⟪w13, w15⟫
  + (-7987517/742765 : ℝ) * ⟪w13, w16⟫
  + (-2980900030939/564212316915 : ℝ) * ⟪w13, w17⟫
  + ((65468267863539086347610441635482343/98520924718759598738730092670969960 : ℝ) + (2859533222855737242712301744251/129683602275771230025194987208 : ℝ) * r) * ⟪w14, w14⟫
  + ((70721383618416752472276813137011789120114031536207380487656780079/28590705283791875788508030289080192378214491397623150207462559720 : ℝ) + (-2859533222855737242712301744251/129683602275771230025194987208 : ℝ) * r) * ⟪w14, w15⟫
  + (-1388240491361/728927561765 : ℝ) * ⟪w14, w16⟫
  + (-665451914941/955133744824 : ℝ) * ⟪w14, w17⟫
  + ((-36673977984292434647746867950954926762287529398011210927382900449264943829058782217660583236331829962695346796068960636827983/8525476688783170091073248169781666741070583824449647904845459392750507622843275535618335567366246349076207149760763059942500 : ℝ) + (1158871525470224847765547399540084249752296853618998936568839111544206444773043948098972574288433084386859829/21352748047455953481457865078887120791193842018630219531463806159461695350136979563548416681976310137851250 : ℝ) * r) * ⟪w15, w15⟫
  + ((3325990846376615864282224584263894365983267929090450392940489064647608035022447193670287081300543684308511644/345202760100537914616902152108675119457633779301188549091998199577964074827214502944032736358617013895261875 : ℝ) + (-62125952817372170940894817484836164204763568724373338897279361710908901242510637576430730718336503051541275948780591/1482485680551123693687212500708181212815108740025009066863353580022751526052166462615254571470589676385702351615000 : ℝ) * r) * ⟪w15, w16⟫
  + ((-28303568190398414161765980890347704997699/3645982922472431040962294302992413771880 : ℝ) + (-402852951852146055837888050435833549385361899101597844527723850837963/32577206659571011929539155163909188261433836690229731923700025385000 : ℝ) * r) * ⟪w15, w17⟫
  + ((7088073567394873385523610799023550842831354876886997282198615206431365104718749443/126562865453804541860566635345099047815776438692191021585399432329910102708132500 : ℝ) + (1160852967807262516779991397431807487163462262029429287809877367642037/32577206659571011929539155163909188261433836690229731923700025385000 : ℝ) * r) * ⟪w16, w16⟫
  + ((-1269427805207956364288999982616876497922338086825144169041325277/16530259188867560836640423939526532509472902709829868814042500 : ℝ) + (-1160852967807262516779991397431807487163462262029429287809877367642037/32577206659571011929539155163909188261433836690229731923700025385000 : ℝ) * r) * ⟪w16, w17⟫
  + ((1641194159705079709364654486583844647197/29337673468432542678137550978567967500 : ℝ) + (24 : ℝ) * r) * ⟪w17, w17⟫)

set_option maxHeartbeats 0 in
set_option maxRecDepth 100000 in
theorem silver15_psd3_c0 (w0 w1 w2 w3 w4 w5 w6 w7 w8 w9 w10 w11 w12 w13 w14 w15 w16 w17 : E) :
    ((15301112840423/6250000000000 : ℝ) * ‖w0 + (-48543746982841/50000000000000 : ℝ) • w1 + (1605634298019/25000000000000 : ℝ) • w2 + (6967163082603/100000000000000 : ℝ) • w3 + (5541057500119/100000000000000 : ℝ) • w4 + (19542763273867/100000000000000 : ℝ) • w5 + (15880488743377/100000000000000 : ℝ) • w6 + (19213132598519/25000000000000 : ℝ) • w7 + (-19762770824191/12500000000000 : ℝ) • w8 + (-303400769195341/50000000000000 : ℝ) • w9 + (14673887452599/100000000000000 : ℝ) • w10 + (16289234386699/100000000000000 : ℝ) • w11 + (320045299021/6250000000000 : ℝ) • w12 + (34944480280953/100000000000000 : ℝ) • w13 + (566205973589/4000000000000 : ℝ) • w14 + (1653330317011/10000000000000 : ℝ) • w15 + (-47722414004433/100000000000000 : ℝ) • w16 + (20393630273861/12500000000000 : ℝ) • w17‖ ^ 2 + (431445449774849/100000000000000 : ℝ) * ‖w1 + (-20773890964151/12500000000000 : ℝ) • w2 + (2665364100659/10000000000000 : ℝ) • w3 + (27468581996213/50000000000000 : ℝ) • w4 + (1504257168323/10000000000000 : ℝ) • w5 + (16117346866111/100000000000000 : ℝ) • w6 + (54032512299007/100000000000000 : ℝ) • w7 + (-109636600562711/100000000000000 : ℝ) • w8 + (28000351130039/100000000000000 : ℝ) • w9 + (-134126981930881/100000000000000 : ℝ) • w10 + (85126664799093/100000000000000 : ℝ) • w11 + (-150014486257/4000000000000 : ℝ) • w12 + (6779996907947/50000000000000 : ℝ) • w13 + (3947835849/6250000000000 : ℝ) • w14 + (-3540707947253/25000000000000 : ℝ) • w15 + (-29226342260419/50000000000000 : ℝ) • w16 + (22470096412247/25000000000000 : ℝ) • w17‖ ^ 2 + (169346949760013/25000000000000 : ℝ) * ‖w2 + (-25493286625999/25000000000000 : ℝ) • w3 + (-168557993937/12500000000000 : ℝ) • w4 + (24980848299057/100000000000000 : ℝ) • w5 + (9108918115759/50000000000000 : ℝ) • w6 + (27912360499231/50000000000000 : ℝ) • w7 + (-54754055612723/50000000000000 : ℝ) • w8 + (43723814187431/100000000000000 : ℝ) • w9 + (8127763789931/50000000000000 : ℝ) • w10 + (-72737711432127/50000000000000 : ℝ) • w11 + (32459545488261/100000000000000 : ℝ) • w12 + (10452091444289/20000000000000 : ℝ) • w13 + (873913388261/100000000000000 : ℝ) • w14 + (-3869878721223/25000000000000 : ℝ) • w15 + (-15178151452551/25000000000000 : ℝ) • w16 + (22908965490087/25000000000000 : ℝ) • w17‖ ^ 2 + (28732088096193/1000000000000 : ℝ) * ‖w3 + (-23729625388741/20000000000000 : ℝ) • w4 + (23779156460223/100000000000000 : ℝ) • w5 + (2167573743897/100000000000000 : ℝ) • w6 + (2839790735851/25000000000000 : ℝ) • w7 + (-5675439930899/25000000000000 : ℝ) • w8 + (12993341930387/100000000000000 : ℝ) • w9 + (3717543248193/100000000000000 : ℝ) • w10 + (10245393922847/50000000000000 : ℝ) • w11 + (-57670377764007/50000000000000 : ℝ) • w12 + (86481623532579/100000000000000 : ℝ) • w13 + (-1059173271309/50000000000000 : ℝ) • w14 + (-2113250175807/50000000000000 : ℝ) • w15 + (-683025885571/5000000000000 : ℝ) • w16 + (873338197293/5000000000000 : ℝ) • w17‖ ^ 2 + (820941153666251/100000000000000 : ℝ) * ‖w4 + (-44371209831193/100000000000000 : ℝ) • w5 + (-3211094935627/12500000000000 : ℝ) • w6 + (11679506730347/100000000000000 : ℝ) • w7 + (-11791957902801/20000000000000 : ℝ) • w8 + (56384810283649/100000000000000 : ℝ) • w9 + (2440844643/25000000000 : ℝ) • w10 + (26645291131811/100000000000000 : ℝ) • w11 + (2522301262753/10000000000000 : ℝ) • w12 + (-216338933823793/100000000000000 : ℝ) • w13 + (11826008450771/100000000000000 : ℝ) • w14 + (376313920769/1250000000000 : ℝ) • w15 + (8250479870339/100000000000000 : ℝ) • w16 + (38540864534171/50000000000000 : ℝ) • w17‖ ^ 2 + (1384217670744097/50000000000000 : ℝ) * ‖w5 + (-26515869457903/25000000000000 : ℝ) • w6 + (-1430950563769/12500000000000 : ℝ) • w7 + (14121429675181/100000000000000 : ℝ) • w8 + (28425168831/250000000000 : ℝ) • w9 + (633459163349/25000000000000 : ℝ) • w10 + (24916424473/10000000000000 : ℝ) • w11 + (775872547477/50000000000000 : ℝ) • w12 + (21787673462993/50000000000000 : ℝ) • w13 + (-95911622298993/100000000000000 : ℝ) • w14 + (7041833971231/20000000000000 : ℝ) • w15 + (12891023981593/100000000000000 : ℝ) • w16 + (-3452911050637/100000000000000 : ℝ) • w17‖ ^ 2 + (2363469556774219/100000000000000 : ℝ) * ‖w6 + (-1853482992177/2500000000000 : ℝ) • w7 + (-4191099158563/12500000000000 : ℝ) • w8 + (100349415659/390625000000 : ℝ) • w9 + (50761042497/781250000000 : ℝ) • w10 + (6006085202909/100000000000000 : ℝ) • w11 + (658502155063/12500000000000 : ℝ) • w12 + (7171462653429/25000000000000 : ℝ) • w13 + (3918196959549/20000000000000 : ℝ) • w14 + (-1465558798157/1000000000000 : ℝ) • w15 + (29822109300373/100000000000000 : ℝ) • w16 + (8560333898771/20000000000000 : ℝ) • w17‖ ^ 2 + (168078954421957/2000000000000 : ℝ) * ‖w7 + (-52295552745169/50000000000000 : ℝ) • w8 + (15478242136267/100000000000000 : ℝ) • w9 + (1946275701953/50000000000000 : ℝ) • w10 + (3844649402759/100000000000000 : ℝ) • w11 + (4032601049499/100000000000000 : ℝ) • w12 + (2922752198201/100000000000000 : ℝ) • w13 + (-386778994861/12500000000000 : ℝ) • w14 + (1244152593203/5000000000000 : ℝ) • w15 + (-99839373527461/100000000000000 : ℝ) • w16 + (59193158414363/100000000000000 : ℝ) • w17‖ ^ 2 + (173704171099/20000000000000 : ℝ) * ‖w8 + (-1682778667420473/100000000000000 : ℝ) • w9 + (-2549936866929/781250000000 : ℝ) • w10 + (-27889134961321/5000000000000 : ℝ) • w11 + (-787945641407/195312500000 : ℝ) • w12 + (-357163630160387/25000000000000 : ℝ) • w13 + (-34044978688161/4000000000000 : ℝ) • w14 + (-693535628566561/50000000000000 : ℝ) • w15 + (-86253297550609/6250000000000 : ℝ) • w16 + (-1398241013467923/100000000000000 : ℝ) • w17‖ ^ 2 + (28248297413137/100000000000000 : ℝ) * ‖w9 + (-442633349761/6250000000000 : ℝ) • w10 + (-2863617163273/50000000000000 : ℝ) • w11 + (-141262492017/2000000000000 : ℝ) • w12 + (-883356945793/100000000000000 : ℝ) • w13 + (-4895700069431/100000000000000 : ℝ) • w14 + (-1247181831603/50000000000000 : ℝ) • w15 + (-1610391601701/50000000000000 : ℝ) • w16 + (-954864854989/25000000000000 : ℝ) • w17‖ ^ 2 + (93052078951511/100000000000000 : ℝ) * ‖w10 + (24215491222273/100000000000000 : ℝ) • w11 + (-10925351850247/50000000000000 : ℝ) • w12 + (-40149499457769/100000000000000 : ℝ) • w13 + (-13583178293/1250000000000 : ℝ) • w14 + (-2505528222883/20000000000000 : ℝ) • w15 + (-2762635403851/12500000000000 : ℝ) • w16 + (-18041758577743/100000000000000 : ℝ) • w17‖ ^ 2 + (98924666322259/50000000000000 : ℝ) * ‖w11 + (105190487019437/100000000000000 : ℝ) • w12 + (-32848213840161/100000000000000 : ℝ) • w13 + (-9001164089401/25000000000000 : ℝ) • w14 + (-1508759032283/3125000000000 : ℝ) • w15 + (-2688724214029/6250000000000 : ℝ) • w16 + (-21024259125723/50000000000000 : ℝ) • w17‖ ^ 2 + (33816572696091/20000000000000 : ℝ) * ‖w12 + (-30531505661621/100000000000000 : ℝ) • w13 + (-25259103555999/100000000000000 : ℝ) • w14 + (-24053129709059/100000000000000 : ℝ) • w15 + (-13472529557827/100000000000000 : ℝ) • w16 + (-927624449997/20000000000000 : ℝ) • w17‖ ^ 2 + (55233185743131/25000000000000 : ℝ) * ‖w13 + (13976341838739/12500000000000 : ℝ) • w14 + (2362113054559/6250000000000 : ℝ) • w15 + (-20064345680033/50000000000000 : ℝ) • w16 + (-40704186134567/20000000000000 : ℝ) • w17‖ ^ 2 + (18248595590321/12500000000000 : ℝ) * ‖w14 + (-23702453738747/100000000000000 : ℝ) • w15 + (-63781580369251/50000000000000 : ℝ) • w16 + (1918822604933/4000000000000 : ℝ) • w17‖ ^ 2 + (929847451883401/100000000000000 : ℝ) * ‖w15 + (1833875587103/10000000000000 : ℝ) • w16 + (-11771569390877/10000000000000 : ℝ) • w17‖ ^ 2 + (980516456748779/100000000000000 : ℝ) * ‖w16 + (-61846066291/62500000000 : ℝ) • w17‖ ^ 2 + (11484813574809/20000000000000 : ℝ) * ‖w17‖ ^ 2)
      = (((15301112840423/6250000000000 : ℝ)) * ⟪w0, w0⟫
      + ((-742773350281393689752181743/156250000000000000000000000 : ℝ)) * ⟪w0, w1⟫
      + ((24567991574442090772022037/78125000000000000000000000 : ℝ)) * ⟪w0, w2⟫
      + ((106605348504537853906461069/312500000000000000000000000 : ℝ)) * ⟪w0, w3⟫
      + ((84784346064592999750510337/312500000000000000000000000 : ℝ)) * ⟪w0, w4⟫
      + ((299026026067113379017125741/312500000000000000000000000 : ℝ)) * ⟪w0, w5⟫
      + ((242989150223478726399128471/312500000000000000000000000 : ℝ)) * ⟪w0, w6⟫
      + ((293982309907948790973133537/78125000000000000000000000 : ℝ)) * ⟪w0, w7⟫
      + ((-302392386420365944771072793/39062500000000000000000000 : ℝ)) * ⟪w0, w8⟫
      + ((-4642369405329047168648069243/156250000000000000000000000 : ℝ)) * ⟪w0, w9⟫
      + ((224526807719884504663609377/312500000000000000000000000 : ℝ)) * ⟪w0, w10⟫
      + ((249243413434979940260733677/312500000000000000000000000 : ℝ)) * ⟪w0, w11⟫
      + ((4897049234367241691125883/19531250000000000000000000 : ℝ)) * ⟪w0, w12⟫
      + ((534689435928798270895363119/312500000000000000000000000 : ℝ)) * ⟪w0, w13⟫
      + ((8663581492806853909588147/12500000000000000000000000 : ℝ)) * ⟪w0, w14⟫
      + ((25297793743077641245335653/31250000000000000000000000 : ℝ)) * ⟪w0, w15⟫
      + ((-730206041699212174343595159/312500000000000000000000000 : ℝ)) * ⟪w0, w16⟫
      + ((312045238046213769081083203/39062500000000000000000000 : ℝ)) * ⟪w0, w17⟫
      + ((103470353108977262415247968907753334471863/15625000000000000000000000000000000000000 : ℝ)) * ⟪w1, w1⟫
      + ((-57210126933127534718664959350745512867117/3906250000000000000000000000000000000000 : ℝ)) * ⟪w1, w2⟫
      + ((30761202348383069709360078830045422482971/15625000000000000000000000000000000000000 : ℝ)) * ⟪w1, w3⟫
      + ((69954217119243749955141557093756267872583/15625000000000000000000000000000000000000 : ℝ)) * ⟪w1, w4⟫)
      + (((5765559704443551772616519926013333589819/15625000000000000000000000000000000000000 : ℝ)) * ⟪w1, w5⟫
      + ((9934883571433760389165164946436808433889/15625000000000000000000000000000000000000 : ℝ)) * ⟪w1, w6⟫
      + ((3941560857983426410501904886183609361383/3906250000000000000000000000000000000000 : ℝ)) * ⟪w1, w7⟫
      + ((-3798167239058329623225634773335842055087/1953125000000000000000000000000000000000 : ℝ)) * ⟪w1, w8⟫
      + ((244233980949352453716237380489778800859363/7812500000000000000000000000000000000000 : ℝ)) * ⟪w1, w9⟫
      + ((-191738360188919057997226987891517745700057/15625000000000000000000000000000000000000 : ℝ)) * ⟪w1, w10⟫
      + ((102674266370064842031880563509891210163643/15625000000000000000000000000000000000000 : ℝ)) * ⟪w1, w11⟫
      + ((-553751722002934853548256936083384473603/976562500000000000000000000000000000000 : ℝ)) * ⟪w1, w12⟫
      + ((-7673336095742564074474564922823357241079/15625000000000000000000000000000000000000 : ℝ)) * ⟪w1, w13⟫
      + ((-417156156325021685496411473932185985627/625000000000000000000000000000000000000 : ℝ)) * ⟪w1, w14⟫
      + ((-3137577614718000317405419369433076530173/1562500000000000000000000000000000000000 : ℝ)) * ⟪w1, w15⟫
      + ((-43362890052787552436826418049390976333281/15625000000000000000000000000000000000000 : ℝ)) * ⟪w1, w16⟫
      + ((33333002981107218165680277/1953125000000000000000000000000000000000 : ℝ)) * ⟪w1, w17⟫
      + ((292191877550564297911670419078051853782861/15625000000000000000000000000000000000000 : ℝ)) * ⟪w2, w2⟫
      + ((-550481992674953250098674017896059854076461/31250000000000000000000000000000000000000 : ℝ)) * ⟪w2, w3⟫
      + ((-10054394103781086843340251369087776242031/1250000000000000000000000000000000000000 : ℝ)) * ⟪w2, w4⟫
      + ((40269481084095628546434047097538650976931/31250000000000000000000000000000000000000 : ℝ)) * ⟪w2, w5⟫
      + ((12921395293971335944952735169249191417503/62500000000000000000000000000000000000000 : ℝ)) * ⟪w2, w6⟫
      + ((3509568958443394882086632121685457454103/62500000000000000000000000000000000000000 : ℝ)) * ⟪w2, w7⟫
      + ((24333751549521183507043111379198558785201/62500000000000000000000000000000000000000 : ℝ)) * ⟪w2, w8⟫
      + ((4387333183803124030292366367/62500000000000000000000000000000000000000 : ℝ)) * ⟪w2, w9⟫
      + ((1342678675809382520144954035635549777516623/62500000000000000000000000000000000000000 : ℝ)) * ⟪w2, w10⟫)
      + (((-1991562739625146411991470739274188476266603/62500000000000000000000000000000000000000 : ℝ)) * ⟪w2, w11⟫
      + ((309466447014149770820993534755956298578031/62500000000000000000000000000000000000000 : ℝ)) * ⟪w2, w12⟫
      + ((163920027136321404477087634844145043977591/31250000000000000000000000000000000000000 : ℝ)) * ⟪w2, w13⟫
      + ((1201962299252646356932648661379217127923/7812500000000000000000000000000000000000 : ℝ)) * ⟪w2, w14⟫
      + ((-220567986566031368778953737669022254513/15625000000000000000000000000000000000000 : ℝ)) * ⟪w2, w15⟫
      + ((222741155307626028275548688256526585297/31250000000000000000000000000000000000000 : ℝ)) * ⟪w2, w16⟫
      + ((599663442649515633383154432514282974559/15625000000000000000000000000000000000000 : ℝ)) * ⟪w2, w17⟫
      + ((9023577557208629676017956911438733885438861/250000000000000000000000000000000000000000 : ℝ)) * ⟪w3, w3⟫
      + ((-8338933109318728899741816920372475904229033/125000000000000000000000000000000000000000 : ℝ)) * ⟪w3, w4⟫
      + ((1328251052510633002198178168916661542242081/125000000000000000000000000000000000000000 : ℝ)) * ⟪w3, w5⟫
      + ((-211592229349076844195607667524026661956519/250000000000000000000000000000000000000000 : ℝ)) * ⟪w3, w6⟫
      + ((16004981563479851809038373943319682801437/50000000000000000000000000000000000000000 : ℝ)) * ⟪w3, w7⟫
      + ((-48882559441589681024829708795772082692869/50000000000000000000000000000000000000000 : ℝ)) * ⟪w3, w8⟫
      + ((-5589746256818749025448020579/50000000000000000000000000000000000000000 : ℝ)) * ⟪w3, w9⟫
      + ((-786052626067115640870184064462610892373559/250000000000000000000000000000000000000000 : ℝ)) * ⟪w3, w10⟫
      + ((8471452712356221624483268628407612988481747/250000000000000000000000000000000000000000 : ℝ)) * ⟪w3, w11⟫
      + ((-17708177869508207296238334313836519858011759/250000000000000000000000000000000000000000 : ℝ)) * ⟪w3, w12⟫
      + ((5363401195686729660764144093098612617435053/125000000000000000000000000000000000000000 : ℝ)) * ⟪w3, w13⟫
      + ((-5032347431472294022275319498155769459499/3906250000000000000000000000000000000000 : ℝ)) * ⟪w3, w14⟫
      + ((-34971853972561976088510796309698065391127/62500000000000000000000000000000000000000 : ℝ)) * ⟪w3, w15⟫
      + ((-121197006140241975174574036361310168561761/125000000000000000000000000000000000000000 : ℝ)) * ⟪w3, w16⟫
      + ((81763907692194067714736703839719400977/62500000000000000000000000000000000000000 : ℝ)) * ⟪w3, w17⟫)
      + (((6245943575802021886239027092858433574849263/125000000000000000000000000000000000000000 : ℝ)) * ⟪w4, w4⟫
      + ((-35589726341058393971951361567199652920543/1562500000000000000000000000000000000000 : ℝ)) * ⟪w4, w5⟫
      + ((-1230451087149562124101935996972622729754079/250000000000000000000000000000000000000000 : ℝ)) * ⟪w4, w6⟫
      + ((-789783843976220156151545682439270544381197/250000000000000000000000000000000000000000 : ℝ)) * ⟪w4, w7⟫
      + ((92851390401291946988951380680683531468021/250000000000000000000000000000000000000000 : ℝ)) * ⟪w4, w8⟫
      + ((8634266077591286121619530809/50000000000000000000000000000000000000000 : ℝ)) * ⟪w4, w9⟫
      + ((-363987014158320336431026189316288645855219/50000000000000000000000000000000000000000 : ℝ)) * ⟪w4, w10⟫
      + ((-1312610344436314562201232756525394938122571/250000000000000000000000000000000000000000 : ℝ)) * ⟪w4, w11⟫
      + ((825576522374234326341464644806291270131911/10000000000000000000000000000000000000000 : ℝ)) * ⟪w4, w12⟫
      + ((-733136563485677038867262672393798959038747/7812500000000000000000000000000000000000 : ℝ)) * ⟪w4, w13⟫
      + ((214111611958790109821652204564507180560263/62500000000000000000000000000000000000000 : ℝ)) * ⟪w4, w14⟫
      + ((225821562484890878462913559415066975413281/31250000000000000000000000000000000000000 : ℝ)) * ⟪w4, w15⟫
      + ((196972432349146715220351392473523081540901/25000000000000000000000000000000000000000 : ℝ)) * ⟪w4, w16⟫
      + ((330189779051946988353747613796763501906049/62500000000000000000000000000000000000000 : ℝ)) * ⟪w4, w17⟫
      + ((31539123554858520494029869622687215185519399/1000000000000000000000000000000000000000000 : ℝ)) * ⟪w5, w5⟫
      + ((-13895146482859895623140090558437538732007289/250000000000000000000000000000000000000000 : ℝ)) * ⟪w5, w6⟫
      + ((-1155530008824263858946596424486157558368807/500000000000000000000000000000000000000000 : ℝ)) * ⟪w5, w7⟫
      + ((1185024877141698699156978724688271843302933/500000000000000000000000000000000000000000 : ℝ)) * ⟪w5, w8⟫
      + ((-4514530791873615135388806797/100000000000000000000000000000000000000000 : ℝ)) * ⟪w5, w9⟫
      + ((37306283229083583763383771799049950368771/250000000000000000000000000000000000000000 : ℝ)) * ⟪w5, w10⟫
      + ((-53316334630169905467255074736678783123963/20000000000000000000000000000000000000000 : ℝ)) * ⟪w5, w11⟫
      + ((-97751529108460423694483929647088536848049/6250000000000000000000000000000000000000 : ℝ)) * ⟪w5, w12⟫)
      + (((26992118016250534509228600381592661465730527/500000000000000000000000000000000000000000 : ℝ)) * ⟪w5, w13⟫
      + ((-27045096965431448882613885191193524794009869/500000000000000000000000000000000000000000 : ℝ)) * ⟪w5, w14⟫
      + ((252728039380964342472428578095729230400721/15625000000000000000000000000000000000000 : ℝ)) * ⟪w5, w15⟫
      + ((699896407317374833307526782283045821032259/500000000000000000000000000000000000000000 : ℝ)) * ⟪w5, w16⟫
      + ((172101704822801174902806622604993775245427/250000000000000000000000000000000000000000 : ℝ)) * ⟪w5, w17⟫
      + ((55731985135046291103481505231419790694495941/1000000000000000000000000000000000000000000 : ℝ)) * ⟪w6, w6⟫
      + ((-2594676673052716585523287384440183542815531/100000000000000000000000000000000000000000 : ℝ)) * ⟪w6, w7⟫
      + ((-13697334566477043476320684546997045747878681/500000000000000000000000000000000000000000 : ℝ)) * ⟪w6, w8⟫
      + ((171456135358695324848249537301/500000000000000000000000000000000000000000 : ℝ)) * ⟪w6, w9⟫
      + ((-66148094193358094522339968926788412734651/500000000000000000000000000000000000000000 : ℝ)) * ⟪w6, w10⟫
      + ((-227914679986483550284023516140376597628869/500000000000000000000000000000000000000000 : ℝ)) * ⟪w6, w11⟫
      + ((-2656722042767007965013339493491693245583/20000000000000000000000000000000000000000 : ℝ)) * ⟪w6, w12⟫
      + ((-19587962172326292875766710765962749064613/250000000000000000000000000000000000000000 : ℝ)) * ⟪w6, w13⟫
      + ((407455666490829200428728678806984004099353/6250000000000000000000000000000000000000 : ℝ)) * ⟪w6, w14⟫
      + ((-2293146996207062627292658364255514554708919/25000000000000000000000000000000000000000 : ℝ)) * ⟪w6, w15⟫
      + ((831438070996166078126422150076386927526779/250000000000000000000000000000000000000000 : ℝ)) * ⟪w6, w16⟫
      + ((3000816803119097967119020909674386467743023/125000000000000000000000000000000000000000 : ℝ)) * ⟪w6, w17⟫
      + ((25673180267366360040810411225861753071185473/250000000000000000000000000000000000000000 : ℝ)) * ⟪w7, w7⟫
      + ((-46724026782374374451036862647367390958501707/250000000000000000000000000000000000000000 : ℝ)) * ⟪w7, w8⟫
      + ((-120432204495579940880606383891/250000000000000000000000000000000000000000 : ℝ)) * ⟪w7, w9⟫
      + ((31415811200582111270134999463449657838369/500000000000000000000000000000000000000000 : ℝ)) * ⟪w7, w10⟫
      + ((-57622046069166136715772121066297868302809/250000000000000000000000000000000000000000 : ℝ)) * ⟪w7, w11⟫)
      + (((26103553732947388526820915788914497388223/100000000000000000000000000000000000000000 : ℝ)) * ⟪w7, w12⟫
      + ((-253190091885151517523294424420252568332183/500000000000000000000000000000000000000000 : ℝ)) * ⟪w7, w13⟫
      + ((-2648500346491280632114316468168198264286853/500000000000000000000000000000000000000000 : ℝ)) * ⟪w7, w14⟫
      + ((11255601240557834706954826281473723374837189/125000000000000000000000000000000000000000 : ℝ)) * ⟪w7, w15⟫
      + ((-18892352886717748435608581170589915612216587/100000000000000000000000000000000000000000 : ℝ)) * ⟪w7, w16⟫
      + ((41835488337605036085858457265744825280313/400000000000000000000000000000000000000 : ℝ)) * ⟪w7, w17⟫
      + ((59457214467615035734350818127786369027694343/500000000000000000000000000000000000000000 : ℝ)) * ⟪w8, w8⟫
      + ((-21133557223625712798853235811/125000000000000000000000000000000000000000 : ℝ)) * ⟪w8, w9⟫
      + ((-9989905648227605937416672599857233483113/500000000000000000000000000000000000000000 : ℝ)) * ⟪w8, w10⟫
      + ((-48268811534253831494569439706991093943403/62500000000000000000000000000000000000000 : ℝ)) * ⟪w8, w11⟫
      + ((-62575680576909003195126302481852686978279/500000000000000000000000000000000000000000 : ℝ)) * ⟪w8, w12⟫
      + ((-860595677120652572878471500639902844605423/100000000000000000000000000000000000000000 : ℝ)) * ⟪w8, w13⟫
      + ((-741233910805348831379158417441593740070563/100000000000000000000000000000000000000000 : ℝ)) * ⟪w8, w14⟫
      + ((-4502582937234469594317210485509669961709019/250000000000000000000000000000000000000000 : ℝ)) * ⟪w8, w15⟫
      + ((95384917308881778864067146048701568083904091/500000000000000000000000000000000000000000 : ℝ)) * ⟪w8, w16⟫
      + ((-19477971854070785400656739197835339872455977/125000000000000000000000000000000000000000 : ℝ)) * ⟪w8, w17⟫
      + ((101545184405905047935566255511015719838604693/1000000000000000000000000000000000000000000 : ℝ)) * ⟪w9, w9⟫
      + ((-258087161054152177756773861983982464871067/100000000000000000000000000000000000000000 : ℝ)) * ⟪w9, w10⟫
      + ((-1015082700142272790450748876752887042535263/250000000000000000000000000000000000000000 : ℝ)) * ⟪w9, w11⟫
      + ((-304028363372873894987970969994816836289063/100000000000000000000000000000000000000000 : ℝ)) * ⟪w9, w12⟫
      + ((-937189698138174660203623805804540867766483/100000000000000000000000000000000000000000 : ℝ)) * ⟪w9, w13⟫
      + ((-130489217500694784765791900013251562551641/25000000000000000000000000000000000000000 : ℝ)) * ⟪w9, w14⟫)
      + (((-2191518112714575673438385719241244686160423/250000000000000000000000000000000000000000 : ℝ)) * ⟪w9, w15⟫
      + ((-4305557232917149135710537137081773077233359/500000000000000000000000000000000000000000 : ℝ)) * ⟪w9, w16⟫
      + ((-3994179046991658759865643261861242934186851/500000000000000000000000000000000000000000 : ℝ)) * ⟪w9, w17⟫
      + ((1876149355297747289406108765784147406125321/200000000000000000000000000000000000000000 : ℝ)) * ⟪w10, w10⟫
      + ((-5432727002137789750507571526517876583066337/500000000000000000000000000000000000000000 : ℝ)) * ⟪w10, w11⟫
      + ((-300823408697739489581090861418719097326187/500000000000000000000000000000000000000000 : ℝ)) * ⟪w10, w12⟫
      + ((-10298836709063371512863193341844343009623/250000000000000000000000000000000000000000 : ℝ)) * ⟪w10, w13⟫
      + ((-14005965067962886044801340161856989827889/62500000000000000000000000000000000000000 : ℝ)) * ⟪w10, w14⟫
      + ((-1946865791272181246199531062674147415447/125000000000000000000000000000000000000000 : ℝ)) * ⟪w10, w15⟫
      + ((-34305683137939293489766537334302570220411/250000000000000000000000000000000000000000 : ℝ)) * ⟪w10, w16⟫
      + ((-75848561623809111352078718390566118867/12500000000000000000000000000000000000000 : ℝ)) * ⟪w10, w17⟫
      + ((5457538077685734512981030601230242397517343/250000000000000000000000000000000000000000 : ℝ)) * ⟪w11, w11⟫
      + ((-7120186959498414534451718648589421832226999/500000000000000000000000000000000000000000 : ℝ)) * ⟪w11, w12⟫
      + ((-1834830546403276923629790770564723281096747/250000000000000000000000000000000000000000 : ℝ)) * ⟪w11, w13⟫
      + ((-5193745160507747567128888815578566430087/31250000000000000000000000000000000000000 : ℝ)) * ⟪w11, w14⟫
      + ((-82348891997868550919699270870725548767841/500000000000000000000000000000000000000000 : ℝ)) * ⟪w11, w15⟫
      + ((-1781929242395640442302134276675042358519/250000000000000000000000000000000000000000 : ℝ)) * ⟪w11, w16⟫
      + ((-10199316329679231770135805452239805634823/125000000000000000000000000000000000000000 : ℝ)) * ⟪w11, w17⟫
      + ((43748339064623776996862780378111290217005161/1000000000000000000000000000000000000000000 : ℝ)) * ⟪w12, w12⟫
      + ((-7985650996347577646477819836978498681717511/125000000000000000000000000000000000000000 : ℝ)) * ⟪w12, w13⟫
      + ((-4105492444475354133852085036837593509167/12500000000000000000000000000000000000000 : ℝ)) * ⟪w12, w14⟫
      + ((-240876017653817296287622254417559738099/50000000000000000000000000000000000000000 : ℝ)) * ⟪w12, w15⟫)
      + (((-76549087242341260992411902549732056810259/250000000000000000000000000000000000000000 : ℝ)) * ⟪w12, w16⟫
      + ((-2553612669776297043934435369470307044797/62500000000000000000000000000000000000000 : ℝ)) * ⟪w12, w17⟫
      + ((7391590681341424083494689659564294167518711/100000000000000000000000000000000000000000 : ℝ)) * ⟪w13, w13⟫
      + ((-8897472111825552910303490929458030552168573/500000000000000000000000000000000000000000 : ℝ)) * ⟪w13, w14⟫
      + ((-2230739702462716365819529067974028292161417/125000000000000000000000000000000000000000 : ℝ)) * ⟪w13, w15⟫
      + ((-1344220076336458355234720519359187150431623/125000000000000000000000000000000000000000 : ℝ)) * ⟪w13, w16⟫
      + ((-660411856842725361814165073629387545800937/125000000000000000000000000000000000000000 : ℝ)) * ⟪w13, w17⟫
      + ((31848022527189138948494280388909852178378339/1000000000000000000000000000000000000000000 : ℝ)) * ⟪w14, w14⟫
      + ((-2870993630069639565453432332781316259355443/100000000000000000000000000000000000000000 : ℝ)) * ⟪w14, w15⟫
      + ((-952248593810472278770658346281649143954039/500000000000000000000000000000000000000000 : ℝ)) * ⟪w14, w16⟫
      + ((-348355357847834863155021622443021316729641/500000000000000000000000000000000000000000 : ℝ)) * ⟪w14, w17⟫
      + ((90564376510658212379662120395700480773917/1250000000000000000000000000000000000000 : ℝ)) * ⟪w15, w15⟫
      + ((-24815004485201289095060902871514504597638323/500000000000000000000000000000000000000000 : ℝ)) * ⟪w15, w16⟫
      + ((-3156406293964026803279382089840565090177989/125000000000000000000000000000000000000000 : ℝ)) * ⟪w15, w17⟫
      + ((106398301305435095731202411815074531648117229/1000000000000000000000000000000000000000000 : ℝ)) * ⟪w16, w16⟫
      + ((-7949258308385425165539052933318160192142321/62500000000000000000000000000000000000000 : ℝ)) * ⟪w16, w17⟫
      + ((561766476955407857076024331275249120088497/6250000000000000000000000000000000000000 : ℝ)) * ⟪w17, w17⟫) := by
  gram_expand
  ring

set_option maxHeartbeats 0 in
set_option maxRecDepth 100000 in
/-- The residual form of link 3 is positive semidefinite: 18 rounded `LDLᵀ` squares plus a
diagonally dominant remainder written as 171 weighted squares. -/
theorem silver15_psd3 {r : ℝ} (hr : 0 < r) (hr2 : r ^ 2 = 2) (w0 w1 w2 w3 w4 w5 w6 w7 w8 w9 w10 w11 w12 w13 w14 w15 w16 w17 : E) :
    0 ≤ silver15_R3 r w0 w1 w2 w3 w4 w5 w6 w7 w8 w9 w10 w11 w12 w13 w14 w15 w16 w17 := by
  obtain ⟨hlo, hhi⟩ := silver15_bounds hr hr2
  have key : silver15_R3 r w0 w1 w2 w3 w4 w5 w6 w7 w8 w9 w10 w11 w12 w13 w14 w15 w16 w17
      = (((15301112840423/6250000000000 : ℝ) * ‖w0 + (-48543746982841/50000000000000 : ℝ) • w1 + (1605634298019/25000000000000 : ℝ) • w2 + (6967163082603/100000000000000 : ℝ) • w3 + (5541057500119/100000000000000 : ℝ) • w4 + (19542763273867/100000000000000 : ℝ) • w5 + (15880488743377/100000000000000 : ℝ) • w6 + (19213132598519/25000000000000 : ℝ) • w7 + (-19762770824191/12500000000000 : ℝ) • w8 + (-303400769195341/50000000000000 : ℝ) • w9 + (14673887452599/100000000000000 : ℝ) • w10 + (16289234386699/100000000000000 : ℝ) • w11 + (320045299021/6250000000000 : ℝ) • w12 + (34944480280953/100000000000000 : ℝ) • w13 + (566205973589/4000000000000 : ℝ) • w14 + (1653330317011/10000000000000 : ℝ) • w15 + (-47722414004433/100000000000000 : ℝ) • w16 + (20393630273861/12500000000000 : ℝ) • w17‖ ^ 2 + (431445449774849/100000000000000 : ℝ) * ‖w1 + (-20773890964151/12500000000000 : ℝ) • w2 + (2665364100659/10000000000000 : ℝ) • w3 + (27468581996213/50000000000000 : ℝ) • w4 + (1504257168323/10000000000000 : ℝ) • w5 + (16117346866111/100000000000000 : ℝ) • w6 + (54032512299007/100000000000000 : ℝ) • w7 + (-109636600562711/100000000000000 : ℝ) • w8 + (28000351130039/100000000000000 : ℝ) • w9 + (-134126981930881/100000000000000 : ℝ) • w10 + (85126664799093/100000000000000 : ℝ) • w11 + (-150014486257/4000000000000 : ℝ) • w12 + (6779996907947/50000000000000 : ℝ) • w13 + (3947835849/6250000000000 : ℝ) • w14 + (-3540707947253/25000000000000 : ℝ) • w15 + (-29226342260419/50000000000000 : ℝ) • w16 + (22470096412247/25000000000000 : ℝ) • w17‖ ^ 2 + (169346949760013/25000000000000 : ℝ) * ‖w2 + (-25493286625999/25000000000000 : ℝ) • w3 + (-168557993937/12500000000000 : ℝ) • w4 + (24980848299057/100000000000000 : ℝ) • w5 + (9108918115759/50000000000000 : ℝ) • w6 + (27912360499231/50000000000000 : ℝ) • w7 + (-54754055612723/50000000000000 : ℝ) • w8 + (43723814187431/100000000000000 : ℝ) • w9 + (8127763789931/50000000000000 : ℝ) • w10 + (-72737711432127/50000000000000 : ℝ) • w11 + (32459545488261/100000000000000 : ℝ) • w12 + (10452091444289/20000000000000 : ℝ) • w13 + (873913388261/100000000000000 : ℝ) • w14 + (-3869878721223/25000000000000 : ℝ) • w15 + (-15178151452551/25000000000000 : ℝ) • w16 + (22908965490087/25000000000000 : ℝ) • w17‖ ^ 2 + (28732088096193/1000000000000 : ℝ) * ‖w3 + (-23729625388741/20000000000000 : ℝ) • w4 + (23779156460223/100000000000000 : ℝ) • w5 + (2167573743897/100000000000000 : ℝ) • w6 + (2839790735851/25000000000000 : ℝ) • w7 + (-5675439930899/25000000000000 : ℝ) • w8 + (12993341930387/100000000000000 : ℝ) • w9 + (3717543248193/100000000000000 : ℝ) • w10 + (10245393922847/50000000000000 : ℝ) • w11 + (-57670377764007/50000000000000 : ℝ) • w12 + (86481623532579/100000000000000 : ℝ) • w13 + (-1059173271309/50000000000000 : ℝ) • w14 + (-2113250175807/50000000000000 : ℝ) • w15 + (-683025885571/5000000000000 : ℝ) • w16 + (873338197293/5000000000000 : ℝ) • w17‖ ^ 2 + (820941153666251/100000000000000 : ℝ) * ‖w4 + (-44371209831193/100000000000000 : ℝ) • w5 + (-3211094935627/12500000000000 : ℝ) • w6 + (11679506730347/100000000000000 : ℝ) • w7 + (-11791957902801/20000000000000 : ℝ) • w8 + (56384810283649/100000000000000 : ℝ) • w9 + (2440844643/25000000000 : ℝ) • w10 + (26645291131811/100000000000000 : ℝ) • w11 + (2522301262753/10000000000000 : ℝ) • w12 + (-216338933823793/100000000000000 : ℝ) • w13 + (11826008450771/100000000000000 : ℝ) • w14 + (376313920769/1250000000000 : ℝ) • w15 + (8250479870339/100000000000000 : ℝ) • w16 + (38540864534171/50000000000000 : ℝ) • w17‖ ^ 2 + (1384217670744097/50000000000000 : ℝ) * ‖w5 + (-26515869457903/25000000000000 : ℝ) • w6 + (-1430950563769/12500000000000 : ℝ) • w7 + (14121429675181/100000000000000 : ℝ) • w8 + (28425168831/250000000000 : ℝ) • w9 + (633459163349/25000000000000 : ℝ) • w10 + (24916424473/10000000000000 : ℝ) • w11 + (775872547477/50000000000000 : ℝ) • w12 + (21787673462993/50000000000000 : ℝ) • w13 + (-95911622298993/100000000000000 : ℝ) • w14 + (7041833971231/20000000000000 : ℝ) • w15 + (12891023981593/100000000000000 : ℝ) • w16 + (-3452911050637/100000000000000 : ℝ) • w17‖ ^ 2 + (2363469556774219/100000000000000 : ℝ) * ‖w6 + (-1853482992177/2500000000000 : ℝ) • w7 + (-4191099158563/12500000000000 : ℝ) • w8 + (100349415659/390625000000 : ℝ) • w9 + (50761042497/781250000000 : ℝ) • w10 + (6006085202909/100000000000000 : ℝ) • w11 + (658502155063/12500000000000 : ℝ) • w12 + (7171462653429/25000000000000 : ℝ) • w13 + (3918196959549/20000000000000 : ℝ) • w14 + (-1465558798157/1000000000000 : ℝ) • w15 + (29822109300373/100000000000000 : ℝ) • w16 + (8560333898771/20000000000000 : ℝ) • w17‖ ^ 2 + (168078954421957/2000000000000 : ℝ) * ‖w7 + (-52295552745169/50000000000000 : ℝ) • w8 + (15478242136267/100000000000000 : ℝ) • w9 + (1946275701953/50000000000000 : ℝ) • w10 + (3844649402759/100000000000000 : ℝ) • w11 + (4032601049499/100000000000000 : ℝ) • w12 + (2922752198201/100000000000000 : ℝ) • w13 + (-386778994861/12500000000000 : ℝ) • w14 + (1244152593203/5000000000000 : ℝ) • w15 + (-99839373527461/100000000000000 : ℝ) • w16 + (59193158414363/100000000000000 : ℝ) • w17‖ ^ 2 + (173704171099/20000000000000 : ℝ) * ‖w8 + (-1682778667420473/100000000000000 : ℝ) • w9 + (-2549936866929/781250000000 : ℝ) • w10 + (-27889134961321/5000000000000 : ℝ) • w11 + (-787945641407/195312500000 : ℝ) • w12 + (-357163630160387/25000000000000 : ℝ) • w13 + (-34044978688161/4000000000000 : ℝ) • w14 + (-693535628566561/50000000000000 : ℝ) • w15 + (-86253297550609/6250000000000 : ℝ) • w16 + (-1398241013467923/100000000000000 : ℝ) • w17‖ ^ 2 + (28248297413137/100000000000000 : ℝ) * ‖w9 + (-442633349761/6250000000000 : ℝ) • w10 + (-2863617163273/50000000000000 : ℝ) • w11 + (-141262492017/2000000000000 : ℝ) • w12 + (-883356945793/100000000000000 : ℝ) • w13 + (-4895700069431/100000000000000 : ℝ) • w14 + (-1247181831603/50000000000000 : ℝ) • w15 + (-1610391601701/50000000000000 : ℝ) • w16 + (-954864854989/25000000000000 : ℝ) • w17‖ ^ 2 + (93052078951511/100000000000000 : ℝ) * ‖w10 + (24215491222273/100000000000000 : ℝ) • w11 + (-10925351850247/50000000000000 : ℝ) • w12 + (-40149499457769/100000000000000 : ℝ) • w13 + (-13583178293/1250000000000 : ℝ) • w14 + (-2505528222883/20000000000000 : ℝ) • w15 + (-2762635403851/12500000000000 : ℝ) • w16 + (-18041758577743/100000000000000 : ℝ) • w17‖ ^ 2 + (98924666322259/50000000000000 : ℝ) * ‖w11 + (105190487019437/100000000000000 : ℝ) • w12 + (-32848213840161/100000000000000 : ℝ) • w13 + (-9001164089401/25000000000000 : ℝ) • w14 + (-1508759032283/3125000000000 : ℝ) • w15 + (-2688724214029/6250000000000 : ℝ) • w16 + (-21024259125723/50000000000000 : ℝ) • w17‖ ^ 2 + (33816572696091/20000000000000 : ℝ) * ‖w12 + (-30531505661621/100000000000000 : ℝ) • w13 + (-25259103555999/100000000000000 : ℝ) • w14 + (-24053129709059/100000000000000 : ℝ) • w15 + (-13472529557827/100000000000000 : ℝ) • w16 + (-927624449997/20000000000000 : ℝ) • w17‖ ^ 2 + (55233185743131/25000000000000 : ℝ) * ‖w13 + (13976341838739/12500000000000 : ℝ) • w14 + (2362113054559/6250000000000 : ℝ) • w15 + (-20064345680033/50000000000000 : ℝ) • w16 + (-40704186134567/20000000000000 : ℝ) • w17‖ ^ 2 + (18248595590321/12500000000000 : ℝ) * ‖w14 + (-23702453738747/100000000000000 : ℝ) • w15 + (-63781580369251/50000000000000 : ℝ) • w16 + (1918822604933/4000000000000 : ℝ) • w17‖ ^ 2 + (929847451883401/100000000000000 : ℝ) * ‖w15 + (1833875587103/10000000000000 : ℝ) • w16 + (-11771569390877/10000000000000 : ℝ) • w17‖ ^ 2 + (980516456748779/100000000000000 : ℝ) * ‖w16 + (-61846066291/62500000000 : ℝ) • w17‖ ^ 2 + (11484813574809/20000000000000 : ℝ) * ‖w17‖ ^ 2)
      + ((4054885060303250141438443051106475888214105432841590011769747805039431488062602120081375050363341840167138961/69616072711345902714042973361324285016814673415460107947679980815790724567739231875000000000000000000000000 : ℝ) + (-13228208133862842168337427413660533901951920218976019000593147304266270668971/321178888888199975112432685198027277630724757185743829687213612437203846500 : ℝ) * r) * ‖w0‖ ^ 2
      + ((-21085796697482027910919831436229958939077016095199786502321717574169391168182090625120998420420818917142904741036142097478385959363/420464389605124038909399877347289473639102044094644407728336431887727464085030441375179093750000000000000000000000000000000000000 : ℝ) + (6936808358445246072374624504048149742675878160027941019580672521463101920077628883/195620286735416828751637481295813817064222426520292735639818599622147505425567000 : ℝ) * r) * ‖w1‖ ^ 2
      + ((-11759060487797287887842736524454587249526994563082230561919092883041400914648526284306657443878192676624659797106417348028432691766761743879066874546027228507528978505690343970669695779442455133791/337678739704254828825084327344307077088140742330609502691016854632203766411537380981541489539080055635294387078802802901491390827500188826547875506099699875000000000000000000000000000000000000000 : ℝ) + (164297752768908963386093195292683241669538307733883974563321640945978879515833961707556653611593549782816081060194721200673573243527076258658379/6672332515680990124986929872639159165330358432799384475825740543220134170038555531231993071295439151567734264104473244981851349799009511515000 : ℝ) * r) * ‖w2‖ ^ 2
      + ((-43486479095118632228248577954849001136961710665172500964628329741666249663734320822374479536201332076394117482873957813937700473890875018621321380571691128303369570032888741910582407956711944112210371047052448446116803805104498045547548431/742211311338645487109521018380282274778094073737531058961170712842639165930470449987399517829722633281543111203962872688839490557706149107214480555628693416321382076935687445754891813432475664300500000000000000000000000000000000000000000 : ℝ) + (6213079043983118769495071732275202315128217535471248328000636850053710910472524945883889067795504572346218541037781391431087689594276801998243405640298740330597747095771785499702640679460323126076108217324146517976635265117/149966812376494127118075398791858819154334382366720268393903911122345173187027440788550274306052972258004198352218224535833081786375772724060041354880232728044921146051352057153561698798451276425169838962176427474724960000 : ℝ) * r) * ‖w3‖ ^ 2
      + ((-1172010601356701956153565664849494491356913878626953503526523274157707831919932446046521785152014042080121596412071629101268880314875033084908775119435085210154278735376940285956731891434417263614966483686700994629840344231480784076919165101878970322451648110511808083852868100721276987724941778564442657/12392029839428193621610122709062893631137417696805256177943063061542140781400157120405505956654841723632591200646399411647478406511954851395956298070528304394521530488865101799222518585732934491461530631825256393887802447747634096379254423728454690275653691423500000000000000000000000000000000000000000 : ℝ) + (197838028041353516365862937972510898386132418370459652022231486413916046756026530380520688753495719183241137094540301200746450545040851062395795723890540920783751893953559144839631760718285594059726143412707188044686783991880988722323709219542099546312625476699321979511959012718427075217162861981379/2958255288235212093909947593206732975620644451170454499868217152421708597849337275732479837104557130472832328856727149860764172903034852850807424060070640286256512754235203162469861484281458431279995556361123347440337001709736093280302524358239349568066012851396030265720976892423434708109337440000 : ℝ) * r) * ‖w4‖ ^ 2
      + ((49470947543146734516979309268088249532826202474288407707487298453561526035107089917443148923617384429622916883164070201771549712939341598189154457370442543401256730165339489757923591776864345816457481860836557824207668462879341328704714825197980867510991375995437/595755025945458184132135141446722591482799076241731630624735312637660205693042245378650490464711142053016202648372919500939780272558465826998728408188043128949083855905680413018799192092259117722174583962138269627822600087500000000000000000000000000000000000000 : ℝ) + (-243534717036087285292611004444215068882347481229281364539668417819836943911970736952951112192093167756047523699784218945524202117951370162942082773750534889344615502437460125739786823898970972450688561/4147566791990989883875386842382502774824117506400379446606572602555050287575444032234209767372900176485563456903757913226890677893202824100105540521136961048920624452690578128936528101364745532576000 : ℝ) * r) * ‖w5‖ ^ 2
      + ((499439035656740253849972001643195657899704575359433829368281780277272174613983423571051430892789533233460077140820211694366492394839041151867007025983608174133499788323187084923001569042623919226561240466571/4909525532646667643582362121999081296817228411075293897537792753972207070269375410523020358651658605219810893379587127930062253516526371447275942227299385288590803000000000000000000000000000000000000000000 : ℝ) + (-1360471107093145973215975318501993464289297149501050963837616428780170231560485132801771451427121221973174365057232705516165472498755676869304999866940681476916108092823852173/18913042341393127329331629252777688351147525348712645392974421286431452976108378827022021515138567849732103162947970355704967101042742842325768724616848129109855691780265000 : ℝ) * r) * ‖w6‖ ^ 2
      + ((-12286065624996688205668015086160458681948425322478468317337894170342382963423108009874761258649091550905426714614593478569673025006244991868140888317897697826242536595050915032912835199103352600969801/89621620170118516415055071231941908885104266233161258541745469208694322061133003824171753477962955451022589107062928940546896370892104129992395109561332491000000000000000000000000000000000000000000 : ℝ) + (326396433068558100873361847950084457207708977305949833899797281074572343838680543420609056474527730879442525247920711121726743730540926120301362345032074157/3367133338394155578793964619606590677483074491196352220754974299019547610637931603256774863536509266931370176060298059008654943718788364119371777598752000 : ℝ) * r) * ‖w7‖ ^ 2
      + ((-5474842942237896060958930627615343508245878471179379836932028477082704577346188652502832205770972015254575863867559144207334908277911948464393534039892426853632514499405205139596331732221457492106076533/51369259592254308006121641039509703872112358626004552317633414951988574318956539091336903800461527321528888113872793352551370324290076039440677562270489818181000000000000000000000000000000000000000000 : ℝ) + (253754496169836141660706776387536478814993871515610148717149658239761333340062859650694915538070551022372327678728390026174895564014531154355832919525222163/3367133338394155578793964619606590677483074491196352220754974299019547610637931603256774863536509266931370176060298059008654943718788364119371777598752000 : ℝ) * r) * ‖w8‖ ^ 2
      + ((-256011356412898965314939900617170830407804144670299021909362626596536623713988811857038831705939134938153/3236024926736574060138295966713688898077574497778808938830391125000000000000000000000000000000000000000 : ℝ) + (732150811748070591341983776295101376363538312854302129977339/13087843492019142482437798204535165312942343752549486768500 : ℝ) * r) * ‖w9‖ ^ 2
      + (98925593080385027798616781326887403871395349397928679457409332915411291108919556723349255726646305836252763/72785529292097866494400049041049902770240310497386096765228164064839113000000000000000000000000000000000000000000 : ℝ) * ‖w10‖ ^ 2
      + ((-96556410628107265469036538539410284216239919827169926790182880097753612106975244638875918566812893437238932901714263628423418740799691064856462036083/26993324904867393571007255068393423571416667137312779091819181400860747315409142796531980609759498423561323000000000000000000000000000000000000000000 : ℝ) + (2797721641719483608656804963198629291029641186815258394704651599137635769/1106099982021752333322411647205173480256473293383272756693573112406957500 : ℝ) * r) * ‖w11‖ ^ 2
      + ((-2537047973258588986430014240025640587419023788446286294916584165399570021535449436042677694934632130869122074534709274549094439599354667115531287059408476611017628396872899356783310657516993997344345245908654354033293113431458688106336479/25972465180003284748113215703875347679274539810367100755459223410562019520353100172400012338843155179376092371126057930973638977147395501697826723019125014183012034812040057389221465061544198107000000000000000000000000000000000000000000 : ℝ) + (10586494268715872923882583098188912868820230059970219954380293127436427551092380950673767836806481614482813852949301274734730883500486599940022234107728459791/153268049183876529418104683046937761210190793650728162426437927055205148553244547890882969942503623291494597962653362195064767312039451571403125334904160000 : ℝ) * r) * ‖w12‖ ^ 2
      + ((-3240148849851602689848891605792520426235822225189130123014867210168168278053057872392354863867518987288305220655143923569327942340920572752866036332852479546842879136363524546578350469785160629155304105562167148029615584978308746787766772075155292484967802027382734510859462751834203070147791040314105466978088440735212459712271054153692474085167025896451874597/23218456472330612975869993172467905414973524974005804791186626384450125304318243345389652403136932929781416733504721300176289578790403951183325605088260050581021980323191724977884880900028339090672012500665323835397504247326992408819478434238760876684105964067011138695703368222538138514037195161864061689002477008353000000000000000000000000000000000000000000 : ℝ) + (11696172849035812710042482725774881006203401761899056386489521987269424961596794201274663167472877443663280465397805392505078147271488141623886960961448575334781805927344182725221559397699740666669207325311087256362120471372686005455193252385395058639471895659176516551886770195636296783406228653/118529683733740835631610486688758708370879663897349649431928601811401174433111592978306778112815327493737940709356257699359071190957652618349471231921086894984502326655562904999703854351663921496279425633475979796681685377907942512772303878455936348272022651658367341720812650510332517900720000 : ℝ) * r) * ‖w13‖ ^ 2
      + ((23625204823933879369816134771708522948283329369455861717016693772156987089621069557945957948548564853120314030940619547994342373586803913902674122352487422183007028728045344949462488660923114603215530898521405403566258027/881845040980145855277818956411147837399774435372580042585641135003628606458094332850431309646427248789951390549198245766277244982981855703122228829860484827143557176041509734484750000000000000000000000000000000000000000 : ℝ) + (-2973803762273502021573707867734624913752750167223934289670941584450907471198942805422633370531736306178820822161008319778095212772982109941277948395853582961000803299/156979909292686186393981151346324351055944828064137207421814899752207147928695681145003169746169360994886934304413633832045985177126620726646598504704917138586512000 : ℝ) * r) * ‖w14‖ ^ 2
      + ((-3079048371239953488879582935869636214152825283637634304599746556563200451737230800452497041909668130899674013133741837664643318394062699071060158944879322038720751991275196138122027155054977067795466841/40116224848293871687012017228810945069155901353818155477773494705305900070473732560793652700059906350239458876872927628723211775230467916727194974632755013513000000000000000000000000000000000000000000 : ℝ) + (1158871525470224847765547399540084249752296853618998936568839111544206444773043948098972574288433084386859829/21352748047455953481457865078887120791193842018630219531463806159461695350136979563548416681976310137851250 : ℝ) * r) * ‖w15‖ ^ 2
      + ((-238433258285305506887080622818193792006744645056058761471837629065808749059770484131875097930984327619166180500160271294727127468594527545622855245916334910877931141205645371826246202853855983860014926041348159123511690281168452509559463213305500271143297561469095215144325571/1904783692389457761257863244068222617945627085763519746888736663876912930812766503501326805870324292025654685978842392100702526670711072828109066736032334196552447252338962172111356467907022553457299233520442721380830991459767366199000000000000000000000000000000000000000000 : ℝ) + (2504225646843854494428686184460494805641273327990915932787595025147199173145156350280116924895664209599984232422733156416929195476970045376126736610730904157028432369237781910819776426292808569207/28292233517668991709424938062937753850400116073012303436922779432862191372799299414851970467481841817002004954286250171882271984298428392280769278196435157209677036356555529671416963416336880000 : ℝ) * r) * ‖w16‖ ^ 2
      + (135680556127872662452173184780878256909266725052837452169145638612137/10418736877292124499240393586700525000000000000000000000000000000000000000 : ℝ) * ‖w17‖ ^ 2
      + ((210840515560559270422904537253144898920811293797443892489730909507819/3304166890692348278237945326116265327458437500000000000000000000000 : ℝ) + (-1780906797767298171454178633146144222189433664009721492012029/39469724498818847228258364828882939366654429606066523578250 : ℝ) * r) * ‖w0 - w1‖ ^ 2
      + ((523984410805897681698091765559/795781250000000000000000000000 : ℝ) + (-761659/1635878 : ℝ) * r) * ‖w0 + w2‖ ^ 2
      + ((-3139377807511736289945606224417/3183125000000000000000000000000 : ℝ) + (519572/745025 : ℝ) * r) * ‖w0 + w3‖ ^ 2)
      + (((-1718375446847300475688652493438527/465080625000000000000000000000000 : ℝ) + (5793671683427/2217578832900 : ℝ) * r) * ‖w0 - w4‖ ^ 2
      + ((-2003979875251295011614634760524589/465080625000000000000000000000000 : ℝ) + (1965011665193/644933627784 : ℝ) * r) * ‖w0 + w5‖ ^ 2
      + ((207624812998260509452795311118291/129736875000000000000000000000000 : ℝ) + (-980771/866696 : ℝ) * r) * ‖w0 + w6‖ ^ 2
      + ((-28028977111275507095023303523467976213336041802024001594127948444253/3499258487000535510384143612184771080520468750000000000000000000000 : ℝ) + (1593061302161167148025013090903371616052492243337344735307885211244423/281265368331660652234438576040030308241085299400082461273534934464000 : ℝ) * r) * ‖w0 - w7‖ ^ 2
      + ((67513999757382960846368939864229012111777315913898970464987823/8428739147506577039064991189341819453125000000000000000000000 : ℝ) + (-1593061302161167148025013090903371616052492243337344735307885211244423/281265368331660652234438576040030308241085299400082461273534934464000 : ℝ) * r) * ‖w0 - w8‖ ^ 2
      + ((9426412226844169411948821999174370448385781343459030021676505140376803003973831849/1066943762936343137155255288413192824424647588523055986562500000000000000000000000 : ℝ) + (-1777461335429674255829721296330168374118992330282477091459/284518336783024836574734743576851419846572690272814929750 : ℝ) * r) * ‖w0 - w9‖ ^ 2
      + (206312602957217209575113/30862372105625000000000000000000000000 : ℝ) * ‖w0 - w10‖ ^ 2
      + (20026255149267693747449/2333838601875000000000000000000000000 : ℝ) * ‖w0 + w11‖ ^ 2
      + (2111489616546232271827/292386225351562500000000000000000000 : ℝ) * ‖w0 - w12‖ ^ 2
      + ((476401582343154737852260718466936064900281420117497937685011521194903/38739680785927301851559793149673415500335625000000000000000000000000 : ℝ) + (-200/23 : ℝ) * r) * ‖w0 - w13‖ ^ 2
      + (22967270483311524444487/2243477805525000000000000000000000000 : ℝ) * ‖w0 - w14‖ ^ 2
      + (26695411361908210851371/5053679412937500000000000000000000000 : ℝ) * ‖w0 - w15‖ ^ 2
      + ((-1910647020494975626959311835276725561767461651752391891631227332203800662739148268659388114490409/113717456194326979132402260611653269448136450004519667765484568571719375000000000000000000000000 : ℝ) + (160221548060156282729037419742792854882/13485982636010523262503985902946911125 : ℝ) * r) * ‖w0 - w16‖ ^ 2
      + (78061716313220743/32251484375000000000000000000000 : ℝ) * ‖w0 + w17‖ ^ 2
      + ((338809637950834997332845431614925144847295949762737415249298015828744778462653/60093037234544094317514127695790201632812500000000000000000000000000000000000 : ℝ) + (-2514633577055714025660662875168550045/630751231103923256581598596672207788 : ℝ) * r) * ‖w1 + w2‖ ^ 2
      + ((-28065206108329524949791514988610682525217912841/18405343750000000000000000000000000000000000000 : ℝ) + (1529825333559/1418837124088 : ℝ) * r) * ‖w1 + w3‖ ^ 2
      + ((-14666771103190274709287930390624128410296678764451581973096873661109170822657/57993758592470469740781396920691116281250000000000000000000000000000000000000 : ℝ) + (216808104263397841280353805212404671991229431877144/1212375780898593205488915807090163854258655492214271 : ℝ) * r) * ‖w1 - w4‖ ^ 2
      + ((14007836879092069843359244054765980828457830567/31084156250000000000000000000000000000000000000 : ℝ) + (-346714192772277343/1088064460937256264 : ℝ) * r) * ‖w1 - w5‖ ^ 2
      + ((-11213198254989938605408745168859028446689229/60593750000000000000000000000000000000000000 : ℝ) + (72139438627/551297580194 : ℝ) * r) * ‖w1 - w6‖ ^ 2
      + ((15261920878629863809963193574310018551721637/15148437500000000000000000000000000000000000 : ℝ) + (-34945957082/49053565365 : ℝ) * r) * ‖w1 - w7‖ ^ 2
      + ((3798167239058329623225634773335842055087/3906250000000000000000000000000000000000 : ℝ) + (-2279738899/3315782680 : ℝ) * r) * ‖w1 + w8‖ ^ 2
      + ((41897015989071806508052591416016159844055231369179663732901723180350828269927050588371636933/2753687510804581472036481929523545203181354432775140625000000000000000000000000000000000000 : ℝ) + (-2694710176593491231/250471676487308420 : ℝ) * r) * ‖w1 + w9‖ ^ 2)
      + (((-449665778447572212075544853487946285594670972327962978202078882078607167981401/180714135412750397167629862920618356031250000000000000000000000000000000000000 : ℝ) + (187489949318365499558691049761854486/106560261282221546444641416003842115 : ℝ) * r) * ‖w1 - w10‖ ^ 2
      + ((80185023341913529401487083398370420848386796078109645899248516325510392449855124780180738673573382221/32225194490699894677562173092917641594871505493377901135532718750000000000000000000000000000000000000 : ℝ) + (-187489949318365499558691049761854486/106560261282221546444641416003842115 : ℝ) * r) * ‖w1 - w11‖ ^ 2
      + (4423193264271275782129716017981861591/177653907806640625000000000000000000000000000000000 : ℝ) * ‖w1 + w12‖ ^ 2
      + (341820437586624205876860216211575764707/27674814908343750000000000000000000000000000000000000 : ℝ) * ‖w1 - w13‖ ^ 2
      + (8853331600804266221135424831499/422421250000000000000000000000000000000000000 : ℝ) * ‖w1 + w14‖ ^ 2
      + (1435105009723316584957493929417749/2075135978125000000000000000000000000000000000000 : ℝ) * ‖w1 + w15‖ ^ 2
      + (176402650578144867787292484276476149/51972844656250000000000000000000000000000000000000 : ℝ) * ‖w1 + w16‖ ^ 2
      + (33333002981107218165680277/3906250000000000000000000000000000000000 : ℝ) * ‖w1 - w17‖ ^ 2
      + ((-240649288121725855235669031388195688364137332756681788867704330344649418929754717829657221787752453790346664043719/121998604791843075002569308854553194777771601757670159416950033485822836187500000000000000000000000000000000000000 : ℝ) + (159357775932059162993478899947821005058924382317842271716987962195093377402148033952483/114250613402289422172770963911414476409605774501573364411242761214956689106738441153280 : ℝ) * r) * ‖w2 - w3‖ ^ 2
      + ((258658709736643712670502895550499773038204352590526720793126920388489866455813381315786782425337408648990829299982977/42811750393553571879901621863239807111415610488801612342596105750844949674917500000000000000000000000000000000000000 : ℝ) + (-375886586428452650607355462382554686137971985305030479203908318952849673852040130823780769/87984810658754146769006323702811451571187580687059802677207719637260071709689963624144384 : ℝ) * r) * ‖w2 + w4‖ ^ 2
      + ((-61054513399402662207498830855640337157756255559173/2773490188562500000000000000000000000000000000000000 : ℝ) + (167811407534759/10780659702359712 : ℝ) * r) * ‖w2 - w5‖ ^ 2
      + ((1111481457735119202156315393734753262005287158771283/20102862342375000000000000000000000000000000000000000 : ℝ) + (-6053228453/154830936058 : ℝ) * r) * ‖w2 + w6‖ ^ 2
      + ((238345905313016708770438273116726104605619281023851/9184331910375000000000000000000000000000000000000000 : ℝ) + (-1340/73023 : ℝ) * r) * ‖w2 + w7‖ ^ 2
      + ((649087602541634031269192347059238239052919743/70482125000000000000000000000000000000000000000 : ℝ) + (-225/34552 : ℝ) * r) * ‖w2 + w8‖ ^ 2
      + (4387333183803124030292366367/125000000000000000000000000000000000000000 : ℝ) * ‖w2 - w9‖ ^ 2
      + ((-15793567254239122281372298827878429933717729249735699148403107720599388373109/5018547225931792455733082512620735375000000000000000000000000000000000000000 : ℝ) + (116248518100999276513655384534077/52239643486838191168270141280716 : ℝ) * r) * ‖w2 + w10‖ ^ 2
      + ((521535295904708438494076106672040391076742714209792803890496280998423582104749084307621099888620206399944137589711238853719149022547001763278599551/70020073316298005474790616062186293577546317487398787126071577596093041142696120796611695489167233333639625000000000000000000000000000000000000000 : ℝ) + (-533259804170385879604134237419769293339820911894390482785963045819031331116593942985574150879687898294658660265887/101249456908125785442734767998943301659553990756424722484527969336735744218745622648028490826231137352648027840000 : ℝ) * r) * ‖w2 + w11‖ ^ 2
      + ((232130117743727749337788514885938382245939169630639899091116693609810091372233791799995316408620201586155436376240978485351372020883495003675386079267258026816229102688628074396550828340641081678818947356187487/53967073226356116585968722371348136772648382736589634913579512479048082766702665292131103429430908590003979633974719212152273826472064390724021866918218420051277499522125000000000000000000000000000000000000000 : ℝ) + (-19811826024164410587921738493566418491438769511180001095845881188147699716270107631958261747009624793580000498219859686880898173675138091825191/6513836862212410453872822940731334370631551392823522833133496987771289312394579939829438218577933228220078899337982592413778030904765053120000 : ℝ) * r) * ‖w2 - w12‖ ^ 2
      + (34821728107575253385078921383816708303/3848726614562500000000000000000000000000000000000000 : ℝ) * ‖w2 - w13‖ ^ 2
      + (32671121132551352892296574867482433799/1085902806453125000000000000000000000000000000000000 : ℝ) * ‖w2 - w14‖ ^ 2
      + (3452909106988856746825405231057083319/150664783218750000000000000000000000000000000000000 : ℝ) * ‖w2 + w15‖ ^ 2
      + (188384415519856101729731110234437/47148687500000000000000000000000000000000000000 : ℝ) * ‖w2 + w16‖ ^ 2)
      + ((262068717005557470386080594941897/19169281250000000000000000000000000000000000000 : ℝ) * ‖w2 + w17‖ ^ 2
      + ((1946112811940151474495880969685614922662943577003483826283603967520860424970979504993896613831447523872350065484498117946504160744152814162458768501634271364627/65458664353014343988189627220135950764374281906084403491526179785882007643262171878432762908298586053339385410015254750000000000000000000000000000000000000000 : ℝ) + (-71690156952775322579039792476086794316581417288556867450104912170827004195256140104635386900600660358156869901288582702545747181/3410151369038855161865008100875386215356481475656172698792540889730451709823468032131927937257947920220791774938069111547302400 : ℝ) * r) * ‖w3 + w4‖ ^ 2
      + ((-240316433617191459793952693277321843412135806752343115133629294689314288566101222582606711311717760554375797112590891378646051886074172747188157/21748298204344592079584691887508882850552989188212796119851203801595544419075674398642241007791830599250000000000000000000000000000000000000000 : ℝ) + (2035141986603567458102012856354361775849672042479832547784002523830282939287268267579423667002167996011/260466288137910624669560283854273253016146579518878310426966483389274531902798644046100411926136928000 : ℝ) * r) * ‖w3 + w5‖ ^ 2
      + ((79838953607072778324250272122346733686292312991505013/195105320513500000000000000000000000000000000000000000 : ℝ) + (-224516168579/775919911036 : ℝ) * r) * ‖w3 + w6‖ ^ 2
      + ((-6395834582928068436135736640484617903014092085894103/17827431641900000000000000000000000000000000000000000 : ℝ) + (552249786423/2176918205212 : ℝ) * r) * ‖w3 + w7‖ ^ 2
      + ((-16066898319056432773617405112457659230953035733/56385700000000000000000000000000000000000000000 : ℝ) + (244197845659/1211975267000 : ℝ) * r) * ‖w3 - w8‖ ^ 2
      + (5589746256818749025448020579/100000000000000000000000000000000000000000 : ℝ) * ‖w3 + w9‖ ^ 2
      + (30576928865364921925606159887777919/190979500000000000000000000000000000000000000000 : ℝ) * ‖w3 - w10‖ ^ 2
      + ((-82544342869264189986244424605785356877486666915888550178456867139485133179420609301163/12594295519130699549553539042003247634465764500000000000000000000000000000000000000000 : ℝ) + (12412837671675875178535858108468781046150436707/2678382747748294790009680706827078661047313920 : ℝ) * r) * ‖w3 + w11‖ ^ 2
      + ((802842510981738999843410691517926768790563217091998761364685846497874151101347640631961971072218029132888956665374578142087801742752231044595325383682483000678927209953892254225846159303255944756516445248873422386383/38878996989012254266474911640474465185141053257236292057498461441724560764582141755509853750913865338532600189252738936828578455730067627375224607521633505145786711076540368500000000000000000000000000000000000000000 : ℝ) + (-21100747258010330956644587809439459138961732464339487409521494927147326803091727878960763658390360547968008590576471998610256459334436271202296217959683363993/1445098749447978705942129868728270319981798911564008388592129026520505686359162880114039430886462733891234780790731700696324948942086257673229467443382080000 : ℝ) * r) * ‖w3 + w12‖ ^ 2
      + ((41292580580662379295479871131753395133809338569768657565649699754525374356828282498328455127398512912326369973207319713654429193550154236808224441668499226320432777476520946208588989063/2929451707291269159454508224733494758325445433101440928110210245796903217675997973970913707957202454167157877318263897881597519330712162653792750000000000000000000000000000000000000000 : ℝ) + (-4405831905511871982668593022733950844531884188176568824571146680681354880264136518235676939584690191917161259835065287/442035591979179913574690758743160815586083648007133618459113783630802888660367001430689738573046655012310067488470000 : ℝ) * r) * ‖w3 - w13‖ ^ 2
      + (176648696474100863022691159905392692461/2848576343445312500000000000000000000000000000000000 : ℝ) * ‖w3 - w14‖ ^ 2
      + (3320614587622212371684655019357626441357/23463990688625000000000000000000000000000000000000000 : ℝ) * ‖w3 - w15‖ ^ 2
      + (10362191259801300060934470256501659519149/162486083827250000000000000000000000000000000000000000 : ℝ) * ‖w3 + w16‖ ^ 2
      + (14754273550675175789106466384916333/118003625000000000000000000000000000000000000000 : ℝ) * ‖w3 - w17‖ ^ 2
      + ((20531655006844403522202835544543747881413220419250175997089677865217930386364026659404768544656711723477380097390089724212772937242953910308537207262564715375165916603798711522013869912273153445146989511/1428591395332063578686767953101181081053727862283252065644752885811309672938554401127795287359403091700334872914278213105220528712625228135041312785571758000206321875000000000000000000000000000000000000 : ℝ) + (-53455242163377704848872355473478032176623184837974033947637998951330367160070600100146408181116372762155826824304574015864041195705784853252725344420815345898221135493597970955573727135036830860048347/5260043926110620582974713683157023959503902437265967137274516906268792318465128621536455661773161677733474045884256433559443173188734079151918812946009725109961678007165470565209963094168423216192000 : ℝ) * r) * ‖w4 - w5‖ ^ 2
      + ((-1136864129249923014636670655654133302259710844365787918671179776194102947683179723070077710539765435460902918624895564268843706280720372784807978708520551907489622901448466759501723069765572736249125583/119649321107230324995412462916405755378006728707421651998334527250157887140774147214179245233360793441224797488120147737839927726468460919700151299317772209288500000000000000000000000000000000000000000 : ℝ) + (60113585762462469606055728222037271747123323278708095850482836128213824325530547769019601499568481361822979417306642346429622639895828426872465920256979621872871197/8947244537462939609197097373264841092983682843853837883775307271994594111769694126423648944111535968726408750924691388182026402296990014792843142676019376664051200 : ℝ) * r) * ‖w4 - w6‖ ^ 2
      + ((19154549107635293016292854927037759376880565702405711/23308085018500000000000000000000000000000000000000000 : ℝ) + (-22322201687637931/38413748255485872 : ℝ) * r) * ‖w4 - w7‖ ^ 2
      + ((968740942584158462716826027258278238115939506261/235279500000000000000000000000000000000000000000 : ℝ) + (-91895946855070871/31563691376002000 : ℝ) * r) * ‖w4 + w8‖ ^ 2
      + (8634266077591286121619530809/100000000000000000000000000000000000000000 : ℝ) * ‖w4 - w9‖ ^ 2
      + ((40478152338202144860184152826013385610201040801862177458578026501204108981550103633/12862294873451980646293373123304578018090700000000000000000000000000000000000000000 : ℝ) + (-116248518100999276513655384534077/52239643486838191168270141280716 : ℝ) * r) * ‖w4 + w10‖ ^ 2
      + (2215655770270531793568114461201929600049/421813216390500000000000000000000000000000000000000000 : ℝ) * ‖w4 - w11‖ ^ 2)
      + (((21943338427344679431650504921317853903639553743204290564510984817491653371133861347115048974834497701549546016057294173950566184940870968173181497633322051397496201730379215181051912518581003261199437857608804210812067/2246942212480798228046454260912590506436055685729570744681663655885546808098746894150861658248567171154858154031296662236229488841803199711744072209348237301824545344630793795940000000000000000000000000000000000000000 : ℝ) + (-77727005250016119363759014627874195773023919501160319922926792685535937484315301443130818153659899356022942193328049327402505925898514977434817647479753456211529048823617388790657743809629687093153878450970013408337/11255793968205185651415107671322921067819826765830709125950550120179063426995708122970959890569934538046893648731805725879992010505630950101792322232752334171837422564701187790936614884246977011911846821549687840000 : ℝ) * r) * ‖w4 - w12‖ ^ 2
      + ((804453714164260676442354889940224132572639075731916827753157555966593077560939518329879946498048597487447679153567215909772659157438379529411538589123446982212114281703372777585811894992510339713935792321042152209186799993645938425711094680515713061908042160964669224489087823525041829023537010363996014872334971026839491975998775677072719/26065198611228685554239010055489517011220459154067518557225073790389585000038035547331577096938225323212004457248504835077417461072087791161412029129268295141461733905300291609406894927984981959589040625760995865372857205094552861626150905311868488512434538230661428512949123173283999144818793807453125000000000000000000000000000000000000 : ℝ) + (-45402171388764138627752397033397202089266522747155417809443948980527999223155455218862088696075338020520804497906760765704145124823938954914844142945295352725314639419400293522582742146985183803346998227432605450631772381499495405930322391145216766499610830575744272737528927710623347528695308953561565870174413/2080422772471056329864953785845749164795255677037927041782337133733280979892048389636588576838824762463492896728741876483283871828536396026971141667028219885136001164170448249648430794452777230469691668130376311144455300932884621350830538471393292904753289884054055219136000608033373654092527356063170316560000 : ℝ) * r) * ‖w4 + w13‖ ^ 2
      + ((-135475001486536299961444473405778272293770307891835648805075520739780043780126396804201810427409827139256033559237738074752848646913854909686680020641326255755482395074088968891012669991851726438505332724811359817914860553581581/6232072980285414673602293729589867039383264233878213341831719414065632663032819729565395842587824398385778037625879242683698723111891499918370857151993190367878503963235955171556606873375000000000000000000000000000000000000000 : ℝ) + (16101546199931932546162961946530080893495310211296769674096716869802260107015590848248398064194110089496303110441018002426308927926385862400230111573011084150067146713406250760957421533399/1047504618180879622791399603299029725242836799780588971954664798649939009215287158070121776323026724507558795366604271136793237572011700491917100569144625442548051433248638079716574688000 : ℝ) * r) * ‖w4 + w14‖ ^ 2
      + ((-193165103116079618801281200844249601246347645174514244071170675737408280971786607460843389120928554988074495745484410895300133684693941163833624337386464127660132818139238375237806010943094959224033/77082465916521782296116299196594569373051732056756893987559632342105107743703308232512591019696976175687398567559573709603858135310913631746794206133884812062500000000000000000000000000000000000000 : ℝ) + (29157237809453382388352034232161029324610685278703414450104060188475853836798614282830742647217568684503492218679627987846823271/16454637008789544756409780411323683230001910123994024008520154096513946018377097979953847971943371886974558714686388279627478800 : ℝ) * r) * ‖w4 + w15‖ ^ 2
      + (156207200171147825895910051366704384463/1623468888150000000000000000000000000000000000000000 : ℝ) * ‖w4 - w16‖ ^ 2
      + (2315005177920921986366359091684363/14126625000000000000000000000000000000000000000 : ℝ) * ‖w4 + w17‖ ^ 2
      + ((-186224394699518931066534602684859469872996142623386927915231021761050846301868962116106236852234467540227286703463359903959972984828341049551603413326549335222050377871945629846086295576442434995038037/11435016702555811945948510441894256341487822557119551822684651788476627908558834582240906887104411494382789503526634166087265820012137290693953853780952588766500000000000000000000000000000000000000000 : ℝ) + (5127011701544652323301461217900850950852887321557876189788149911117960498207007446516383798097435320585694581205263752178719617871811890434049203293529207/445224995760098920406252808201509388304641508627152008427879646162337554743330003591555820159334048707155689495716084866470259758096432620158864562752000 : ℝ) * r) * ‖w5 - w6‖ ^ 2
      + ((60085174916841398495586334972246386503563984060891993/26941065601000000000000000000000000000000000000000000 : ℝ) + (-569228592214158857/360951743470958152 : ℝ) * r) * ‖w5 - w7‖ ^ 2
      + ((-2582490121162920598176608751710588510312784849547/470559000000000000000000000000000000000000000000 : ℝ) + (451240843186810175/116278337895452301 : ℝ) * r) * ‖w5 + w8‖ ^ 2
      + (4514530791873615135388806797/200000000000000000000000000000000000000000 : ℝ) * ‖w5 + w9‖ ^ 2
      + (5031448816585908352053425295679693145983/65207633386500000000000000000000000000000000000000000 : ℝ) * ‖w5 - w10‖ ^ 2
      + (2699160157106311839634952940021957/18393560000000000000000000000000000000000000000 : ℝ) * ‖w5 + w11‖ ^ 2
      + ((181930762278574093488535449090889007604206759265994350582165242268372570635398156247327539183790536025432242998626753389607099658842703558122047/27638220276815021803559907885557167683228556757908851905981428299731524089715598462740177420645161536212500000000000000000000000000000000000000 : ℝ) + (-28178022683857121469308587869040037542313019496580902853628623229576865254627687819334254928027792621/6053819206626901559430236586285932695727814770150504640408825886025825746928134244868762434237536000 : ℝ) * r) * ‖w5 - w12‖ ^ 2
      + ((-67839135733853433774067161772160598771284212489937645175766523757505507271231599553426253117486131924708079780450450516726218855273186588468999052890698755215987772910994367110824987761052919349600661639/9957679282135703788154741137677661726398308860972983465467727781351312999668238259097728470841569781423619812416061460857699269009523081949319128330213224800857000000000000000000000000000000000000000000 : ℝ) + (10844281932023494446751825653207579245809527138282483334160629613665773565570468302625513351714815211994655794760791907791123946147743778774049042696911798731438143/2251093975728992010915978591550293772311265697960067999028047862014766319241146248853373082463967666666525622155133023819282866627531192720712539376238912868443200 : ℝ) * r) * ‖w5 + w13‖ ^ 2
      + ((-630448992685243931630484701784722124627791700543470677934637280596397191142400807039546261990656616810562926949286906415034855499826473905880327318577484296913526355474316410471144338675402023919167873762185997993137/21749308403680386330894009450991088343380271793107651128244118017875518850541439635155012043840959043567996214972196880837729610622987675899075860656192181844623263119448373000000000000000000000000000000000000000000 : ℝ) + (2640891528999851899449065642845968612319693793679847212507489015216730472513476496298421567141807838263478003114609309030888884261081831924796611942343224480049071228727342861092662737203399/128843068036248193603342151205780656204868926373012443550423770233942498133480320442624978487732287114429731830092325349825568221357439160505803370004788929433410326289582483805138686624000 : ℝ) * r) * ‖w5 - w14‖ ^ 2
      + ((-13509398021492098961963917185749642339024148280075016766960848561868649485374490392457381044265636789101/866444828773833039259697246812662710540930702425986457797086906250000000000000000000000000000000000000 : ℝ) + (2859533222855737242712301744251/259367204551542460050389974416 : ℝ) * r) * ‖w5 + w15‖ ^ 2
      + (16509808437359133039755655302690313829547/417407335033000000000000000000000000000000000000000000 : ℝ) * ‖w5 - w16‖ ^ 2
      + (3355473097507410868628754885897313/492690500000000000000000000000000000000000000000 : ℝ) * ‖w5 + w17‖ ^ 2
      + ((3356669822626863180360037688691709154580746688331730399652827295188263151768091760255886389827009301406889367023239620568159333327202384624525936861036623857345963269030513486277901643827/810435682403183747350956170236884959150815094927300087792913673850355164881852833225048827246242650992454407531746557892867616522602814177458836600000000000000000000000000000000000000000 : ℝ) + (-17663434372343759694060635663573704213905039015244645862115936444862545616494663796090904192011627927002680489631376965654785486075492581187106558871/6031149264395786026797813359902399696006065822714791351017031991444503552609137363535247086483666239943846753724625547109712495051927919460158784000 : ℝ) * r) * ‖w6 - w7‖ ^ 2
      + ((-100680098691569835036424534892662085768418650635081496239798024427874803410451181384368030220798195783901095342263657432877111434177256743367639564881319889925758237241614916319308241012623/4052178412015918736754780851184424795754075474636500438964568369251775824409264166125244136231213254962272037658732789464338082613014070887294183000000000000000000000000000000000000000000 : ℝ) + (193578669880688577279675606296570154529570988992683227179493203399797756105573928505613531105552943387439784399686438543496650819917865123961730637/11018371855759816423176529484462896160439343602699410634054143503085085302383179956324749318893556881403127433834341612173073768417083763299776000 : ℝ) * r) * ‖w6 - w8‖ ^ 2
      + (171456135358695324848249537301/1000000000000000000000000000000000000000000 : ℝ) * ‖w6 - w9‖ ^ 2
      + (8032885615667173535424684668037293262409/70588218059000000000000000000000000000000000000000000 : ℝ) * ‖w6 + w10‖ ^ 2)
      + ((42491851460210257145907885527768521522273/392689086483000000000000000000000000000000000000000000 : ℝ) * ‖w6 - w11‖ ^ 2
      + (5564332185782165716096164856292829/19529480000000000000000000000000000000000000000 : ℝ) * ‖w6 - w12‖ ^ 2
      + (4989675027542412603312078583874639915113/40124855749500000000000000000000000000000000000000000 : ℝ) * ‖w6 - w13‖ ^ 2
      + ((-68639035720970480329262106616707980172245651081933729460579293747959892312327294769995828616421998964400690154803221948797875176336357869838696772335077680766033396818227064596732089221905496211611/9469112658724931178965851289671701168581728751914321905862264180056537974443289216446487240764695986468621292536169834460723871616372340381404019951999429837500000000000000000000000000000000000000 : ℝ) + (73000895919241429477210002592122734170764716106419450971607117786177982385159590346848354400901023224186061979137036863509626774526257/14242338315609413526449477711406163147838103044531828841461230463011771257449322851740789057022370642310199933819880068721823680144000 : ℝ) * r) * ‖w6 + w14‖ ^ 2
      + ((-226156979884324906679383342561306980182746412538131118802987568240851275180751365845515176963065149103939471197130043402986154473524495796978306320573607576324310421211604289005265069963241938447/4143273955845539255634447813581175931325866040038267967912487292974742365133625016480406816808278663809417092711058495874751906527711284087354938528875650000000000000000000000000000000000000000 : ℝ) + (3770866880140567742843365815175938220894637072342175507376952473094485049574380426795772684902188923228738877669372586559740401337779031171569213/97698940294689380296746076247827698029454806841926376115017212902759710569673781063100268239338831032534345028183541460437267493252870879930000 : ℝ) * r) * ‖w6 - w15‖ ^ 2
      + ((-3011674280481880332598382822633264329033086551635502224711181397929176459526902382367058442501729114853785300944467414654661782517881852447952276151597763414838757909094727071434148849679673350988528231365731310914964543391747741335487508162781313980659991459153772601886853971/78040355498496839229985776760934743391643462331579543037262997302746402008269769714387054837849070745286768184292773871959230785797899502712460666383361595379970109363560608330487720851963481211283634109884403067595130227989790917124500000000000000000000000000000000000000000 : ℝ) + (6866300594219745141561564052851931586064891183036838552944159809002401223065491975919176875187764395437390017099475011723959747293839410359433659978938402748804622765852212240988078641337018044150311998388661863589198434667082828420771967134588953/251622254309821277290528642339119402486555654052642754028562709570082625992252148982684564535816547228577059474437625794154570500775409693221140276169250127248189739581108565100734669382093539000523230189687885630208977355137442250633896185840000 : ℝ) * r) * ‖w6 + w16‖ ^ 2
      + ((-10934337678177909248373032331041846741985275122895949267068381290447002971497/1250474305298397300445280107210809750000000000000000000000000000000000000000 : ℝ) + (402852951852146055837888050435833549385361899101597844527723850837963/65154413319142023859078310327818376522867673380459463847400050770000 : ℝ) * r) * ‖w6 + w17‖ ^ 2
      + ((957976139554124822749241643168280937716397755525552754785868678689788857503068773/18015928280302674883959326589228477319500000000000000000000000000000000000000000 : ℝ) + (-117420296816708271154723737817692056156146169805343010054443558343321381123719782257/3122914713133582710247241067018191533660425145926900629521300986280126562706726000 : ℝ) * r) * ‖w7 + w8‖ ^ 2
      + (120432204495579940880606383891/500000000000000000000000000000000000000000 : ℝ) * ‖w7 + w9‖ ^ 2
      + (13521870689231922768495237116193904881997/62195952813000000000000000000000000000000000000000000 : ℝ) * ‖w7 - w10‖ ^ 2
      + (43731310357813101134724105803474667/197681500000000000000000000000000000000000000000 : ℝ) * ‖w7 + w11‖ ^ 2
      + (5415934681634329386011503461083829287583/28519856735800000000000000000000000000000000000000000 : ℝ) * ‖w7 + w12‖ ^ 2
      + (29242025494679729993283457586256639/726233000000000000000000000000000000000000000000 : ℝ) * ‖w7 + w13‖ ^ 2
      + (5822671564088399665179300642268411766589/21698887513000000000000000000000000000000000000000000 : ℝ) * ‖w7 + w14‖ ^ 2
      + ((2691072018790538783201660634134820495056122319956461431022943129305356384448119441/166038460670718995483164353592861590167250000000000000000000000000000000000000000 : ℝ) + (-825882492740880467399060232950864232322579/72063713121210699535837306356913909278000 : ℝ) * r) * ‖w7 - w15‖ ^ 2
      + ((3557584358995442158042468705442176097512880540606022730548711086621327234696621647939190548483772925419208282072023173544327419563833120670719451877374490552500574324658759681/85922659556787311040990178808734998468767508682419060684948511592522488246286340037305881745673257737660531814718498011135895897632600000000000000000000000000000000000000000 : ℝ) + (-545497081480362078455232731263136147391890580153992352991895395068761291469015690372648519999305421485933/18632019642902540594762110803240061717974107652284579476704990419050192523709012684315429272604658905000 : ℝ) * r) * ‖w7 + w16‖ ^ 2
      + ((-133283999670712576437258830943794495406416672639166411976990229841758026843900410993488688773278121/5289682940437619467724935660648490403031328867145558020493600000000000000000000000000000000000000 : ℝ) + (1160852967807262516779991397431807487163462262029429287809877367642037/65154413319142023859078310327818376522867673380459463847400050770000 : ℝ) * r) * ‖w7 + w17‖ ^ 2
      + (21133557223625712798853235811/250000000000000000000000000000000000000000 : ℝ) * ‖w8 + w9‖ ^ 2
      + (379043238639825877530246532946208777147/1443846019000000000000000000000000000000000000000000 : ℝ) * ‖w8 + w10‖ ^ 2
      + (25268074601729180170250528570901103997/112278025125000000000000000000000000000000000000000 : ℝ) * ‖w8 - w11‖ ^ 2
      + (1781626912870460009009436908912721159/77141279000000000000000000000000000000000000000000 : ℝ) * ‖w8 - w12‖ ^ 2
      + (756355672619777269798082317324445641387/93969785293800000000000000000000000000000000000000000 : ℝ) * ‖w8 + w13‖ ^ 2)
      + ((3759320542374157280288022276169608093137/10539412020200000000000000000000000000000000000000000 : ℝ) * ‖w8 - w14‖ ^ 2
      + (2444247936384358546353194090671795624649/4503604885500000000000000000000000000000000000000000 : ℝ) * ‖w8 + w15‖ ^ 2
      + ((14055963647066498924430167870906176344265579095698283291036091865835769034101/414127800456338554668209412480111000000000000000000000000000000000000000000 : ℝ) + (-24 : ℝ) * r) * ‖w8 - w16‖ ^ 2
      + ((-99575365698073267348033827764114854573113558107356486292580665718921858446699/2933767346843254267813755097856796750000000000000000000000000000000000000000 : ℝ) + (24 : ℝ) * r) * ‖w8 - w17‖ ^ 2
      + (221123354194821835005386731185857/12074200000000000000000000000000000000000000000 : ℝ) * ‖w9 + w10‖ ^ 2
      + (13129503375019695326003603472014233/366595500000000000000000000000000000000000000000 : ℝ) * ‖w9 + w11‖ ^ 2
      + (1363330233680562628149953887664647/50233800000000000000000000000000000000000000000 : ℝ) * ‖w9 + w12‖ ^ 2
      + ((1843815463647162512030237585142608047778389851304223754039836656949684035005491/149934058024174073759378016810337235400000000000000000000000000000000000000000 : ℝ) + (-200/23 : ℝ) * r) * ‖w9 + w13‖ ^ 2
      + (3013149402701913676706563088444453/41416650000000000000000000000000000000000000000 : ℝ) * ‖w9 + w14‖ ^ 2
      + (46805801474704373199766334128052459/194766500000000000000000000000000000000000000000 : ℝ) * ‖w9 + w15‖ ^ 2
      + (2891367551948012322487170538295959/41401000000000000000000000000000000000000000000 : ℝ) * ‖w9 + w16‖ ^ 2
      + (49577588974985718296446848081642969/412819000000000000000000000000000000000000000000 : ℝ) * ‖w9 + w17‖ ^ 2
      + ((-13069849348819560129854093376725094330050800040632982746643187762803386536077744541972278012777327/5252582336154394510164284178542056558145756798491400271000000000000000000000000000000000000000000 : ℝ) + (187489949318365499558691049761854486/106560261282221546444641416003842115 : ℝ) * r) * ‖w10 - w11‖ ^ 2
      + (26281832508632115897140132518749991/195893000000000000000000000000000000000000000000 : ℝ) * ‖w10 + w12‖ ^ 2
      + (23408138039154567082486376015460263/445159500000000000000000000000000000000000000000 : ℝ) * ‖w10 - w13‖ ^ 2
      + (12596178539238286929720454945031107/120870375000000000000000000000000000000000000000 : ℝ) * ‖w10 + w14‖ ^ 2
      + (533082002449573038495251224436600089289/7409187928250000000000000000000000000000000000000000 : ℝ) * ‖w10 - w15‖ ^ 2
      + (1626173933271069172691554100206511358139/5271789024500000000000000000000000000000000000000000 : ℝ) * ‖w10 + w16‖ ^ 2
      + (598990265888732363315355896643033/8357525000000000000000000000000000000000000000 : ℝ) * ‖w10 - w17‖ ^ 2
      + ((317063914349665171106120370104615541523144063008557015060502790575375867106608732654866953790887352752080110997091910426071304501971713013/354553431815373925341640488844431159813169665585091803543190391779681400522117564252829481335987000000000000000000000000000000000000000000 : ℝ) + (-2797721641719483608656804963198629291029641186815258394704651599137635769/4424399928087009333289646588820693921025893173533091026774292449627830000 : ℝ) * r) * ‖w11 + w12‖ ^ 2
      + (18529052542263303860229353075245416323369/314064514813500000000000000000000000000000000000000000 : ℝ) * ‖w11 + w13‖ ^ 2
      + (2078289736901262570885681603783641/45766062500000000000000000000000000000000000000 : ℝ) * ‖w11 - w14‖ ^ 2)
      + ((1682075744348539551375312965275420510951/11772336711000000000000000000000000000000000000000000 : ℝ) * ‖w11 + w15‖ ^ 2
      + (50819158776558246496158220622795299/377189500000000000000000000000000000000000000000 : ℝ) * ‖w11 - w16‖ ^ 2
      + (29532586383042829342859670982278764263/244293320250000000000000000000000000000000000000000 : ℝ) * ‖w11 + w17‖ ^ 2
      + ((45649482931142429344766678297860621799922210270145708432484777679963082548196260731299481299263564887848126415724533451723164334533361070512375678102896445435153778753/1672321435074711436795158600900948538349629017269115278571322958111096966766631477273177491046424617201275243090683153279005750000000000000000000000000000000000000000 : ℝ) + (-1347181162951699221431323562807019643104374115030037733831005872263120449321725923796538022084232266702684062253633461/69795093470396828459161698748920128776750049685336887125123228994337298209531631804845748195744208686154221182390000 : ℝ) * r) * ‖w12 + w13‖ ^ 2
      + (110121153922366107277440214471967763317/1099822186275000000000000000000000000000000000000000 : ℝ) * ‖w12 + w14‖ ^ 2
      + (17160563723463131158249196052447007/41629300000000000000000000000000000000000000000 : ℝ) * ‖w12 + w15‖ ^ 2
      + (19732531030183435402370928227055157229617/85149360618500000000000000000000000000000000000000000 : ℝ) * ‖w12 - w16‖ ^ 2
      + (2009772679934879161394129881813192265067/6591564488875000000000000000000000000000000000000000 : ℝ) * ‖w12 + w17‖ ^ 2
      + ((-10725489572476846093520393052506464391463756651529193687078302826035739751289/687894824133238554175769625138093000000000000000000000000000000000000000000 : ℝ) + (2859533222855737242712301744251/259367204551542460050389974416 : ℝ) * r) * ‖w13 - w14‖ ^ 2
      + ((36111814133158223159575596617652970613746288729937123719085402669231237382640357785638302867084453709225312417468013100631705541335974221908549777057088405919892345855524254460526506069506855287/14410406627276657800454837906169823995959132946160288022102160621060638005334865768124617804240036674636601019033087982602101569174328367492273294078527750000000000000000000000000000000000000000 : ℝ) + (-29157237809453382388352034232161029324610685278703414450104060188475853836798614282830742647217568684503492218679627987846823271/16454637008789544756409780411323683230001910123994024008520154096513946018377097979953847971943371886974558714686388279627478800 : ℝ) * r) * ‖w13 + w15‖ ^ 2
      + (9898045183437312365328758068891519/37138250000000000000000000000000000000000000000 : ℝ) * ‖w13 + w16‖ ^ 2
      + (725369559651228258336950241531170410129/28210615845750000000000000000000000000000000000000000 : ℝ) * ‖w13 - w17‖ ^ 2
      + ((2228896777770163429343897036265901399087045758394566074510762268562463265157791218356598836554640052363899/142953526418959378942540151445400961891072456988115751037312798600000000000000000000000000000000000000000 : ℝ) + (-2859533222855737242712301744251/259367204551542460050389974416 : ℝ) * r) * ‖w14 + w15‖ ^ 2
      + (16514262516128004214087106876572101256233/145785512353000000000000000000000000000000000000000000 : ℝ) * ‖w14 - w16‖ ^ 2
      + (25888750699922735586899226605176136391023/119391718103000000000000000000000000000000000000000000 : ℝ) * ‖w14 + w17‖ ^ 2
      + ((16366725541419233416744399165929842240761476045927528856813020468705542946679411383152701942971405649320438936193634950528260430506415558987207393337/552324416160860663387043443373880191132214046881901678547197119324742519723543204710452378173787222232419000000000000000000000000000000000000000000 : ℝ) + (-62125952817372170940894817484836164204763568724373338897279361710908901242510637576430730718336503051541275948780591/2964971361102247387374425001416362425630217480050018133726707160045503052104332925230509142941179352771404703230000 : ℝ) * r) * ‖w15 + w16‖ ^ 2
      + ((199256435509438398701087394571251046242908766251366933408283680237321710101078733/22787393265452694006014339393702586074250000000000000000000000000000000000000000 : ℝ) + (-402852951852146055837888050435833549385361899101597844527723850837963/65154413319142023859078310327818376522867673380459463847400050770000 : ℝ) * r) * ‖w15 + w17‖ ^ 2
      + ((20825624948549081683427820959698720206805927512840781993361449169893447909185930218971508342257337057/826512959443378041832021196976326625473645135491493440702125000000000000000000000000000000000000000 : ℝ) + (-1160852967807262516779991397431807487163462262029429287809877367642037/65154413319142023859078310327818376522867673380459463847400050770000 : ℝ) * r) * ‖w16 + w17‖ ^ 2) := by
    rw [silver15_psd3_c0 w0 w1 w2 w3 w4 w5 w6 w7 w8 w9 w10 w11 w12 w13 w14 w15 w16 w17]
    simp only [silver15_R3]
    gram_expand
    ring
  rw [key]
  clear key
  refine (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg ?_ ?_) ?_) ?_) ?_) ?_) ?_) ?_)
  · refine (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg ?_ ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_)
    · exact (by positivity)
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (by norm_num) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (by norm_num) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
  · refine (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg ?_ ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_)
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (by norm_num) (sq_nonneg _))
    · exact (mul_nonneg (by norm_num) (sq_nonneg _))
    · exact (mul_nonneg (by norm_num) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (by norm_num) (sq_nonneg _))
    · exact (mul_nonneg (by norm_num) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (by norm_num) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
  · refine (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg ?_ ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_)
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (by norm_num) (sq_nonneg _))
    · exact (mul_nonneg (by norm_num) (sq_nonneg _))
    · exact (mul_nonneg (by norm_num) (sq_nonneg _))
    · exact (mul_nonneg (by norm_num) (sq_nonneg _))
    · exact (mul_nonneg (by norm_num) (sq_nonneg _))
    · exact (mul_nonneg (by norm_num) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (by norm_num) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (by norm_num) (sq_nonneg _))
    · exact (mul_nonneg (by norm_num) (sq_nonneg _))
    · exact (mul_nonneg (by norm_num) (sq_nonneg _))
    · exact (mul_nonneg (by norm_num) (sq_nonneg _))
  · refine (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg ?_ ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_)
    · exact (mul_nonneg (by norm_num) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (by norm_num) (sq_nonneg _))
    · exact (mul_nonneg (by norm_num) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (by norm_num) (sq_nonneg _))
    · exact (mul_nonneg (by norm_num) (sq_nonneg _))
    · exact (mul_nonneg (by norm_num) (sq_nonneg _))
    · exact (mul_nonneg (by norm_num) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (by norm_num) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (by norm_num) (sq_nonneg _))
  · refine (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg ?_ ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_)
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (by norm_num) (sq_nonneg _))
    · exact (mul_nonneg (by norm_num) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (by norm_num) (sq_nonneg _))
    · exact (mul_nonneg (by norm_num) (sq_nonneg _))
    · exact (mul_nonneg (by norm_num) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (by norm_num) (sq_nonneg _))
    · exact (mul_nonneg (by norm_num) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (by norm_num) (sq_nonneg _))
    · exact (mul_nonneg (by norm_num) (sq_nonneg _))
  · refine (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg ?_ ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_)
    · exact (mul_nonneg (by norm_num) (sq_nonneg _))
    · exact (mul_nonneg (by norm_num) (sq_nonneg _))
    · exact (mul_nonneg (by norm_num) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (by norm_num) (sq_nonneg _))
    · exact (mul_nonneg (by norm_num) (sq_nonneg _))
    · exact (mul_nonneg (by norm_num) (sq_nonneg _))
    · exact (mul_nonneg (by norm_num) (sq_nonneg _))
    · exact (mul_nonneg (by norm_num) (sq_nonneg _))
    · exact (mul_nonneg (by norm_num) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (by norm_num) (sq_nonneg _))
    · exact (mul_nonneg (by norm_num) (sq_nonneg _))
    · exact (mul_nonneg (by norm_num) (sq_nonneg _))
    · exact (mul_nonneg (by norm_num) (sq_nonneg _))
    · exact (mul_nonneg (by norm_num) (sq_nonneg _))
  · refine (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg ?_ ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_)
    · exact (mul_nonneg (by norm_num) (sq_nonneg _))
    · exact (mul_nonneg (by norm_num) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (by norm_num) (sq_nonneg _))
    · exact (mul_nonneg (by norm_num) (sq_nonneg _))
    · exact (mul_nonneg (by norm_num) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (by norm_num) (sq_nonneg _))
    · exact (mul_nonneg (by norm_num) (sq_nonneg _))
    · exact (mul_nonneg (by norm_num) (sq_nonneg _))
    · exact (mul_nonneg (by norm_num) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (by norm_num) (sq_nonneg _))
    · exact (mul_nonneg (by norm_num) (sq_nonneg _))
    · exact (mul_nonneg (by norm_num) (sq_nonneg _))
    · exact (mul_nonneg (by norm_num) (sq_nonneg _))
    · exact (mul_nonneg (by norm_num) (sq_nonneg _))
    · exact (mul_nonneg (by norm_num) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (by norm_num) (sq_nonneg _))
    · exact (mul_nonneg (by norm_num) (sq_nonneg _))
  · refine (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg ?_ ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_)
    · exact (mul_nonneg (by norm_num) (sq_nonneg _))
    · exact (mul_nonneg (by norm_num) (sq_nonneg _))
    · exact (mul_nonneg (by norm_num) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (by norm_num) (sq_nonneg _))
    · exact (mul_nonneg (by norm_num) (sq_nonneg _))
    · exact (mul_nonneg (by norm_num) (sq_nonneg _))
    · exact (mul_nonneg (by norm_num) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (by norm_num) (sq_nonneg _))
    · exact (mul_nonneg (by norm_num) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (by norm_num) (sq_nonneg _))
    · exact (mul_nonneg (by norm_num) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sq_nonneg _))

set_option maxHeartbeats 0 in
set_option maxRecDepth 100000 in
/-- **Link 3 of the chain** (`x_7 → x_15`, 8 steps, 131 interpolation multipliers). -/
theorem silver15_link3 {x g s : ℕ → E} {xs gs : E} {fv hv : ℕ → ℝ} {fs hs r : ℝ}
    (hr : 0 < r) (hr2 : r ^ 2 = 2)
    (hF : ∀ i j : ℕ, fv j + ⟪g j, x i - x j⟫ + 1 / 2 * ‖g j - g i‖ ^ 2 ≤ fv i)
    (hFu : ∀ j : ℕ, fv j + ⟪g j, xs - x j⟫ + 1 / 2 * ‖g j - gs‖ ^ 2 ≤ fs)
    (hFu' : ∀ i : ℕ, fs + ⟪gs, x i - xs⟫ + 1 / 2 * ‖gs - g i‖ ^ 2 ≤ fv i)
    (hH : ∀ i j : ℕ, 1 ≤ i → i ≤ 15 → 1 ≤ j → j ≤ 15 → hv j + ⟪s j, x i - x j⟫ ≤ hv i)
    (hHu : ∀ j : ℕ, 1 ≤ j → j ≤ 15 → hv j + ⟪s j, xs - x j⟫ ≤ hs)
    (e8 : s 8 = ((1/2 : ℝ) + (-1/4 : ℝ) * r) • (x 7 - x 8) - g 7)
    (e9 : s 9 = ((1/2 : ℝ) * r) • (x 8 - x 9) - g 8)
    (e10 : s 10 = (1/2 : ℝ) • (x 9 - x 10) - g 9)
    (e11 : s 11 = ((1/2 : ℝ) * r) • (x 10 - x 11) - g 10)
    (e12 : s 12 = ((1 : ℝ) + (-1/2 : ℝ) * r) • (x 11 - x 12) - g 11)
    (e13 : s 13 = ((1/2 : ℝ) * r) • (x 12 - x 13) - g 12)
    (e14 : s 14 = (1/2 : ℝ) • (x 13 - x 14) - g 13)
    (e15 : s 15 = ((1/2 : ℝ) * r) • (x 14 - x 15) - g 14) :
    ((64 : ℝ) + (48 : ℝ) * r) * (fv 15 + hv 15 - (fs + hs)) ≤ SilverE.chainPot ((316350873738799/4758373470035 : ℝ) + (-289614587/11270345 : ℝ) * r) ((16244859347/518435870 : ℝ) + (-5568244831/259217935 : ℝ) * r) (287687/844406 : ℝ) ((234634673/22278950 : ℝ) + (-342927599/44557900 : ℝ) * r) (23083113/490015 : ℝ) (18048821/968650 : ℝ) (-17204190/989017 : ℝ) (fv 7 + hv 7 - (fs + hs)) (x 7 - xs) (g 7 + s 7) (g 7 - gs) := by
  obtain ⟨hlo, hhi⟩ := silver15_bounds hr hr2
  have key : SilverE.chainPot ((316350873738799/4758373470035 : ℝ) + (-289614587/11270345 : ℝ) * r) ((16244859347/518435870 : ℝ) + (-5568244831/259217935 : ℝ) * r) (287687/844406 : ℝ) ((234634673/22278950 : ℝ) + (-342927599/44557900 : ℝ) * r) (23083113/490015 : ℝ) (18048821/968650 : ℝ) (-17204190/989017 : ℝ) (fv 7 + hv 7 - (fs + hs)) (x 7 - xs) (g 7 + s 7) (g 7 - gs) - ((64 : ℝ) + (48 : ℝ) * r) * (fv 15 + hv 15 - (fs + hs))
      = (((-197184651184879/4758373470035 : ℝ) + (485620587/11270345 : ℝ) * r) * (fs - (fv 7 + ⟪g 7, xs - x 7⟫ + 1 / 2 * ‖g 7 - gs‖ ^ 2))
      + (779049/301855 : ℝ) * (fv 7 - (fv 8 + ⟪g 8, x 7 - x 8⟫ + 1 / 2 * ‖g 8 - g 7‖ ^ 2))
      + (2976998/733191 : ℝ) * (fv 7 - (fv 9 + ⟪g 9, x 7 - x 9⟫ + 1 / 2 * ‖g 9 - g 7‖ ^ 2))
      + (763625/251169 : ℝ) * (fv 7 - (fv 10 + ⟪g 10, x 7 - x 10⟫ + 1 / 2 * ‖g 10 - g 7‖ ^ 2))
      + ((-228246438149125237999625640849084569317/14993405802417407375937801681033723540 : ℝ) + (400/23 : ℝ) * r) * (fv 7 - (fv 11 + ⟪g 11, x 7 - x 11⟫ + 1 / 2 * ‖g 11 - g 7‖ ^ 2))
      + (4323541/828333 : ℝ) * (fv 7 - (fv 12 + ⟪g 12, x 7 - x 12⟫ + 1 / 2 * ‖g 12 - g 7‖ ^ 2))
      + (6829349/779066 : ℝ) * (fv 7 - (fv 13 + ⟪g 13, x 7 - x 13⟫ + 1 / 2 * ‖g 13 - g 7‖ ^ 2))
      + (1426035/165604 : ℝ) * (fv 7 - (fv 14 + ⟪g 14, x 7 - x 14⟫ + 1 / 2 * ‖g 14 - g 7‖ ^ 2))
      + (3297746/412819 : ℝ) * (fv 7 - (fv 15 + ⟪g 15, x 7 - x 15⟫ + 1 / 2 * ‖g 15 - g 7‖ ^ 2))
      + ((-146451071909846335229624729488350467/213120522564443092889282832007684230 : ℝ) + (374979898636730999117382099523708972/106560261282221546444641416003842115 : ℝ) * r) * (fs - (fv 8 + ⟪g 8, xs - x 8⟫ + 1 / 2 * ‖g 8 - gs‖ ^ 2))
      + ((131543470414045596066332298414721674510014869958024053177/35017215574362630067761894523613710387638378656609335140 : ℝ) + (374979898636730999117382099523708972/106560261282221546444641416003842115 : ℝ) * r) * (fv 8 - (fv 9 + ⟪g 9, x 8 - x 9⟫ + 1 / 2 * ‖g 9 - g 8‖ ^ 2))
      + (589292/979465 : ℝ) * (fv 8 - (fv 10 + ⟪g 10, x 8 - x 10⟫ + 1 / 2 * ‖g 10 - g 8‖ ^ 2))
      + (36677/890319 : ℝ) * (fv 8 - (fv 11 + ⟪g 11, x 8 - x 11⟫ + 1 / 2 * ‖g 11 - g 8‖ ^ 2))
      + (1314/342467 : ℝ) * (fv 8 - (fv 13 + ⟪g 13, x 8 - x 13⟫ + 1 / 2 * ‖g 13 - g 8‖ ^ 2))
      + (49/49516 : ℝ) * (fv 8 - (fv 14 + ⟪g 14, x 8 - x 14⟫ + 1 / 2 * ‖g 14 - g 8‖ ^ 2))
      + ((1676596426346604021983621887216426348001434909656999560856534164506503209251/168956772253822668914998379110590249109176295564294913584943292920162758125 : ℝ) + (-3046991325288329195196498926839375861443438237867495853256108407011087877141/1351654178030581351319987032884721992873410364514359308679546343361302065000 : ℝ) * r) * (fs - (fv 9 + ⟪g 9, xs - x 9⟫ + 1 / 2 * ‖g 9 - gs‖ ^ 2))
      + (2016610/945711 : ℝ) * (fv 9 - (fv 8 + ⟪g 8, x 9 - x 8⟫ + 1 / 2 * ‖g 8 - g 9‖ ^ 2))
      + ((2759221389689458807406927138208078356598356277052420756649252659467230778160550720499702554682941767/221595894884608703338525305527769474883231040990682377214493994862300875326323477658018425834991875 : ℝ) + (2797721641719483608656804963198629291029641186815258394704651599137635769/2212199964043504666644823294410346960512946586766545513387146224813915000 : ℝ) * r) * (fv 9 - (fv 10 + ⟪g 10, x 9 - x 10⟫ + 1 / 2 * ‖g 10 - g 9‖ ^ 2))
      + (3347338/638111 : ℝ) * (fv 9 - (fv 11 + ⟪g 11, x 9 - x 11⟫ + 1 / 2 * ‖g 11 - g 9‖ ^ 2))
      + (121701/732257 : ℝ) * (fv 9 - (fv 12 + ⟪g 12, x 9 - x 12⟫ + 1 / 2 * ‖g 12 - g 9‖ ^ 2))
      + (27/103772 : ℝ) * (fv 9 - (fv 13 + ⟪g 13, x 9 - x 13⟫ + 1 / 2 * ‖g 13 - g 9‖ ^ 2))
      + (5377/754379 : ℝ) * (fv 9 - (fv 14 + ⟪g 14, x 9 - x 14⟫ + 1 / 2 * ‖g 14 - g 9‖ ^ 2)))
      + ((23542/613417 : ℝ) * (fv 9 - (fv 15 + ⟪g 15, x 9 - x 15⟫ + 1 / 2 * ‖g 15 - g 9‖ ^ 2))
      + (4226624/837143 : ℝ) * (fs - (fv 10 + ⟪g 10, xs - x 10⟫ + 1 / 2 * ‖g 10 - gs‖ ^ 2))
      + (85/329759 : ℝ) * (fv 10 - (fv 9 + ⟪g 9, x 10 - x 9⟫ + 1 / 2 * ‖g 9 - g 10‖ ^ 2))
      + ((688372197397581123068603154688870924334559789199842384681070562542040018569265075591591613190638683511840395648099126498954603701949316816307/44275212232693451777151350189277873036721229072667875693500909032880168816497008581188637246461135624898478602126573694718890756245970846250 : ℝ) + (4405831905511871982668593022733950844531884188176568824571146680681354880264136518235676939584690191917161259835065287/221017795989589956787345379371580407793041824003566809229556891815401444330183500715344869286523327506155033744235000 : ℝ) * r) * (fv 10 - (fv 11 + ⟪g 11, x 10 - x 11⟫ + 1 / 2 * ‖g 11 - g 10‖ ^ 2))
      + (1812/917723 : ℝ) * (fv 10 - (fv 12 + ⟪g 12, x 10 - x 12⟫ + 1 / 2 * ‖g 12 - g 10‖ ^ 2))
      + (4011/832586 : ℝ) * (fv 10 - (fv 13 + ⟪g 13, x 10 - x 13⟫ + 1 / 2 * ‖g 13 - g 10‖ ^ 2))
      + (796/740587 : ℝ) * (fv 10 - (fv 14 + ⟪g 14, x 10 - x 14⟫ + 1 / 2 * ‖g 14 - g 10‖ ^ 2))
      + (1235/944029 : ℝ) * (fv 10 - (fv 15 + ⟪g 15, x 10 - x 15⟫ + 1 / 2 * ‖g 15 - g 10‖ ^ 2))
      + ((962077271852757646482148731071951012344443410288360867108444843423660679510469976636615824094477377753351939478304358347955052152396987371626359/168654835197803298246708774136227438162332341470692053470806824120501030063218787424615012994897482084890520719967720414491026648990299497293750 : ℝ) + (4287282686194407401570089966883499154829361710883583127393128697033453435412096445031017670512561773608264120831013353127974146860542041277902033583/617938002865349604087611664439599427967940694931824848629199684973018727500905182184926882024113705593500177072997218074371468225323485742652345000 : ℝ) * r) * (fs - (fv 11 + ⟪g 11, xs - x 11⟫ + 1 / 2 * ‖g 11 - gs‖ ^ 2))
      + (2060873/984357 : ℝ) * (fv 11 - (fv 9 + ⟪g 9, x 11 - x 9⟫ + 1 / 2 * ‖g 9 - g 11‖ ^ 2))
      + ((-2588354645232726765513874485150553153522068038118472439119507143054450100123949648602382983/413705396535900600512172489384073462377297825102835911835319258170827021971962335903922500 : ℝ) + (6189473189773334629594684312565760342693727810520505234537835765477611948160191498713595800423171245799756701656919949/331526693984384935181018069057370611689562736005350213844335337723102166495275251073017303929784991259232550616352500 : ℝ) * r) * (fv 11 - (fv 10 + ⟪g 10, x 11 - x 10⟫ + 1 / 2 * ‖g 10 - g 11‖ ^ 2))
      + ((-472705859857206439701837633059/35305988776996199621006663235 : ℝ) + (2859533222855737242712301744251/129683602275771230025194987208 : ℝ) * r) * (fv 11 - (fv 12 + ⟪g 12, x 11 - x 12⟫ + 1 / 2 * ‖g 12 - g 11‖ ^ 2))
      + ((3082051502873332599146398411741461524934237720227842384657305914014322341684462752819154701337749753297667874105516942802116227960344443469560724196624796813/240173443787944296674247298436163733265985549102671467035036010351010633422247762802076963404000611243943350317218133043368359486238806124871221567975462500 : ℝ) + (29157237809453382388352034232161029324610685278703414450104060188475853836798614282830742647217568684503492218679627987846823271/8227318504394772378204890205661841615000955061997012004260077048256973009188548989976923985971685943487279357343194139813739400 : ℝ) * r) * (fv 11 - (fv 13 + ⟪g 13, x 11 - x 13⟫ + 1 / 2 * ‖g 13 - g 11‖ ^ 2))
      + (7987517/742765 : ℝ) * (fv 11 - (fv 14 + ⟪g 14, x 11 - x 14⟫ + 1 / 2 * ‖g 14 - g 11‖ ^ 2))
      + (2985259/565065 : ℝ) * (fv 11 - (fv 15 + ⟪g 15, x 11 - x 15⟫ + 1 / 2 * ‖g 15 - g 11‖ ^ 2))
      + (7960957/920165 : ℝ) * (fs - (fv 12 + ⟪g 12, xs - x 12⟫ + 1 / 2 * ‖g 12 - gs‖ ^ 2))
      + (216692/966963 : ℝ) * (fv 12 - (fv 8 + ⟪g 8, x 12 - x 8⟫ + 1 / 2 * ‖g 8 - g 12‖ ^ 2))
      + (62599/191748 : ℝ) * (fv 12 - (fv 10 + ⟪g 10, x 12 - x 10⟫ + 1 / 2 * ‖g 10 - g 12‖ ^ 2))
      + (226/876771 : ℝ) * (fv 12 - (fv 11 + ⟪g 11, x 12 - x 11⟫ + 1 / 2 * ‖g 11 - g 12‖ ^ 2))
      + ((-74099516549012456282221200665187080775315287023555674703699/29895931768889837190403872979491826009984400331705061486920 : ℝ) + (2859533222855737242712301744251/129683602275771230025194987208 : ℝ) * r) * (fv 12 - (fv 13 + ⟪g 13, x 12 - x 13⟫ + 1 / 2 * ‖g 13 - g 12‖ ^ 2))
      + (1398713/734669 : ℝ) * (fv 12 - (fv 14 + ⟪g 14, x 12 - x 14⟫ + 1 / 2 * ‖g 14 - g 12‖ ^ 2))
      + (678343/985381 : ℝ) * (fv 12 - (fv 15 + ⟪g 15, x 12 - x 15⟫ + 1 / 2 * ‖g 15 - g 12‖ ^ 2)))
      + (((-23024346977074074525661846525558531042867042578378570598292245648611650424741570574969721542987402043598565052661199956593300642702555312834085467166981926753340497/884088537579259436857674901379032204081883655315432821642822487612561688142034132407915698884712983061331331316533607989685730662950675144125203586131697305162500 : ℝ) + (29935188853824800087056457342674868828606879429651380979445293575326409510450868620555085269790350941809208454531996699530057408070723627914882213052410786643423240801/1043813284140795604136816341801646748442160447628193128243237976336174657670036795530383761313432567941166738135580297483383954023008504057224717792605570334593392500 : ℝ) * r) * (fs - (fv 13 + ⟪g 13, xs - x 13⟫ + 1 / 2 * ‖g 13 - gs‖ ^ 2))
      + (5079/432695 : ℝ) * (fv 13 - (fv 8 + ⟪g 8, x 13 - x 8⟫ + 1 / 2 * ‖g 8 - g 13‖ ^ 2))
      + (74618/453777 : ℝ) * (fv 13 - (fv 9 + ⟪g 9, x 13 - x 9⟫ + 1 / 2 * ‖g 9 - g 13‖ ^ 2))
      + (1331/948996 : ℝ) * (fv 13 - (fv 11 + ⟪g 11, x 13 - x 11⟫ + 1 / 2 * ‖g 11 - g 13‖ ^ 2))
      + (4784/956341 : ℝ) * (fv 13 - (fv 12 + ⟪g 12, x 13 - x 12⟫ + 1 / 2 * ‖g 12 - g 13‖ ^ 2))
      + ((-7596188762273999405670116402640938398965069745778332817260346623652174547983437214589054773042089238900402663/690405520201075829233804304217350238915267558602377098183996399155928149654429005888065472717234027790523750 : ℝ) + (62125952817372170940894817484836164204763568724373338897279361710908901242510637576430730718336503051541275948780591/1482485680551123693687212500708181212815108740025009066863353580022751526052166462615254571470589676385702351615000 : ℝ) * r) * (fv 13 - (fv 14 + ⟪g 14, x 13 - x 14⟫ + 1 / 2 * ‖g 14 - g 13‖ ^ 2))
      + ((163017582026181469399741900989081671/25009486105967946008905602144216195 : ℝ) + (402852951852146055837888050435833549385361899101597844527723850837963/32577206659571011929539155163909188261433836690229731923700025385000 : ℝ) * r) * (fv 13 - (fv 15 + ⟪g 15, x 13 - x 15⟫ + 1 / 2 * ‖g 15 - g 13‖ ^ 2))
      + ((19162502545095071174304416597735952853393515489555667177768765622317759736031267150312132208601250317851271519/828486624241290995080565165060820286698321070322852517820795678987113779585314807065678567260680833348628500 : ℝ) + (-133939619192339080655569875753502451774992436724748399058576415890045067966468929048648573553570197769999829/21352748047455953481457865078887120791193842018630219531463806159461695350136979563548416681976310137851250 : ℝ) * r) * (fs - (fv 14 + ⟪g 14, xs - x 14⟫ + 1 / 2 * ‖g 14 - gs‖ ^ 2))
      + (116034/851731 : ℝ) * (fv 14 - (fv 8 + ⟪g 8, x 14 - x 8⟫ + 1 / 2 * ‖g 8 - g 14‖ ^ 2))
      + (70163/229951 : ℝ) * (fv 14 - (fv 10 + ⟪g 10, x 14 - x 10⟫ + 1 / 2 * ‖g 10 - g 14‖ ^ 2))
      + (624/992185 : ℝ) * (fv 14 - (fv 12 + ⟪g 12, x 14 - x 12⟫ + 1 / 2 * ‖g 12 - g 14‖ ^ 2))
      + (623437/455858 : ℝ) * (fv 14 - (fv 13 + ⟪g 13, x 14 - x 13⟫ + 1 / 2 * ‖g 13 - g 14‖ ^ 2))
      + ((895853665841689709609048915806850929740532417131534024014353777/16530259188867560836640423939526532509472902709829868814042500 : ℝ) + (1160852967807262516779991397431807487163462262029429287809877367642037/32577206659571011929539155163909188261433836690229731923700025385000 : ℝ) * r) * (fv 14 - (fv 15 + ⟪g 15, x 14 - x 15⟫ + 1 / 2 * ‖g 15 - g 14‖ ^ 2))
      + (4971179/375778 : ℝ) * (fs - (fv 15 + ⟪g 15, xs - x 15⟫ + 1 / 2 * ‖g 15 - gs‖ ^ 2))
      + (4057/668602 : ℝ) * (fv 15 - (fv 8 + ⟪g 8, x 15 - x 8⟫ + 1 / 2 * ‖g 8 - g 15‖ ^ 2))
      + (43027/995625 : ℝ) * (fv 15 - (fv 9 + ⟪g 9, x 15 - x 9⟫ + 1 / 2 * ‖g 9 - g 15‖ ^ 2))
      + (11046/279295 : ℝ) * (fv 15 - (fv 10 + ⟪g 10, x 15 - x 10⟫ + 1 / 2 * ‖g 10 - g 15‖ ^ 2))
      + (258/998491 : ℝ) * (fv 15 - (fv 11 + ⟪g 11, x 15 - x 11⟫ + 1 / 2 * ‖g 11 - g 15‖ ^ 2))
      + (8049/969304 : ℝ) * (fv 15 - (fv 12 + ⟪g 12, x 15 - x 12⟫ + 1 / 2 * ‖g 12 - g 15‖ ^ 2))
      + (544379/437352 : ℝ) * (fv 15 - (fv 13 + ⟪g 13, x 15 - x 13⟫ + 1 / 2 * ‖g 13 - g 15‖ ^ 2))
      + (20219581/894695 : ℝ) * (fv 15 - (fv 14 + ⟪g 14, x 15 - x 14⟫ + 1 / 2 * ‖g 14 - g 15‖ ^ 2))
      + (2359/908007 : ℝ) * (hs - (hv 7 + ⟪s 7, xs - x 7⟫)))
      + (((56021085925468511578453326965677063978064082823254391982/506678501988042990854712675032332317385369215630625875 : ℝ) + (-23974449121656396700203022200112620328801883513854579613/337785667992028660569808450021554878256912810420417250 : ℝ) * r) * (hv 7 - (hv 8 + ⟪s 8, x 7 - x 8⟫))
      + (1523318/817939 : ℝ) * (hv 7 - (hv 9 + ⟪s 9, x 7 - x 9⟫))
      + (2127001/651904 : ℝ) * (hv 7 - (hv 10 + ⟪s 10, x 7 - x 10⟫))
      + (2078288/745025 : ℝ) * (hv 7 - (hv 11 + ⟪s 11, x 7 - x 11⟫))
      + (5700691/744129 : ℝ) * (hv 7 - (hv 12 + ⟪s 12, x 7 - x 12⟫))
      + (980771/216674 : ℝ) * (hv 7 - (hv 13 + ⟪s 13, x 7 - x 13⟫))
      + (6606445/830316 : ℝ) * (hv 7 - (hv 14 + ⟪s 14, x 7 - x 14⟫))
      + ((-1593061302161167148025013090903371616052492243337344735307885211244423/70316342082915163058609644010007577060271324850020615318383733616000 : ℝ) + (320443096120312565458074839485585709764/13485982636010523262503985902946911125 : ℝ) * r) * (hv 7 - (hv 15 + ⟪s 15, x 7 - x 15⟫))
      + ((-3537603752633548284724100848766780623453494213764219872/72382643141148998693530382147476045340767030804375125 : ℝ) + (65367317717925592546709312521373610647849817/1321666756276939311295178130446506130983375 : ℝ) * r) * (hs - (hv 8 + ⟪s 8, xs - x 8⟫))
      + ((9295518864260126503/187853757365481315 : ℝ) + (-2694710176593491231/125235838243654210 : ℝ) * r) * (hv 8 - (hv 7 + ⟪s 7, x 8 - x 7⟫))
      + (1192944/412711 : ℝ) * (hv 8 - (hv 9 + ⟪s 9, x 8 - x 9⟫))
      + (1273312/588971 : ℝ) * (hv 8 - (hv 10 + ⟪s 10, x 8 - x 10⟫))
      + (542656/464329 : ℝ) * (hv 8 - (hv 11 + ⟪s 11, x 8 - x 11⟫))
      + (529464/994693 : ℝ) * (hv 8 - (hv 12 + ⟪s 12, x 8 - x 12⟫))
      + (225556/337937 : ℝ) * (hv 8 - (hv 13 + ⟪s 13, x 8 - x 13⟫))
      + (487631/242375 : ℝ) * (hv 8 - (hv 14 + ⟪s 14, x 8 - x 14⟫))
      + (1864936/671755 : ℝ) * (hv 8 - (hv 15 + ⟪s 15, x 8 - x 15⟫))
      + (1551807/402514 : ℝ) * (hs - (hv 9 + ⟪s 9, xs - x 9⟫))
      + ((-20650348805742189484601312099187012170363/6719137895108862550824546452328229042816 : ℝ) + (12412837671675875178535858108468781046150436707/1339191373874147395004840353413539330523656960 : ℝ) * r) * (hv 9 - (hv 10 + ⟪s 10, x 9 - x 10⟫))
      + ((9230610843850983366960844143731918155701248162105134247181318269134819943391135491/573230712971197743077472098296194252218181599024501351719646586799240826384719488 : ℝ) + (-12038721046261448009583526327902809700529169987442690180121049473118575756799/2498531426136946176052619445341249429048762403997084864859136685789651685120 : ℝ) * r) * (hv 9 - (hv 11 + ⟪s 11, x 9 - x 11⟫))
      + (199/772024 : ℝ) * (hv 9 - (hv 12 + ⟪s 12, x 9 - x 12⟫))
      + (1172/94909 : ℝ) * (hv 9 - (hv 13 + ⟪s 13, x 9 - x 13⟫)))
      + ((10687/743364 : ℝ) * (hv 9 - (hv 14 + ⟪s 14, x 9 - x 14⟫))
      + (6657703/986345 : ℝ) * (hs - (hv 10 + ⟪s 10, xs - x 10⟫))
      + (2401919/763918 : ℝ) * (hv 10 - (hv 9 + ⟪s 9, x 10 - x 9⟫))
      + ((6786977280730655363695745003336306330652023726473299506144195217201677/485611196183974152299712735454264692786033647149075187275614402553280 : ℝ) + (12412837671675875178535858108468781046150436707/1339191373874147395004840353413539330523656960 : ℝ) * r) * (hv 10 - (hv 11 + ⟪s 11, x 10 - x 11⟫))
      + (550293/661646 : ℝ) * (hv 10 - (hv 12 + ⟪s 12, x 10 - x 12⟫))
      + (1025255/794614 : ℝ) * (hv 10 - (hv 13 + ⟪s 13, x 10 - x 13⟫))
      + (508961/901826 : ℝ) * (hv 10 - (hv 14 + ⟪s 14, x 10 - x 14⟫))
      + (851850/877607 : ℝ) * (hv 10 - (hv 15 + ⟪s 15, x 10 - x 15⟫))
      + (1491683/258445 : ℝ) * (hs - (hv 11 + ⟪s 11, xs - x 11⟫))
      + ((126778614478288534690336153898250982471592/128622948734519806462933731233045780180907 : ℝ) + (116248518100999276513655384534077/26119821743419095584135070640358 : ℝ) * r) * (hv 11 - (hv 9 + ⟪s 9, x 11 - x 9⟫))
      + (6294106/857033 : ℝ) * (hv 11 - (hv 10 + ⟪s 10, x 11 - x 10⟫))
      + ((32671887741741224116460192265924755678661550808802413027120835320146850596599355965173298077382133693241505197251943763140059101908256261819321385571697672649643/1570950362633926116936587348559161725731754312904457937634090537956260035275865917900655259956658994121473232002339780197819933677631332650836431371056265466400 : ℝ) + (-169264219801805409307391840953495356551764874427739019028077776576366842125759122603727752066144942516967086089013953008515075330760233288757855807911461760556051/274523655576706342794631535554913874672105572921959512076591202684727599907456859616265010056581422764210441726235734612107666661894047892769821875151086935176000 : ℝ) * r) * (hv 11 - (hv 12 + ⟪s 12, x 11 - x 12⟫))
      + ((59638060996948275793112881977407942438008284523259702629115436341116407479832564861042085585455487258818903449196245436738141831714174444432336074497883293927746397/2236811134365734902299274343316210273245920710963459470943826817998648527942423531605912236027883992181602187731172847045506600574247503698210785669004844166012800 : ℝ) + (-33282030089831602925350078127592283727360330646113706159445008795452142102883498979377849168773409406311836416708609698943121568208346328670155955364229360336987897/3828778275431370399853198813324984172096215318637492863946704872005052388504772710853735847467545390119193519619844727610877687246990749430404841578168710697232000 : ℝ) * r) * (hv 11 - (hv 13 + ⟪s 13, x 11 - x 13⟫))
      + (2726293/256756 : ℝ) * (hv 11 - (hv 14 + ⟪s 14, x 11 - x 14⟫))
      + (2513447/874284 : ℝ) * (hv 11 - (hv 15 + ⟪s 15, x 11 - x 15⟫))
      + ((9008748371080658276527584677424287470513852717289905157847636801534331794176192833695794762566785551223747584609561947154361253090978922493297608532767/6705599114915936811214949367904647944626562069486730904817315906395770210011781099427257824255613401532554726681601413287100997945731409731852604772800 : ℝ) + (73000895919241429477210002592122734170764716106419450971607117786177982385159590346848354400901023224186061979137036863509626774526257/7121169157804706763224738855703081573919051522265914420730615231505885628724661425870394528511185321155099966909940034360911840072000 : ℝ) * r) * (hs - (hv 12 + ⟪s 12, xs - x 12⟫))
      + (60587/809226 : ℝ) * (hv 12 - (hv 9 + ⟪s 9, x 12 - x 9⟫))
      + (2451693/919678 : ℝ) * (hv 12 - (hv 10 + ⟪s 10, x 12 - x 10⟫))
      + ((32248444547607244188771631279336668444414898804252132531162802658295200885494585749481692757993839900187/1106981724586120154845631206380661325318622962955232819314607554404416760586894237195926750686081944000 : ℝ) + (-28178022683857121469308587869040037542313019496580902853628623229576865254627687819334254928027792621/3026909603313450779715118293142966347863907385075252320204412943012912873464067122434381217118768000 : ℝ) * r) * (hv 12 - (hv 11 + ⟪s 11, x 12 - x 11⟫))
      + ((-19038502154482246739259014164802003548980119626619718598388942109048201233323903871310818364317122364517971417844555856991778262508493319496376067037/4185682667707362313514113866886190971571016506735000308904305758809187675547056001261790849510102147812322492486924655334863878060729102234524524000 : ℝ) + (2973803762273502021573707867734624913752750167223934289670941584450907471198942805422633370531736306178820822161008319778095212772982109941277948395853582961000803299/156979909292686186393981151346324351055944828064137207421814899752207147928695681145003169746169360994886934304413633832045985177126620726646598504704917138586512000 : ℝ) * r) * (hv 12 - (hv 13 + ⟪s 13, x 12 - x 13⟫))
      + (464838/37097 : ℝ) * (hv 12 - (hv 14 + ⟪s 14, x 12 - x 14⟫))
      + (286394/568157 : ℝ) * (hv 12 - (hv 15 + ⟪s 15, x 12 - x 15⟫)))
      + ((4961697/529981 : ℝ) * (hs - (hv 13 + ⟪s 13, xs - x 13⟫))
      + (117486/815681 : ℝ) * (hv 13 - (hv 9 + ⟪s 9, x 13 - x 9⟫))
      + (536766/865379 : ℝ) * (hv 13 - (hv 10 + ⟪s 10, x 13 - x 10⟫))
      + (129711/976474 : ℝ) * (hv 13 - (hv 11 + ⟪s 11, x 13 - x 11⟫))
      + (26977/338251 : ℝ) * (hv 13 - (hv 12 + ⟪s 12, x 13 - x 12⟫))
      + ((-5029134489870911667360414644250403703/382715050352693097760108055173311750 : ℝ) + (825882492740880467399060232950864232322579/36031856560605349767918653178456954639000 : ℝ) * r) * (hv 13 - (hv 14 + ⟪s 14, x 13 - x 14⟫))
      + ((173137818872697724563481847363303215101657779282542801051688746100463660074427916903735034086357087856395524788993471778896705968832225472447394637/2754592963939954105794132371115724040109835900674852658513535875771271325595794989081187329723389220350781858458585403043268442104270940824944000 : ℝ) + (-82143466018188682895098340779404792964120106811065800299174631585503434703661924638077817477626535244965126977222501108733947455787033622639632869669/6483485459225469978807649361895079673206520759418400702343309390802841319054822665800390617969941207939635260253972463142940932180822513419670692800 : ℝ) * r) * (hv 13 - (hv 15 + ⟪s 15, x 13 - x 15⟫))
      + (14111494/857735 : ℝ) * (hs - (hv 14 + ⟪s 14, xs - x 14⟫))
      + (5360/73023 : ℝ) * (hv 14 - (hv 9 + ⟪s 9, x 14 - x 9⟫))
      + (182253/790726 : ℝ) * (hv 14 - (hv 10 + ⟪s 10, x 14 - x 10⟫))
      + (27339/620129 : ℝ) * (hv 14 - (hv 11 + ⟪s 11, x 14 - x 11⟫))
      + (367750/726233 : ℝ) * (hv 14 - (hv 12 + ⟪s 12, x 14 - x 12⟫))
      + (1158581/218698 : ℝ) * (hv 14 - (hv 13 + ⟪s 13, x 14 - x 13⟫))
      + ((843894948174719142031733957464404299315238990970694524944963757/16840792644731351836887156209723510350261246285148838508699500 : ℝ) + (825882492740880467399060232950864232322579/36031856560605349767918653178456954639000 : ℝ) * r) * (hv 14 - (hv 15 + ⟪s 15, x 14 - x 15⟫))
      + ((491653843918154214568102990426903522393106985060303052289910215270884626471020985300892484001000786308850963618135598743349474223432715184110841/172292273049366237107694504937305811641669217100053230296949561579332693846068264327006082963419343683245300629143813104467580140865895684056000 : ℝ) + (716464265673651990618093429954574338289255152965320182486071482659705113857450018343628234610714948662142369898893929541350800738602371792853/51221565667238005284221931900893611626697815013394082934381992343474192997542839459024700117952435937938351192887864365613193977068445848000 : ℝ) * r) * (hs - (hv 15 + ⟪s 15, xs - x 15⟫))
      + (225/8638 : ℝ) * (hv 15 - (hv 9 + ⟪s 9, x 15 - x 9⟫))
      + (459835/563857 : ℝ) * (hv 15 - (hv 10 + ⟪s 10, x 15 - x 10⟫))
      + (56863/345250 : ℝ) * (hv 15 - (hv 11 + ⟪s 11, x 15 - x 11⟫))
      + (4049732/470559 : ℝ) * (hv 15 - (hv 12 + ⟪s 12, x 15 - x 12⟫))
      + (3227438/434927 : ℝ) * (hv 15 - (hv 13 + ⟪s 13, x 15 - x 13⟫))
      + (15862212/823795 : ℝ) * (hv 15 - (hv 14 + ⟪s 14, x 15 - x 14⟫))
      + silver15_R3 r (x 7 - xs + ((-26 : ℝ) + (-19 : ℝ) * r) • gs + ((-26 : ℝ) + (-19 : ℝ) * r) • s 7) (x 8 - xs + ((-22 : ℝ) + (-17 : ℝ) * r) • gs + ((-22 : ℝ) + (-17 : ℝ) * r) • s 7) (x 9 - xs + ((-22 : ℝ) + (-16 : ℝ) * r) • gs + ((-22 : ℝ) + (-16 : ℝ) * r) • s 7) (x 10 - xs + ((-20 : ℝ) + (-16 : ℝ) * r) • gs + ((-20 : ℝ) + (-16 : ℝ) * r) • s 7) (x 11 - xs + ((-20 : ℝ) + (-15 : ℝ) * r) • gs + ((-20 : ℝ) + (-15 : ℝ) * r) • s 7) (x 12 - xs + ((-18 : ℝ) + (-14 : ℝ) * r) • gs + ((-18 : ℝ) + (-14 : ℝ) * r) • s 7) (x 13 - xs + ((-18 : ℝ) + (-13 : ℝ) * r) • gs + ((-18 : ℝ) + (-13 : ℝ) * r) • s 7) (x 14 - xs + ((-16 : ℝ) + (-13 : ℝ) * r) • gs + ((-16 : ℝ) + (-13 : ℝ) * r) • s 7) (x 15 - xs + ((-16 : ℝ) + (-12 : ℝ) * r) • gs + ((-16 : ℝ) + (-12 : ℝ) * r) • s 7) (g 7 - gs) (g 8 - gs) (g 9 - gs) (g 10 - gs) (g 11 - gs) (g 12 - gs) (g 13 - gs) (g 14 - gs) (g 15 - gs))
      + (r ^ 2 - 2) * ((((23974449121656396700203022200112620328801883513854579613/1351142671968114642279233800086219513027651241681669000 : ℝ)) * ⟪x 7, x 7⟫
          + ((-7810653012945132850772991571690615908813056719024837147/337785667992028660569808450021554878256912810420417250 : ℝ)) * ⟪x 7, x 8⟫
          + ((160221548060156282729037419742792854882/13485982636010523262503985902946911125 : ℝ)) * ⟪x 7, x 14⟫
          + ((-160221548060156282729037419742792854882/13485982636010523262503985902946911125 : ℝ)) * ⟪x 7, x 15⟫
          + ((-65367317717925592546709312521373610647849817/5286667025107757245180712521786024523933500 : ℝ)) * ⟪x 7, xs⟫
          + ((-445262253878287122627062703612849133592527071263781846857233647040862361191/260773281122544824544933734040084962118227219849111637286355320445664000 : ℝ)) * ⟪x 7, gs⟫
          + ((-445262253878287122627062703612849133592527071263781846857233647040862361191/260773281122544824544933734040084962118227219849111637286355320445664000 : ℝ)) * ⟪x 7, s 7⟫
          + ((2694710176593491231/500943352974616840 : ℝ)) * ⟪x 8, x 8⟫
          + ((-116248518100999276513655384534077/52239643486838191168270141280716 : ℝ)) * ⟪x 8, x 9⟫
          + ((116248518100999276513655384534077/52239643486838191168270141280716 : ℝ)) * ⟪x 8, x 11⟫
          + ((65367317717925592546709312521373610647849817/5286667025107757245180712521786024523933500 : ℝ)) * ⟪x 8, xs⟫
          + ((61816791759051425462639583495591909766557311657142061407577353888412758670108513/78982451365705963243814247618923444134393693915653737825721217416169286530125 : ℝ)) * ⟪x 8, gs⟫
          + ((61816791759051425462639583495591909766557311657142061407577353888412758670108513/78982451365705963243814247618923444134393693915653737825721217416169286530125 : ℝ)) * ⟪x 8, s 7⟫
          + ((116248518100999276513655384534077/52239643486838191168270141280716 : ℝ)) * ⟪x 9, x 9⟫
          + ((-12038721046261448009583526327902809700529169987442690180121049473118575756799/4997062852273892352105238890682498858097524807994169729718273371579303370240 : ℝ)) * ⟪x 9, x 10⟫
          + ((918791570082097076905643753921442576469680102147925117147067908750305883519/4997062852273892352105238890682498858097524807994169729718273371579303370240 : ℝ)) * ⟪x 9, x 11⟫
          + ((1188638010454705276417291937881410620334367195411053756208902983739669497994617699/40876658416565705163686641132380820677507453675689958205333663931438477364694272 : ℝ)) * ⟪x 9, gs⟫
          + ((1188638010454705276417291937881410620334367195411053756208902983739669497994617699/40876658416565705163686641132380820677507453675689958205333663931438477364694272 : ℝ)) * ⟪x 9, s 7⟫
          + ((12412837671675875178535858108468781046150436707/2678382747748294790009680706827078661047313920 : ℝ)) * ⟪x 10, x 10⟫
          + ((-36952780077294246336986795041390956209888807595295805292538684585427033679765076342510051911076275133954847303118345421749/16757418074371672060976544568354803395679816167957607293830702025185793956675116000878787304524438029654882664963905216000 : ℝ)) * ⟪x 10, x 11⟫
          + ((-28178022683857121469308587869040037542313019496580902853628623229576865254627687819334254928027792621/6053819206626901559430236586285932695727814770150504640408825886025825746928134244868762434237536000 : ℝ)) * ⟪x 10, x 12⟫
          + ((-4244088161229445760461431553013435964121756091836618447182073994037752824342620671027352022127777/155940527368648445132631429752732624073994470808470658358320042684934447676695923297466418016000 : ℝ)) * ⟪x 10, gs⟫
          + ((-4244088161229445760461431553013435964121756091836618447182073994037752824342620671027352022127777/155940527368648445132631429752732624073994470808470658358320042684934447676695923297466418016000 : ℝ)) * ⟪x 10, s 7⟫
          + ((-16314074310287498339153593424582530341106829221529519226805962516361528573373462921080746517118287516468972922352233290945470537582966860125340686434241456444986668728381/7691668649749230070307415446301284303042754234233296056291617908693646406120182418475825498174824427700558742687506321281643904023923294358948462622905324175831936672000 : ℝ)) * ⟪x 11, x 11⟫)
          + (((10844281932023494446751825653207579245809527138282483334160629613665773565570468302625513351714815211994655794760791907791123946147743778774049042696911798731438143/2251093975728992010915978591550293772311265697960067999028047862014766319241146248853373082463967666666525622155133023819282866627531192720712539376238912868443200 : ℝ)) * ⟪x 11, x 12⟫
          + ((33282030089831602925350078127592283727360330646113706159445008795452142102883498979377849168773409406311836416708609698943121568208346328670155955364229360336987897/7657556550862740799706397626649968344192430637274985727893409744010104777009545421707471694935090780238387039239689455221755374493981498860809683156337421394464000 : ℝ)) * ⟪x 11, x 13⟫
          + ((-73000895919241429477210002592122734170764716106419450971607117786177982385159590346848354400901023224186061979137036863509626774526257/14242338315609413526449477711406163147838103044531828841461230463011771257449322851740789057022370642310199933819880068721823680144000 : ℝ)) * ⟪x 11, xs⟫
          + ((-3171820150523762297988223304636394011666037238380742368844980940796975120905626094747448006491822519669017896365667654553969105385708377485415910469321520042891818632992193026137060191932229365521/21017077296597154040246169122494045520620608843412997329666125120534723248767443031701405155924470124887252593755144824777682357647191217991044483374803027718719211001260448978772166349373664000 : ℝ)) * ⟪x 11, gs⟫
          + ((-3171820150523762297988223304636394011666037238380742368844980940796975120905626094747448006491822519669017896365667654553969105385708377485415910469321520042891818632992193026137060191932229365521/21017077296597154040246169122494045520620608843412997329666125120534723248767443031701405155924470124887252593755144824777682357647191217991044483374803027718719211001260448978772166349373664000 : ℝ)) * ⟪x 11, s 7⟫
          + ((28178022683857121469308587869040037542313019496580902853628623229576865254627687819334254928027792621/6053819206626901559430236586285932695727814770150504640408825886025825746928134244868762434237536000 : ℝ)) * ⟪x 12, x 12⟫
          + ((-10683086925090695392093385856032555232362999482417731064812675543795517753332545810468006818516929665964700119433481682749469560021962751531653852265206904774324249/731841068963571964540704668281232405855220643655651316651817714462504186147765413263418040774682335640498528225704586629585012480776786604413046641980965681056000 : ℝ)) * ⟪x 12, x 13⟫
          + ((73000895919241429477210002592122734170764716106419450971607117786177982385159590346848354400901023224186061979137036863509626774526257/14242338315609413526449477711406163147838103044531828841461230463011771257449322851740789057022370642310199933819880068721823680144000 : ℝ)) * ⟪x 12, xs⟫
          + ((291890229492515676101328125388658972403680098682387533838802824561749968864639730192989019922554668130608761327570572807454212099182835346974074621474950319804994698384680307683979427532845312179/1861185621757227042414879702851781810303409327654223701614517950518317816224990285031400107689897734703661402483978286114562077716022980393287541755004264335753159863599477578400302215944944000 : ℝ)) * ⟪x 12, gs⟫
          + ((291890229492515676101328125388658972403680098682387533838802824561749968864639730192989019922554668130608761327570572807454212099182835346974074621474950319804994698384680307683979427532845312179/1861185621757227042414879702851781810303409327654223701614517950518317816224990285031400107689897734703661402483978286114562077716022980393287541755004264335753159863599477578400302215944944000 : ℝ)) * ⟪x 12, s 7⟫
          + ((73000895919241429477210002592122734170764716106419450971607117786177982385159590346848354400901023224186061979137036863509626774526257/14242338315609413526449477711406163147838103044531828841461230463011771257449322851740789057022370642310199933819880068721823680144000 : ℝ)) * ⟪x 13, x 13⟫
          + ((-82143466018188682895098340779404792964120106811065800299174631585503434703661924638077817477626535244965126977222501108733947455787033622639632869669/12966970918450939957615298723790159346413041518836801404686618781605682638109645331600781235939882415879270520507944926285881864361645026839341385600 : ℝ)) * ⟪x 13, x 14⟫
          + ((82143466018188682895098340779404792964120106811065800299174631585503434703661924638077817477626535244965126977222501108733947455787033622639632869669/12966970918450939957615298723790159346413041518836801404686618781605682638109645331600781235939882415879270520507944926285881864361645026839341385600 : ℝ)) * ⟪x 13, x 15⟫
          + ((21836322238567978775131518440776520492650939226606541018010507295203541186321801611155039800263525888284405625103247278832424160719169485184605950449486369998696051492750712089/740519250720953127777433415219452297241863036845537196436558017153657613457394000041780307086942342685668966475482318458695769127419913409721261124730533013082688333691632000 : ℝ)) * ⟪x 13, gs⟫
          + ((21836322238567978775131518440776520492650939226606541018010507295203541186321801611155039800263525888284405625103247278832424160719169485184605950449486369998696051492750712089/740519250720953127777433415219452297241863036845537196436558017153657613457394000041780307086942342685668966475482318458695769127419913409721261124730533013082688333691632000 : ℝ)) * ⟪x 13, s 7⟫
          + ((825882492740880467399060232950864232322579/72063713121210699535837306356913909278000 : ℝ)) * ⟪x 14, x 14⟫
          + ((-2555411607649937256259155585516798054994579/72063713121210699535837306356913909278000 : ℝ)) * ⟪x 14, x 15⟫
          + ((716464265673651990618093429954574338289255152965320182486071482659705113857450018343628234610714948662142369898893929541350800738602371792853/102443131334476010568443863801787223253395630026788165868763984686948385995085678918049400235904871875876702385775728731226387954136891696000 : ℝ)) * ⟪x 14, xs⟫
          + ((1072027802361278118636789462226973611100898420598730731971623747644071458442467560009987123220677382864472731350965104114416148352104522641327415344925623/841783334598538894698491154901647669370768622799088055188743574754886902659482900814193715884127316732842544015074514752163735929697091029842944399688000 : ℝ)) * ⟪x 14, gs⟫
          + ((1072027802361278118636789462226973611100898420598730731971623747644071458442467560009987123220677382864472731350965104114416148352104522641327415344925623/841783334598538894698491154901647669370768622799088055188743574754886902659482900814193715884127316732842544015074514752163735929697091029842944399688000 : ℝ)) * ⟪x 14, s 7⟫
          + ((24 : ℝ)) * ⟪x 15, x 15⟫
          + ((-716464265673651990618093429954574338289255152965320182486071482659705113857450018343628234610714948662142369898893929541350800738602371792853/102443131334476010568443863801787223253395630026788165868763984686948385995085678918049400235904871875876702385775728731226387954136891696000 : ℝ)) * ⟪x 15, xs⟫
          + ((-6848065945691423685991483219631216514265807557381750425110642660008075147839440159407636392352096660796089679879235440249650932224734527361015203816049413/280594444866179631566163718300549223123589540933029351729581191584962300886494300271397905294709105577614181338358171584054578643232363676614314799896000 : ℝ)) * ⟪x 15, gs⟫
          + ((-6848065945691423685991483219631216514265807557381750425110642660008075147839440159407636392352096660796089679879235440249650932224734527361015203816049413/280594444866179631566163718300549223123589540933029351729581191584962300886494300271397905294709105577614181338358171584054578643232363676614314799896000 : ℝ)) * ⟪x 15, s 7⟫)
          + (((1473124725251819858871823207245467420149517920701564103517758826430829601587903611581736452050186433762530670836617706163561615159741706283807556755405809288855293356416258293063971/1617624474408459782660959141735283926438049231858303577739633325120398797333626579136556423578660017840390204993748478999111780037118839378289692281316393857292798841419459293680 : ℝ)) * ⟪xs, gs⟫
          + ((1473124725251819858871823207245467420149517920701564103517758826430829601587903611581736452050186433762530670836617706163561615159741706283807556755405809288855293356416258293063971/1617624474408459782660959141735283926438049231858303577739633325120398797333626579136556423578660017840390204993748478999111780037118839378289692281316393857292798841419459293680 : ℝ)) * ⟪xs, s 7⟫
          + ((-36530558278455536851694405280381690669985358112963890480883/284518336783024836574734743576851419846572690272814929750 : ℝ)) * ⟪g 7, gs⟫
          + ((-36530558278455536851694405280381690669985358112963890480883/284518336783024836574734743576851419846572690272814929750 : ℝ)) * ⟪g 7, s 7⟫
          + ((-11855189646411663713378483515333832023442614237553743769637726377749/214102694586445411008883661086782232558917412052849767989336852090 : ℝ)) * ⟪g 8, gs⟫
          + ((-11855189646411663713378483515333832023442614237553743769637726377749/214102694586445411008883661086782232558917412052849767989336852090 : ℝ)) * ⟪g 8, s 7⟫
          + ((6688532556624025100403723698597969017669695101111444048064798130782698670782/168956772253822668914998379110590249109176295564294913584943292920162758125 : ℝ)) * ⟪g 9, gs⟫
          + ((6688532556624025100403723698597969017669695101111444048064798130782698670782/168956772253822668914998379110590249109176295564294913584943292920162758125 : ℝ)) * ⟪g 9, s 7⟫
          + ((-3396772671968453274804789946304515314948638171686097145374667323517331349411211135699135028764752699645408675849882321223664739818360503733464456622261927931318363094084041771107628073542959/104743728393288430306921901784231366467366525419150450710648788377963195242667972437989220203947302338670390060218281219824086464610013795877568052422128139010442962410308440529335309840000 : ℝ)) * ⟪g 10, gs⟫
          + ((-3396772671968453274804789946304515314948638171686097145374667323517331349411211135699135028764752699645408675849882321223664739818360503733464456622261927931318363094084041771107628073542959/104743728393288430306921901784231366467366525419150450710648788377963195242667972437989220203947302338670390060218281219824086464610013795877568052422128139010442962410308440529335309840000 : ℝ)) * ⟪g 10, s 7⟫
          + ((1841894965559852587008631141388011123902859771483231365889256999386504622034307573587154843383547978298187784006200131807065707566654134061309712862888645537753980250600078607731514631874950233533217854233953778091208362124445095747883107150289700170270226530110602155062192993830107249472791050046226783525234387/14216222278552218254077184203279285959434247126425834785512637080510753362595663995850021941731969210167201460979736155969106457494998706184302801391359502548429341288498063039264277095427311074876226398890904792820444556374711579230675346221187501515814147541036043997429337488228053302965603599764997163160000 : ℝ)) * ⟪g 11, gs⟫
          + ((1841894965559852587008631141388011123902859771483231365889256999386504622034307573587154843383547978298187784006200131807065707566654134061309712862888645537753980250600078607731514631874950233533217854233953778091208362124445095747883107150289700170270226530110602155062192993830107249472791050046226783525234387/14216222278552218254077184203279285959434247126425834785512637080510753362595663995850021941731969210167201460979736155969106457494998706184302801391359502548429341288498063039264277095427311074876226398890904792820444556374711579230675346221187501515814147541036043997429337488228053302965603599764997163160000 : ℝ)) * ⟪g 11, s 7⟫
          + ((24001615203334609216491327200007841590548227605439238678550969722811372978406524588557897393635331704592955673706929446654238400160165276830181736447590949470317215686738087747324781091141/1171300618511347214575837738234369601862444785209204032276579729399477255758912004023863440797566246494815743909930230452959711103249446913689121545498081176667366602632568034592169878400 : ℝ)) * ⟪g 12, gs⟫
          + ((24001615203334609216491327200007841590548227605439238678550969722811372978406524588557897393635331704592955673706929446654238400160165276830181736447590949470317215686738087747324781091141/1171300618511347214575837738234369601862444785209204032276579729399477255758912004023863440797566246494815743909930230452959711103249446913689121545498081176667366602632568034592169878400 : ℝ)) * ⟪g 12, s 7⟫
          + ((-3237852887916036485553735475190287777940630795014680543374487468186761039824622885686231012400234650346155431377856769962787705834608055015550335735541509919352182723130712155127/9420993175472902578746704811608837169595115886776869680872005974659492578183825556483324933287603829480819971334497488492951890706444104433913679365658457885373772803336195000 : ℝ)) * ⟪g 13, gs⟫
          + ((-3237852887916036485553735475190287777940630795014680543374487468186761039824622885686231012400234650346155431377856769962787705834608055015550335735541509919352182723130712155127/9420993175472902578746704811608837169595115886776869680872005974659492578183825556483324933287603829480819971334497488492951890706444104433913679365658457885373772803336195000 : ℝ)) * ⟪g 13, s 7⟫
          + ((117848179655971324772422444198258671715784386066616722301265218563700875405629870224273967949243725934810441066814257233308742293974215011414799119267099428086591147440408362689175405406313306451905714742258978248744271251276559133/1618433013800897307870976249725177628184335908409188981198601621732099037775635496787351574450532735557834443083964692758831850210367584269483214749331650237159596569876836992059999475419362000980958365040980893235861986116280000 : ℝ)) * ⟪g 14, gs⟫
          + ((117848179655971324772422444198258671715784386066616722301265218563700875405629870224273967949243725934810441066814257233308742293974215011414799119267099428086591147440408362689175405406313306451905714742258978248744271251276559133/1618433013800897307870976249725177628184335908409188981198601621732099037775635496787351574450532735557834443083964692758831850210367584269483214749331650237159596569876836992059999475419362000980958365040980893235861986116280000 : ℝ)) * ⟪g 14, s 7⟫
          + ((48 : ℝ)) * ⟪g 15, gs⟫
          + ((48 : ℝ)) * ⟪g 15, s 7⟫
          + ((1041210042143810988844891705762266278816668600347647981482952458756672172565500270585037652043048286148290069797710388385426985251885035457387779702887649477274690870064188204901306116703315827227/75295196006184973751973984055853851062619249440949534220363803536310066625312545515880750157262865211912779689564873053338645420371548184741526664708697423464577673839506085036353734448316000 : ℝ) + (265253817034542751551903861804526451793839679539372119292573853988892352307928547941339118401854362029070546208315022372364137209541535017257302655065698287030817098379634864960970495829140871811241104896509736100719311/27822036233064157261274823803275893654533757106699381252800640404138693209138584884320438520232379503449223503990758012096979294264618207234496599959178176132186620124741178452251189317322888516561387416714464544000 : ℝ) * r) * ⟪gs, gs⟫
          + ((1031819889448972262193874861530738796288376927379326407504417172401758360919212690104585053213387328399181154052708947554515497489000211685374091605757820283668594648239700894454801575406183619587/37647598003092486875986992027926925531309624720474767110181901768155033312656272757940375078631432605956389844782436526669322710185774092370763332354348711732288836919753042518176867224158000 : ℝ) + (265253817034542751551903861804526451793839679539372119292573853988892352307928547941339118401854362029070546208315022372364137209541535017257302655065698287030817098379634864960970495829140871811241104896509736100719311/13911018116532078630637411901637946827266878553349690626400320202069346604569292442160219260116189751724611751995379006048489647132309103617248299979589088066093310062370589226125594658661444258280693708357232272000 : ℝ) * r) * ⟪gs, s 7⟫
          + ((52776014904977728567741600025768405190733766293862841765647131886999667024876121902861325266284332351730358659356191953936097131374355438670335183431992520005290787509173260930588810928046839/3886604862756670301552365872908369951097881042737290776873163863950346700320680613011962533281518877402197888275686421996523275712153418920225399510075745804190247965699999227603042092000 : ℝ) + (265253817034542751551903861804526451793839679539372119292573853988892352307928547941339118401854362029070546208315022372364137209541535017257302655065698287030817098379634864960970495829140871811241104896509736100719311/27822036233064157261274823803275893654533757106699381252800640404138693209138584884320438520232379503449223503990758012096979294264618207234496599959178176132186620124741178452251189317322888516561387416714464544000 : ℝ) * r) * ⟪s 7, s 7⟫)) := by
    simp only [SilverE.chainPot, silver15_R3, e8, e9, e10, e11, e12, e13, e14, e15]
    gram_expand
    ring
  rw [show r ^ 2 - 2 = 0 by rw [hr2]; norm_num, zero_mul, add_zero] at key
  rw [← sub_nonneg, key]
  clear key
  refine (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg ?_ ?_) ?_) ?_) ?_) ?_)
  · refine (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg ?_ ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_)
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sub_nonneg.mpr (hFu 7)))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hF 7 8)))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hF 7 9)))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hF 7 10)))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sub_nonneg.mpr (hF 7 11)))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hF 7 12)))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hF 7 13)))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hF 7 14)))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hF 7 15)))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sub_nonneg.mpr (hFu 8)))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sub_nonneg.mpr (hF 8 9)))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hF 8 10)))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hF 8 11)))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hF 8 13)))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hF 8 14)))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sub_nonneg.mpr (hFu 9)))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hF 9 8)))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sub_nonneg.mpr (hF 9 10)))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hF 9 11)))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hF 9 12)))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hF 9 13)))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hF 9 14)))
  · refine (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg ?_ ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_)
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hF 9 15)))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hFu 10)))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hF 10 9)))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sub_nonneg.mpr (hF 10 11)))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hF 10 12)))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hF 10 13)))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hF 10 14)))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hF 10 15)))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sub_nonneg.mpr (hFu 11)))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hF 11 9)))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sub_nonneg.mpr (hF 11 10)))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sub_nonneg.mpr (hF 11 12)))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sub_nonneg.mpr (hF 11 13)))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hF 11 14)))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hF 11 15)))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hFu 12)))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hF 12 8)))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hF 12 10)))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hF 12 11)))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sub_nonneg.mpr (hF 12 13)))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hF 12 14)))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hF 12 15)))
  · refine (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg ?_ ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_)
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sub_nonneg.mpr (hFu 13)))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hF 13 8)))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hF 13 9)))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hF 13 11)))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hF 13 12)))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sub_nonneg.mpr (hF 13 14)))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sub_nonneg.mpr (hF 13 15)))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sub_nonneg.mpr (hFu 14)))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hF 14 8)))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hF 14 10)))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hF 14 12)))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hF 14 13)))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sub_nonneg.mpr (hF 14 15)))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hFu 15)))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hF 15 8)))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hF 15 9)))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hF 15 10)))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hF 15 11)))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hF 15 12)))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hF 15 13)))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hF 15 14)))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hHu 7 (by norm_num) (by norm_num))))
  · refine (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg ?_ ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_)
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sub_nonneg.mpr (hH 7 8 (by norm_num) (by norm_num) (by norm_num) (by norm_num))))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hH 7 9 (by norm_num) (by norm_num) (by norm_num) (by norm_num))))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hH 7 10 (by norm_num) (by norm_num) (by norm_num) (by norm_num))))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hH 7 11 (by norm_num) (by norm_num) (by norm_num) (by norm_num))))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hH 7 12 (by norm_num) (by norm_num) (by norm_num) (by norm_num))))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hH 7 13 (by norm_num) (by norm_num) (by norm_num) (by norm_num))))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hH 7 14 (by norm_num) (by norm_num) (by norm_num) (by norm_num))))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sub_nonneg.mpr (hH 7 15 (by norm_num) (by norm_num) (by norm_num) (by norm_num))))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sub_nonneg.mpr (hHu 8 (by norm_num) (by norm_num))))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sub_nonneg.mpr (hH 8 7 (by norm_num) (by norm_num) (by norm_num) (by norm_num))))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hH 8 9 (by norm_num) (by norm_num) (by norm_num) (by norm_num))))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hH 8 10 (by norm_num) (by norm_num) (by norm_num) (by norm_num))))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hH 8 11 (by norm_num) (by norm_num) (by norm_num) (by norm_num))))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hH 8 12 (by norm_num) (by norm_num) (by norm_num) (by norm_num))))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hH 8 13 (by norm_num) (by norm_num) (by norm_num) (by norm_num))))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hH 8 14 (by norm_num) (by norm_num) (by norm_num) (by norm_num))))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hH 8 15 (by norm_num) (by norm_num) (by norm_num) (by norm_num))))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hHu 9 (by norm_num) (by norm_num))))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sub_nonneg.mpr (hH 9 10 (by norm_num) (by norm_num) (by norm_num) (by norm_num))))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sub_nonneg.mpr (hH 9 11 (by norm_num) (by norm_num) (by norm_num) (by norm_num))))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hH 9 12 (by norm_num) (by norm_num) (by norm_num) (by norm_num))))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hH 9 13 (by norm_num) (by norm_num) (by norm_num) (by norm_num))))
  · refine (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg ?_ ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_)
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hH 9 14 (by norm_num) (by norm_num) (by norm_num) (by norm_num))))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hHu 10 (by norm_num) (by norm_num))))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hH 10 9 (by norm_num) (by norm_num) (by norm_num) (by norm_num))))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sub_nonneg.mpr (hH 10 11 (by norm_num) (by norm_num) (by norm_num) (by norm_num))))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hH 10 12 (by norm_num) (by norm_num) (by norm_num) (by norm_num))))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hH 10 13 (by norm_num) (by norm_num) (by norm_num) (by norm_num))))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hH 10 14 (by norm_num) (by norm_num) (by norm_num) (by norm_num))))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hH 10 15 (by norm_num) (by norm_num) (by norm_num) (by norm_num))))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hHu 11 (by norm_num) (by norm_num))))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sub_nonneg.mpr (hH 11 9 (by norm_num) (by norm_num) (by norm_num) (by norm_num))))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hH 11 10 (by norm_num) (by norm_num) (by norm_num) (by norm_num))))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sub_nonneg.mpr (hH 11 12 (by norm_num) (by norm_num) (by norm_num) (by norm_num))))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sub_nonneg.mpr (hH 11 13 (by norm_num) (by norm_num) (by norm_num) (by norm_num))))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hH 11 14 (by norm_num) (by norm_num) (by norm_num) (by norm_num))))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hH 11 15 (by norm_num) (by norm_num) (by norm_num) (by norm_num))))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sub_nonneg.mpr (hHu 12 (by norm_num) (by norm_num))))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hH 12 9 (by norm_num) (by norm_num) (by norm_num) (by norm_num))))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hH 12 10 (by norm_num) (by norm_num) (by norm_num) (by norm_num))))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sub_nonneg.mpr (hH 12 11 (by norm_num) (by norm_num) (by norm_num) (by norm_num))))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sub_nonneg.mpr (hH 12 13 (by norm_num) (by norm_num) (by norm_num) (by norm_num))))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hH 12 14 (by norm_num) (by norm_num) (by norm_num) (by norm_num))))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hH 12 15 (by norm_num) (by norm_num) (by norm_num) (by norm_num))))
  · refine (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg ?_ ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_)
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hHu 13 (by norm_num) (by norm_num))))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hH 13 9 (by norm_num) (by norm_num) (by norm_num) (by norm_num))))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hH 13 10 (by norm_num) (by norm_num) (by norm_num) (by norm_num))))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hH 13 11 (by norm_num) (by norm_num) (by norm_num) (by norm_num))))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hH 13 12 (by norm_num) (by norm_num) (by norm_num) (by norm_num))))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sub_nonneg.mpr (hH 13 14 (by norm_num) (by norm_num) (by norm_num) (by norm_num))))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sub_nonneg.mpr (hH 13 15 (by norm_num) (by norm_num) (by norm_num) (by norm_num))))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hHu 14 (by norm_num) (by norm_num))))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hH 14 9 (by norm_num) (by norm_num) (by norm_num) (by norm_num))))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hH 14 10 (by norm_num) (by norm_num) (by norm_num) (by norm_num))))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hH 14 11 (by norm_num) (by norm_num) (by norm_num) (by norm_num))))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hH 14 12 (by norm_num) (by norm_num) (by norm_num) (by norm_num))))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hH 14 13 (by norm_num) (by norm_num) (by norm_num) (by norm_num))))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sub_nonneg.mpr (hH 14 15 (by norm_num) (by norm_num) (by norm_num) (by norm_num))))
    · exact (mul_nonneg (SilverE.lin_nonneg hlo hhi (by norm_num) (by norm_num)) (sub_nonneg.mpr (hHu 15 (by norm_num) (by norm_num))))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hH 15 9 (by norm_num) (by norm_num) (by norm_num) (by norm_num))))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hH 15 10 (by norm_num) (by norm_num) (by norm_num) (by norm_num))))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hH 15 11 (by norm_num) (by norm_num) (by norm_num) (by norm_num))))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hH 15 12 (by norm_num) (by norm_num) (by norm_num) (by norm_num))))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hH 15 13 (by norm_num) (by norm_num) (by norm_num) (by norm_num))))
    · exact (mul_nonneg (by norm_num) (sub_nonneg.mpr (hH 15 14 (by norm_num) (by norm_num) (by norm_num) (by norm_num))))
    · exact (silver15_psd3 hr hr2 _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _)

/-- **The chain, algebraic form** (`r` plays the role of `√2`):
`4 S (F_15 - F_u) ≤ ‖x₀ - u‖²` with `S = ρ^4 - 1`, from the interpolation inequalities only. -/
theorem silver15_chain {x g s : ℕ → E} {xs gs : E} {fv hv : ℕ → ℝ} {fs hs r : ℝ}
    (hr : 0 < r) (hr2 : r ^ 2 = 2)
    (hF : ∀ i j : ℕ, fv j + ⟪g j, x i - x j⟫ + 1 / 2 * ‖g j - g i‖ ^ 2 ≤ fv i)
    (hFu : ∀ j : ℕ, fv j + ⟪g j, xs - x j⟫ + 1 / 2 * ‖g j - gs‖ ^ 2 ≤ fs)
    (hFu' : ∀ i : ℕ, fs + ⟪gs, x i - xs⟫ + 1 / 2 * ‖gs - g i‖ ^ 2 ≤ fv i)
    (hH : ∀ i j : ℕ, 1 ≤ i → i ≤ 15 → 1 ≤ j → j ≤ 15 → hv j + ⟪s j, x i - x j⟫ ≤ hv i)
    (hHu : ∀ j : ℕ, 1 ≤ j → j ≤ 15 → hv j + ⟪s j, xs - x j⟫ ≤ hs)
    (e1 : s 1 = ((1/2 : ℝ) * r) • (x 0 - x 1) - g 0)
    (e2 : s 2 = (1/2 : ℝ) • (x 1 - x 2) - g 1)
    (e3 : s 3 = ((1/2 : ℝ) * r) • (x 2 - x 3) - g 2)
    (e4 : s 4 = ((1 : ℝ) + (-1/2 : ℝ) * r) • (x 3 - x 4) - g 3)
    (e5 : s 5 = ((1/2 : ℝ) * r) • (x 4 - x 5) - g 4)
    (e6 : s 6 = (1/2 : ℝ) • (x 5 - x 6) - g 5)
    (e7 : s 7 = ((1/2 : ℝ) * r) • (x 6 - x 7) - g 6)
    (e8 : s 8 = ((1/2 : ℝ) + (-1/4 : ℝ) * r) • (x 7 - x 8) - g 7)
    (e9 : s 9 = ((1/2 : ℝ) * r) • (x 8 - x 9) - g 8)
    (e10 : s 10 = (1/2 : ℝ) • (x 9 - x 10) - g 9)
    (e11 : s 11 = ((1/2 : ℝ) * r) • (x 10 - x 11) - g 10)
    (e12 : s 12 = ((1 : ℝ) + (-1/2 : ℝ) * r) • (x 11 - x 12) - g 11)
    (e13 : s 13 = ((1/2 : ℝ) * r) • (x 12 - x 13) - g 12)
    (e14 : s 14 = (1/2 : ℝ) • (x 13 - x 14) - g 13)
    (e15 : s 15 = ((1/2 : ℝ) * r) • (x 14 - x 15) - g 14) :
    ((64 : ℝ) + (48 : ℝ) * r) * (fv 15 + hv 15 - (fs + hs)) ≤ ‖x 0 - xs‖ ^ 2 :=
  (silver15_link3 hr hr2 hF hFu hFu' hH hHu e8 e9 e10 e11 e12 e13 e14 e15).trans
    ((silver15_link2 hr hr2 hF hFu hFu' hH hHu e4 e5 e6 e7).trans
    ((silver15_link1 hr hr2 hF hFu hFu' hH hHu e2 e3).trans
    ((silver15_link0 hr hr2 hF hFu hFu' hH hHu e1))))

end Certificate15

section FunctionLevel15

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- **15-step silver schedule, upper bound** (`L = 1`, any real inner product space, any comparison
point `xs ∈ D`): if `f` is convex with 1-Lipschitz gradient, `h` is convex on `D`, and
`x₁, …, x_15` are the proximal gradient iterates with the silver stepsizes `π_1, …, π_15`, then
`F(x_15) - F(xs) ≤ ‖x₀ - xs‖² / (4(ρ^4 - 1))`, `ρ = 1 + √2`. -/
theorem silver15_rate_prox {f h : E → ℝ} {f' : E → E} {D : Set E} {x : ℕ → E} {xs : E}
    (hconv : ConvexOn ℝ univ f) (hf : ∀ z, HasGradAt f (f' z) z) (hL : GradLipschitz f' 1)
    (hh : ConvexOn ℝ D h) (hxs : xs ∈ D)
    (hp : ∀ i, i < 15 → IsProxWithin h D (SilverE.silverStep (i + 1))
      (x i - SilverE.silverStep (i + 1) • f' (x i)) (x (i + 1))) :
    f (x 15) + h (x 15) - (f xs + h xs) ≤ ‖x 0 - xs‖ ^ 2 / (4 * ((1 + Real.sqrt 2) ^ 4 - 1)) := by
  have hr : (0 : ℝ) < Real.sqrt 2 := Real.sqrt_pos.mpr two_pos
  have hr2 : Real.sqrt 2 ^ 2 = 2 := Real.sq_sqrt two_pos.le
  have hst : ∀ i, i < 15 → IsProxGradStep f' h D (SilverE.silverStep (i + 1)) (x i) (x (i + 1)) :=
    fun i hi => isProxGradStep_of_prox (SilverE.silverStep_pos (i + 1)).ne' hh (hp i hi)
  have I : ∀ y z : E, f y + ⟪f' y, z - y⟫ + 1 / 2 * ‖f' y - f' z‖ ^ 2 ≤ f z := by
    intro y z
    have := smooth_convex_interp one_pos hconv hf hL y z
    rw [mul_one] at this
    exact this
  set s : ℕ → E := fun j => (SilverE.silverStep j)⁻¹ • (x (j - 1) - x j) - f' (x (j - 1)) with hsdef
  have hH : ∀ i j : ℕ, 1 ≤ i → i ≤ 15 → 1 ≤ j → j ≤ 15 → h (x j) + ⟪s j, x i - x j⟫ ≤ h (x i) := by
    intro i j hi1 hi2 hj1 hj2
    obtain ⟨i', rfl⟩ : ∃ i', i = i' + 1 := ⟨i - 1, by omega⟩
    obtain ⟨j', rfl⟩ : ∃ j', j = j' + 1 := ⟨j - 1, by omega⟩
    exact (hst j' (by omega)).2 (x (i' + 1)) (hst i' (by omega)).1
  have hHu : ∀ j : ℕ, 1 ≤ j → j ≤ 15 → h (x j) + ⟪s j, xs - x j⟫ ≤ h xs := by
    intro j hj1 hj2
    obtain ⟨j', rfl⟩ : ∃ j', j = j' + 1 := ⟨j - 1, by omega⟩
    exact (hst j' (by omega)).2 xs hxs
  have e1 : s 1 = ((1/2 : ℝ) * Real.sqrt 2) • (x 0 - x 1) - f' (x 0) := by
    show (SilverE.silverStep 1)⁻¹ • (x 0 - x 1) - f' (x 0) = _
    rw [SilverE.silverStep_inv_0 (t := 1) (by decide)]
  have e2 : s 2 = (1/2 : ℝ) • (x 1 - x 2) - f' (x 1) := by
    show (SilverE.silverStep 2)⁻¹ • (x 1 - x 2) - f' (x 1) = _
    rw [SilverE.silverStep_inv_1 (t := 2) (by decide)]
  have e3 : s 3 = ((1/2 : ℝ) * Real.sqrt 2) • (x 2 - x 3) - f' (x 2) := by
    show (SilverE.silverStep 3)⁻¹ • (x 2 - x 3) - f' (x 2) = _
    rw [SilverE.silverStep_inv_0 (t := 3) (by decide)]
  have e4 : s 4 = ((1 : ℝ) + (-1/2 : ℝ) * Real.sqrt 2) • (x 3 - x 4) - f' (x 3) := by
    show (SilverE.silverStep 4)⁻¹ • (x 3 - x 4) - f' (x 3) = _
    rw [SilverE.silverStep_inv_2 (t := 4) (by decide)]
  have e5 : s 5 = ((1/2 : ℝ) * Real.sqrt 2) • (x 4 - x 5) - f' (x 4) := by
    show (SilverE.silverStep 5)⁻¹ • (x 4 - x 5) - f' (x 4) = _
    rw [SilverE.silverStep_inv_0 (t := 5) (by decide)]
  have e6 : s 6 = (1/2 : ℝ) • (x 5 - x 6) - f' (x 5) := by
    show (SilverE.silverStep 6)⁻¹ • (x 5 - x 6) - f' (x 5) = _
    rw [SilverE.silverStep_inv_1 (t := 6) (by decide)]
  have e7 : s 7 = ((1/2 : ℝ) * Real.sqrt 2) • (x 6 - x 7) - f' (x 6) := by
    show (SilverE.silverStep 7)⁻¹ • (x 6 - x 7) - f' (x 6) = _
    rw [SilverE.silverStep_inv_0 (t := 7) (by decide)]
  have e8 : s 8 = ((1/2 : ℝ) + (-1/4 : ℝ) * Real.sqrt 2) • (x 7 - x 8) - f' (x 7) := by
    show (SilverE.silverStep 8)⁻¹ • (x 7 - x 8) - f' (x 7) = _
    rw [SilverE.silverStep_inv_3 (t := 8) (by decide)]
  have e9 : s 9 = ((1/2 : ℝ) * Real.sqrt 2) • (x 8 - x 9) - f' (x 8) := by
    show (SilverE.silverStep 9)⁻¹ • (x 8 - x 9) - f' (x 8) = _
    rw [SilverE.silverStep_inv_0 (t := 9) (by decide)]
  have e10 : s 10 = (1/2 : ℝ) • (x 9 - x 10) - f' (x 9) := by
    show (SilverE.silverStep 10)⁻¹ • (x 9 - x 10) - f' (x 9) = _
    rw [SilverE.silverStep_inv_1 (t := 10) (by decide)]
  have e11 : s 11 = ((1/2 : ℝ) * Real.sqrt 2) • (x 10 - x 11) - f' (x 10) := by
    show (SilverE.silverStep 11)⁻¹ • (x 10 - x 11) - f' (x 10) = _
    rw [SilverE.silverStep_inv_0 (t := 11) (by decide)]
  have e12 : s 12 = ((1 : ℝ) + (-1/2 : ℝ) * Real.sqrt 2) • (x 11 - x 12) - f' (x 11) := by
    show (SilverE.silverStep 12)⁻¹ • (x 11 - x 12) - f' (x 11) = _
    rw [SilverE.silverStep_inv_2 (t := 12) (by decide)]
  have e13 : s 13 = ((1/2 : ℝ) * Real.sqrt 2) • (x 12 - x 13) - f' (x 12) := by
    show (SilverE.silverStep 13)⁻¹ • (x 12 - x 13) - f' (x 12) = _
    rw [SilverE.silverStep_inv_0 (t := 13) (by decide)]
  have e14 : s 14 = (1/2 : ℝ) • (x 13 - x 14) - f' (x 13) := by
    show (SilverE.silverStep 14)⁻¹ • (x 13 - x 14) - f' (x 13) = _
    rw [SilverE.silverStep_inv_1 (t := 14) (by decide)]
  have e15 : s 15 = ((1/2 : ℝ) * Real.sqrt 2) • (x 14 - x 15) - f' (x 14) := by
    show (SilverE.silverStep 15)⁻¹ • (x 14 - x 15) - f' (x 14) = _
    rw [SilverE.silverStep_inv_0 (t := 15) (by decide)]
  have key := silver15_chain (x := x) (g := fun i => f' (x i)) (s := s) (fv := fun i => f (x i))
    (hv := fun i => h (x i)) (xs := xs) (gs := f' xs) (fs := f xs) (hs := h xs) hr hr2
    (fun i j => I (x j) (x i)) (fun j => I (x j) xs) (fun i => I xs (x i)) hH hHu e1 e2 e3 e4 e5 e6 e7 e8 e9 e10 e11 e12 e13 e14 e15
  have hpos : (0 : ℝ) < ((64 : ℝ) + (48 : ℝ) * Real.sqrt 2) := by positivity
  beta_reduce at key
  rw [silver15_const, le_div_iff₀ hpos]
  linarith

/-- The same bound with the genuine minimiser (as in `silver7_exact`). -/
theorem silver15_upper_bound {f h : E → ℝ} {f' : E → E} {D : Set E} {x : ℕ → E} {xs : E}
    (hconv : ConvexOn ℝ univ f) (hf : ∀ z, HasGradAt f (f' z) z) (hL : GradLipschitz f' 1)
    (hh : ConvexOn ℝ D h) (hmin : IsMinimizerWithin f h D xs)
    (hp : ∀ i, i < 15 → IsProxWithin h D (SilverE.silverStep (i + 1))
      (x i - SilverE.silverStep (i + 1) • f' (x i)) (x (i + 1))) :
    f (x 15) + h (x 15) - (f xs + h xs) ≤ ‖x 0 - xs‖ ^ 2 / (4 * ((1 + Real.sqrt 2) ^ 4 - 1)) :=
  silver15_rate_prox hconv hf hL hh hmin.1 hp

/-- **15-step silver, upper bound for general `L > 0`** (stepsizes `π_t / L`, any comparison
point `xs ∈ D`). -/
theorem silver15_rate_prox_general_L {f h : E → ℝ} {f' : E → E} {D : Set E} {x : ℕ → E} {xs : E}
    {L : ℝ} (hLpos : 0 < L)
    (hconv : ConvexOn ℝ univ f) (hf : ∀ z, HasGradAt f (f' z) z) (hL : GradLipschitz f' L)
    (hh : ConvexOn ℝ D h) (hxs : xs ∈ D)
    (hp : ∀ i, i < 15 → IsProxWithin h D (SilverE.silverStep (i + 1) / L)
      (x i - (SilverE.silverStep (i + 1) / L) • f' (x i)) (x (i + 1))) :
    f (x 15) + h (x 15) - (f xs + h xs)
      ≤ L * ‖x 0 - xs‖ ^ 2 / (4 * ((1 + Real.sqrt 2) ^ 4 - 1)) := by
  have hLi : 0 < L⁻¹ := inv_pos.mpr hLpos
  have hlip : GradLipschitz (fun z => L⁻¹ • f' z) 1 := by
    have := scale_gradLipschitz hLi hL
    rwa [inv_mul_cancel₀ hLpos.ne'] at this
  have key := silver15_rate_prox (scale_convexOn hLi hconv)
    (fun z => scale_hasGradAt L⁻¹ (hf z)) hlip (scale_convexOn hLi hh) hxs
    (fun i hi => scale_isProxWithin hLi (SilverE.silverStep_pos (i + 1))
      (div_eq_mul_inv _ _).symm (hp i hi))
  have e : L⁻¹ * f (x 15) + L⁻¹ * h (x 15) - (L⁻¹ * f xs + L⁻¹ * h xs)
      = L⁻¹ * (f (x 15) + h (x 15) - (f xs + h xs)) := by ring
  rw [e, inv_mul_le_iff₀ hLpos] at key
  rw [mul_div_assoc]
  exact key

end FunctionLevel15

/-! ### Lower bound and exact value -/

/-- **Lower-bound instance for the 15-step silver schedule.**  For every `R > 0` there is a
one-dimensional instance (`f = 0`, `h = b|·|`, `b = R/(2(ρ^4 - 1))`, `x₀ = R`, `x_* = 0` a genuine
minimiser, `h` finite everywhere) satisfying every hypothesis of `silver15_rate_prox`, with
`‖x₀ - x_*‖ = R` and `F(x_15) - F(x_*) = R² / (4(ρ^4 - 1))`. -/
theorem silver15_lower_instance {R : ℝ} (hR : 0 < R) :
    ∃ (f h f' : ℝ → ℝ) (x : ℕ → ℝ) (xs : ℝ),
      ConvexOn ℝ univ f ∧ (∀ z, HasGradAt f (f' z) z) ∧ GradLipschitz f' 1 ∧
      ConvexOn ℝ univ h ∧ IsMinimizerWithin f h univ xs ∧
      (∀ i, i < 15 → IsProxWithin h univ (SilverE.silverStep (i + 1))
        (x i - SilverE.silverStep (i + 1) • f' (x i)) (x (i + 1))) ∧
      ‖x 0 - xs‖ = R ∧
      f (x 15) + h (x 15) - (f xs + h xs) = R ^ 2 / (4 * ((1 + Real.sqrt 2) ^ 4 - 1)) := by
  have hS := silver15_sum_steps
  have hSpos : 0 < (1 + Real.sqrt 2) ^ 4 - 1 := by
    rw [← hS]
    exact Finset.sum_pos (fun t _ => SilverE.silverStep_pos _) ⟨0, by simp⟩
  have hS0 : (1 + Real.sqrt 2) ^ 4 - 1 ≠ 0 := hSpos.ne'
  obtain ⟨x, hx0, hxn, hprox⟩ := SilverE.seq_lower (α := SilverE.silverStep)
    (fun t => SilverE.silverStep_pos t) hS hSpos hR
  have hb0 : 0 ≤ R / (2 * ((1 + Real.sqrt 2) ^ 4 - 1)) := by positivity
  refine ⟨fun _ => 0, fun y => R / (2 * ((1 + Real.sqrt 2) ^ 4 - 1)) * |y|, fun _ => 0, x, 0,
    convexOn_const 0 convex_univ, Silver3.hasGradAt_zero, ?_, Silver3.convexOn_mul_abs hb0, ?_,
    hprox, ?_, ?_⟩
  · intro y z
    simp
  · refine ⟨mem_univ _, fun y _ => ?_⟩
    have : 0 ≤ R / (2 * ((1 + Real.sqrt 2) ^ 4 - 1)) * |y| := mul_nonneg hb0 (abs_nonneg y)
    simpa using this
  · rw [hx0]
    simp [abs_of_pos hR]
  · rw [hxn]
    have hR2 : |R / 2| = R / 2 := abs_of_pos (by linarith)
    simp only [hR2, abs_zero, mul_zero, add_zero, zero_add, sub_zero]
    field_simp
    ring

/-- **The constant of the 15-step silver bound cannot be improved.** -/
theorem silver15_constant_optimal (c : ℝ)
    (hc : ∀ (f h f' : ℝ → ℝ) (x : ℕ → ℝ) (xs : ℝ),
      ConvexOn ℝ univ f → (∀ z, HasGradAt f (f' z) z) → GradLipschitz f' 1 →
      ConvexOn ℝ univ h → IsMinimizerWithin f h univ xs →
      (∀ i, i < 15 → IsProxWithin h univ (SilverE.silverStep (i + 1))
        (x i - SilverE.silverStep (i + 1) • f' (x i)) (x (i + 1))) →
      f (x 15) + h (x 15) - (f xs + h xs) ≤ c * ‖x 0 - xs‖ ^ 2) :
    1 / (4 * ((1 + Real.sqrt 2) ^ 4 - 1)) ≤ c := by
  obtain ⟨f, h, f', x, xs, h1, h2, h3, h4, h5, hp, hn, hg⟩ := silver15_lower_instance one_pos
  have := hc f h f' x xs h1 h2 h3 h4 h5 hp
  rw [hg, hn] at this
  simpa using this

/-- **Exact worst-case constant of the 15-step silver schedule, `L = 1`.**
1. Upper bound in every real inner product space, for every comparison point `xs ∈ D`.
2. Attainment on `E = ℝ` for every `R > 0`. -/
theorem silver15_exact :
    (∀ (E : Type) [NormedAddCommGroup E] [InnerProductSpace ℝ E]
      (f h : E → ℝ) (f' : E → E) (D : Set E) (x : ℕ → E) (xs : E),
      ConvexOn ℝ univ f → (∀ z, HasGradAt f (f' z) z) → GradLipschitz f' 1 →
      ConvexOn ℝ D h → xs ∈ D →
      (∀ i, i < 15 → IsProxWithin h D (SilverE.silverStep (i + 1))
        (x i - SilverE.silverStep (i + 1) • f' (x i)) (x (i + 1))) →
      f (x 15) + h (x 15) - (f xs + h xs) ≤ ‖x 0 - xs‖ ^ 2 / (4 * ((1 + Real.sqrt 2) ^ 4 - 1))) ∧
    (∀ R : ℝ, 0 < R →
      ∃ (f h f' : ℝ → ℝ) (x : ℕ → ℝ) (xs : ℝ),
        ConvexOn ℝ univ f ∧ (∀ z, HasGradAt f (f' z) z) ∧ GradLipschitz f' 1 ∧
        ConvexOn ℝ univ h ∧ IsMinimizerWithin f h univ xs ∧
        (∀ i, i < 15 → IsProxWithin h univ (SilverE.silverStep (i + 1))
          (x i - SilverE.silverStep (i + 1) • f' (x i)) (x (i + 1))) ∧
        ‖x 0 - xs‖ = R ∧
        f (x 15) + h (x 15) - (f xs + h xs) = R ^ 2 / (4 * ((1 + Real.sqrt 2) ^ 4 - 1))) :=
  ⟨fun _ _ _ _ _ _ _ _ _ hconv hf hL hh hxs hp => silver15_rate_prox hconv hf hL hh hxs hp,
    fun _ hR => silver15_lower_instance hR⟩

/-- The set of 15-step silver gaps over one-dimensional finite-valued `L`-instances (stepsizes
`π_t / L`, `xs` a minimiser) with `‖x₀ - x_*‖ = R`. -/
def silver15GapSetL (L R : ℝ) : Set ℝ :=
  {v | ∃ (f h f' : ℝ → ℝ) (x : ℕ → ℝ) (xs : ℝ),
    ConvexOn ℝ univ f ∧ (∀ z, HasGradAt f (f' z) z) ∧ GradLipschitz f' L ∧
    ConvexOn ℝ univ h ∧ IsMinimizerWithin f h univ xs ∧
    (∀ i, i < 15 → IsProxWithin h univ (SilverE.silverStep (i + 1) / L)
      (x i - (SilverE.silverStep (i + 1) / L) • f' (x i)) (x (i + 1))) ∧
    ‖x 0 - xs‖ = R ∧ f (x 15) + h (x 15) - (f xs + h xs) = v}

/-- **15-step silver, exact value for general `L > 0` (real line)**: the worst gap is
`L R² / (4(ρ^4 - 1))`.  (The upper bound holds in every real inner product space:
`silver15_rate_prox_general_L`.) -/
theorem silver15_exact_general_L {L R : ℝ} (hL : 0 < L) (hR : 0 < R) :
    IsGreatest (silver15GapSetL L R) (L * R ^ 2 / (4 * ((1 + Real.sqrt 2) ^ 4 - 1))) := by
  refine ⟨?_, ?_⟩
  · obtain ⟨f, h, f', x, xs, c1, c2, c3, c4, c5, hp, hn, hg⟩ := silver15_lower_instance hR
    refine ⟨fun z => L * f z, fun z => L * h z, fun z => L • f' z, x, xs,
      scale_convexOn hL c1, fun z => scale_hasGradAt L (c2 z), ?_, scale_convexOn hL c4,
      scale_isMinimizerWithin hL c5,
      fun i hi => scale_isProxWithin hL (div_pos (SilverE.silverStep_pos (i + 1)) hL)
        (div_mul_cancel₀ _ hL.ne') (hp i hi), hn, ?_⟩
    · have := scale_gradLipschitz hL c3
      rwa [mul_one] at this
    · show L * f (x 15) + L * h (x 15) - (L * f xs + L * h xs) = _
      rw [mul_div_assoc, ← hg]
      ring
  · rintro v ⟨f, h, f', x, xs, c1, c2, c3, c4, c5, hp, hn, rfl⟩
    have := silver15_rate_prox_general_L hL c1 c2 c3 c4 c5.1 hp
    rwa [hn] at this

end ProxExactRates
