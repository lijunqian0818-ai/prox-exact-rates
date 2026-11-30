import ProxExactRates.OneStepExact

/-!
# The dimension-one proposition: one proximal gradient step on the real line (`L = 1`)

On `E = ℝ` the exact worst case of one proximal gradient step is

`W₁ α = max (1/(4α)) ((α-1)²/2)`,

which is strictly smaller than the constant `W α` of the one-step theorem on the open middle
regime `(3/2, 1 + 1/√2)`.  The proof follows the paper (appendix "Dimension one"): on the line the
monotonicity of `f'` and of the subdifferential of `h` are statements about *signs* of
scalars, and a case analysis on the sign of `x₁ - x_*` finishes.

Main results ((a)-(d) are the parts of the proposition as stated in the paper):

* `onedim_core`            : the scalar statement (facts (F1)-(F3) of that proof ⟹ bound).
* `one_step_le_W₁`         : (a) upper bound `F x₁ - F x_* ≤ W₁ α * (x₀ - x_*)²` (any domain `D`).
* `W₁_attained_real`       : (b) equality is attained (instances `lower_short_real`,
                             `lower_long_real`).
* `one_step_exact_real_W₁` : (a)+(b) as `IsGreatest (gapSet ℝ α R) (W₁ α * R²)`, every `α > 0`.
* `W₁_eq_W_of_le`, `W₁_eq_W_of_ge`, `W₁_lt_W` : (c) comparison with `W`.
* `one_step_real_lt_W`, `W_not_attained_real` : the dimension effect on `(3/2, 1 + 1/√2)`.
* `W₁_lt_one_sixth`        : part of (d): on the line some stepsize beats `W (3/2) = 1/6`.
-/

open InnerProductSpace Set
open scoped RealInnerProductSpace

namespace ProxExactRates

/-- The exact one-step worst-case constant on the real line (dimension-one proposition, `L = 1`). -/
noncomputable def W₁ (α : ℝ) : ℝ := max (1 / (4 * α)) ((α - 1) ^ 2 / 2)

theorem W₁_nonneg {α : ℝ} (hα : 0 < α) : 0 ≤ W₁ α :=
  le_max_of_le_left (by positivity)

theorem W₁_pos {α : ℝ} (hα : 0 < α) : 0 < W₁ α :=
  lt_max_of_lt_left (by positivity)

/-! ### The scalar core of the proof -/

/-- Sign transfer on the line: if `a * b ≥ 0`, `|a| ≤ |b|` and `b ≥ 0`, then `a ≥ 0`.
(When `b = 0` the Lipschitz bound forces `a = 0`.) -/
private theorem sign_aux {a b : ℝ} (m : 0 ≤ a * b) (l : |a| ≤ |b|) (hb : 0 ≤ b) : 0 ≤ a := by
  rcases hb.eq_or_lt with h0 | hpos
  · rw [← h0, abs_zero] at l
    exact (abs_nonpos_iff.mp l).ge
  · by_contra h
    have := mul_neg_of_neg_of_pos (not_le.mp h) hpos
    linarith

/-- **Scalar core, case `d = x₀ - x_* ≥ 0`.**  Here `u = x₁ - x_*`, `g0, g1, gs` are the
gradients at `x₀, x₁, x_*`, `s1` is the subgradient of `h` at `x₁`, and `gap = F x₁ - F x_*`.
Hypotheses: the step relation, (F1) for the pairs `(x₀, x_*)` and `(x₀, x₁)`, (F2), (F3). -/
theorem onedim_core_nonneg {α d u g0 g1 gs s1 gap : ℝ} (hα : 0 < α) (hd : 0 ≤ d)
    (hstep : d - u = α * (g0 + s1))
    (m0 : 0 ≤ (g0 - gs) * d) (l0 : |g0 - gs| ≤ |d|)
    (m1 : 0 ≤ (g0 - g1) * (d - u)) (l1 : |g0 - g1| ≤ |d - u|)
    (F2 : 0 ≤ (s1 + gs) * u)
    (F3 : gap ≤ (g1 + s1) * u - (g1 - gs) ^ 2 / 2) :
    gap ≤ W₁ α * d ^ 2 := by
  have hd2 : 0 ≤ d ^ 2 := sq_nonneg d
  have he0 : 0 ≤ g0 - gs := sign_aux m0 l0 hd
  have hed : g0 - gs ≤ d := by
    have := (le_abs_self (g0 - gs)).trans l0
    rwa [abs_of_nonneg hd] at this
  rcases lt_trichotomy u 0 with hu | hu | hu
  · -- Case 3: `x₁ < x_*`
    have hs : s1 + gs ≤ 0 := by
      by_contra h
      have := mul_neg_of_pos_of_neg (not_le.mp h) hu
      linarith
    -- `d - u ≤ α (g0 - gs) ≤ α d`, i.e. `-u ≤ (α - 1) d`
    have h1 : d - u ≤ α * (g0 - gs) := by nlinarith
    have h2 : α * (g0 - gs) ≤ α * d := mul_le_mul_of_nonneg_left hed hα.le
    have hm : 0 ≤ (α - 1) * d + u := by linarith
    have hα1 : 1 < α := by
      by_contra h
      have : (α - 1) * d ≤ 0 := mul_nonpos_of_nonpos_of_nonneg (by linarith) hd
      linarith
    -- the algebraic identity of the paper's proof (multiplied by `α`), with `y = -u`
    have key : α * ((g1 + s1) * u - (g1 - gs) ^ 2 / 2)
        = (α - 1) * d * (-u) - (2 - α) / 2 * u ^ 2 - α * (-u) * (d - (g0 - gs))
          - α * (-u - (gs - g1)) ^ 2 / 2 := by
      linear_combination (-u) * hstep
    have n1 : 0 ≤ α * (-u) * (d - (g0 - gs)) :=
      mul_nonneg (mul_nonneg hα.le (by linarith)) (by linarith)
    have n2 : 0 ≤ α * (-u - (gs - g1)) ^ 2 / 2 := by positivity
    have h3 : α * gap ≤ (α - 1) * d * (-u) - (2 - α) / 2 * u ^ 2 := by
      have := mul_le_mul_of_nonneg_left F3 hα.le
      linarith
    -- `α m²/2 - α φ(y) = (m - y)(α (m - y) + 2(α - 1) y)/2 ≥ 0`, `m = (α-1) d`, `y = -u`
    have key2 : α * ((α - 1) ^ 2 / 2 * d ^ 2) - ((α - 1) * d * (-u) - (2 - α) / 2 * u ^ 2)
        = ((α - 1) * d + u) * (α * ((α - 1) * d + u) + 2 * (α - 1) * (-u)) / 2 := by
      ring
    have n3 : 0 ≤ ((α - 1) * d + u) * (α * ((α - 1) * d + u) + 2 * (α - 1) * (-u)) / 2 := by
      have : 0 ≤ α * ((α - 1) * d + u) + 2 * (α - 1) * (-u) :=
        add_nonneg (mul_nonneg hα.le hm) (mul_nonneg (by linarith) (by linarith))
      exact div_nonneg (mul_nonneg hm this) (by norm_num)
    have h4 : α * gap ≤ α * ((α - 1) ^ 2 / 2 * d ^ 2) := by linarith
    have h5 : gap ≤ (α - 1) ^ 2 / 2 * d ^ 2 := le_of_mul_le_mul_left h4 hα
    exact h5.trans (mul_le_mul_of_nonneg_right (le_max_right _ _) hd2)
  · -- Case 2: `x₁ = x_*`
    rw [hu, mul_zero] at F3
    have : 0 ≤ (g1 - gs) ^ 2 / 2 := by positivity
    have : 0 ≤ W₁ α * d ^ 2 := mul_nonneg (W₁_nonneg hα) hd2
    linarith
  · -- Case 1: `x₁ > x_*`
    have hs : 0 ≤ s1 + gs := by
      by_contra h
      have := mul_neg_of_neg_of_pos (not_le.mp h) hu
      linarith
    have hp : 0 ≤ g0 + s1 := by linarith
    have hdu : 0 ≤ d - u := by rw [hstep]; exact mul_nonneg hα.le hp
    have hg : 0 ≤ g0 - g1 := sign_aux m1 l1 hdu
    have h1 : (g1 + s1) * u ≤ (g0 + s1) * u :=
      mul_le_mul_of_nonneg_right (by linarith) hu.le
    have hu' : u = d - α * (g0 + s1) := by linarith
    have key : 1 / (4 * α) * d ^ 2 - (g0 + s1) * (d - α * (g0 + s1))
        = α * ((g0 + s1) - d / (2 * α)) ^ 2 := by
      field_simp
      ring
    have n1 : 0 ≤ α * ((g0 + s1) - d / (2 * α)) ^ 2 := by positivity
    have n2 : 0 ≤ (g1 - gs) ^ 2 / 2 := by positivity
    have h2 : (g0 + s1) * u ≤ 1 / (4 * α) * d ^ 2 := by
      rw [hu']
      linarith
    have h3 : gap ≤ 1 / (4 * α) * d ^ 2 := by linarith
    exact h3.trans (mul_le_mul_of_nonneg_right (le_max_left _ _) hd2)

/-- **Scalar core of the dimension-one proposition** (no sign assumption on `d`): the case
`d < 0` is the reflection `x ↦ -x` of the case `d ≥ 0`. -/
theorem onedim_core {α d u g0 g1 gs s1 gap : ℝ} (hα : 0 < α)
    (hstep : d - u = α * (g0 + s1))
    (m0 : 0 ≤ (g0 - gs) * d) (l0 : |g0 - gs| ≤ |d|)
    (m1 : 0 ≤ (g0 - g1) * (d - u)) (l1 : |g0 - g1| ≤ |d - u|)
    (F2 : 0 ≤ (s1 + gs) * u)
    (F3 : gap ≤ (g1 + s1) * u - (g1 - gs) ^ 2 / 2) :
    gap ≤ W₁ α * d ^ 2 := by
  rcases le_total 0 d with hd | hd
  · exact onedim_core_nonneg hα hd hstep m0 l0 m1 l1 F2 F3
  · have e1 : -g0 - -gs = -(g0 - gs) := by ring
    have e2 : -g0 - -g1 = -(g0 - g1) := by ring
    have e3 : -d - -u = -(d - u) := by ring
    have := onedim_core_nonneg (α := α) (d := -d) (u := -u) (g0 := -g0) (g1 := -g1)
      (gs := -gs) (s1 := -s1) (gap := gap) hα (by linarith) (by linarith)
      (by rw [e1, neg_mul_neg]; exact m0) (by rw [e1, abs_neg, abs_neg]; exact l0)
      (by rw [e2, e3, neg_mul_neg]; exact m1) (by rw [e2, e3, abs_neg, abs_neg]; exact l1)
      (by have : (-s1 + -gs) * -u = (s1 + gs) * u := by ring
          rw [this]; exact F2)
      (by have : (-g1 + -s1) * -u - (-g1 - -gs) ^ 2 / 2 = (g1 + s1) * u - (g1 - gs) ^ 2 / 2 := by
            ring
          rw [this]; exact F3)
    rwa [neg_sq] at this

/-! ### (a) The upper bound for functions on `ℝ` -/

private theorem inner_real (a b : ℝ) : ⟪a, b⟫ = a * b := by
  simp [mul_comm]

section Upper

variable {f h f' : ℝ → ℝ} {D : Set ℝ} {α x p xs : ℝ}

/-- **Dimension-one proposition (a), upper bound on the real line** (`L = 1`).  `f : ℝ → ℝ`
convex with 1-Lipschitz derivative `f'`, `h` convex on the convex domain `D ⊆ ℝ`, `xs` a minimiser
of `f + h` over `D`, `p = prox_{αh}(x - α f'(x))`.  Then
`F(p) - F(xs) ≤ max (1/(4α)) ((α-1)²/2) * (x - xs)²`, for every `α > 0`. -/
theorem one_step_le_W₁ (hα : 0 < α)
    (hconv : ConvexOn ℝ univ f) (hf : ∀ x, HasGradAt f (f' x) x) (hL : GradLipschitz f' 1)
    (hh : ConvexOn ℝ D h) (hmin : IsMinimizerWithin f h D xs)
    (hp : IsProxWithin h D α (x - α • f' x) p) :
    f p + h p - (f xs + h xs) ≤ W₁ α * (x - xs) ^ 2 := by
  obtain ⟨hpD, hsub⟩ := isProxGradStep_of_prox hα.ne' hh hp
  have hsubs := subgrad_of_minimizer hh (hf xs) hmin
  -- smooth convex interpolation, in scalar form
  have I : ∀ a b : ℝ, f a + f' a * (b - a) + 1 / 2 * (f' a - f' b) ^ 2 ≤ f b := by
    intro a b
    have := smooth_convex_interp one_pos hconv hf hL a b
    rw [inner_real, Real.norm_eq_abs, sq_abs] at this
    norm_num at this
    linarith
  -- (F1): monotonicity and the Lipschitz bound
  have mono : ∀ a b : ℝ, 0 ≤ (f' a - f' b) * (a - b) := by
    intro a b
    nlinarith [I a b, I b a, sq_nonneg (f' a - f' b), sq_nonneg (f' b - f' a)]
  have lip : ∀ a b : ℝ, |f' a - f' b| ≤ |a - b| := by
    intro a b
    have := hL a b
    rwa [one_mul, Real.norm_eq_abs, Real.norm_eq_abs] at this
  -- subgradient inequalities, in scalar form
  have S1 := hsub xs hmin.1
  have S2 := hsubs p hpD
  rw [inner_real] at S1 S2
  have hstep : (x - xs) - (p - xs) = α * (f' x + (α⁻¹ • (x - p) - f' x)) := by
    rw [smul_eq_mul]
    field_simp
    ring
  have e : x - xs - (p - xs) = x - p := by ring
  refine onedim_core (u := p - xs) (g0 := f' x) (g1 := f' p) (gs := f' xs)
    (s1 := α⁻¹ • (x - p) - f' x) hα hstep (mono x xs) (lip x xs) ?_ ?_ ?_ ?_
  · rw [e]; exact mono x p
  · rw [e]; exact lip x p
  · nlinarith [S1, S2]
  · nlinarith [S1, I p xs]

/-- The one-dimensional upper bound for a bundled finite-valued instance. -/
theorem OneStepInstance.gap_le_W₁ {x0 x1 : ℝ} (hα : 0 < α)
    (I : OneStepInstance α f h f' x0 x1 xs) :
    f x1 + h x1 - (f xs + h xs) ≤ W₁ α * (x0 - xs) ^ 2 :=
  one_step_le_W₁ hα I.f_convex I.f_grad I.f_lip I.h_convex I.minimizer I.prox

end Upper

/-! ### (b) Attainment and the exact value on the line -/

/-- **Dimension-one proposition (b)**: for every `α > 0` and `R > 0` the value `W₁ α * R²` is
attained by a one-dimensional instance with `‖x₀ - x_*‖ = R`. -/
theorem W₁_attained_real {α R : ℝ} (hα : 0 < α) (hR : 0 < R) :
    ∃ (f h f' : ℝ → ℝ) (x0 x1 xs : ℝ), OneStepInstance α f h f' x0 x1 xs ∧
      ‖x0 - xs‖ = R ∧ f x1 + h x1 - (f xs + h xs) = W₁ α * R ^ 2 := by
  rcases le_total ((α - 1) ^ 2 / 2) (1 / (4 * α)) with h1 | h1
  · obtain ⟨I, hn, hg⟩ := lower_short_real hα hR
    exact ⟨_, _, _, _, _, _, I, hn, by rw [W₁, max_eq_left h1]; exact hg⟩
  · obtain ⟨I, hn, hg⟩ := lower_long_real hα hR
    exact ⟨_, _, _, _, _, _, I, hn, by rw [W₁, max_eq_right h1]; exact hg⟩

/-- **Dimension-one proposition, exact value.**  On the real line, for every `α > 0` and `R > 0`,
the worst-case gap after one proximal gradient step over all finite-valued instances with
`‖x₀ - x_*‖ = R` is exactly `W₁ α * R²`, and it is attained. -/
theorem one_step_exact_real_W₁ {α R : ℝ} (hα : 0 < α) (hR : 0 < R) :
    IsGreatest (gapSet ℝ α R) (W₁ α * R ^ 2) := by
  refine ⟨W₁_attained_real hα hR, ?_⟩
  rintro v ⟨f, h, f', x0, x1, xs, I, hn, rfl⟩
  have := I.gap_le_W₁ hα
  rwa [← sq_abs, ← Real.norm_eq_abs, hn] at this

/-! ### (c) Comparison of `W₁` with `W` -/

private theorem inv_sqrt_two_sq' : (1 / Real.sqrt 2) ^ 2 = 1 / 2 := by
  rw [div_pow, Real.sq_sqrt two_pos.le]; norm_num

private theorem inv_sqrt_two_pos' : 0 < 1 / Real.sqrt 2 := by
  have : (0 : ℝ) < Real.sqrt 2 := Real.sqrt_pos.mpr two_pos
  positivity

/-- (c) `W₁ = W` on `(0, 3/2]`. -/
theorem W₁_eq_W_of_le {α : ℝ} (hα : 0 < α) (h : α ≤ 3 / 2) : W₁ α = W α := by
  rw [W_short h, W₁]
  apply max_eq_left
  rw [le_div_iff₀ (by positivity)]
  -- `2α(α-1)² ≤ 1` on `(0, 3/2]`
  rcases le_total α 1 with h1 | h1
  · have a1 : 0 ≤ α * (1 - α) := mul_nonneg hα.le (by linarith)
    have a2 : α * (1 - α) ≤ 1 / 4 := by nlinarith [sq_nonneg (α - 1 / 2)]
    have a3 : α * (1 - α) * (1 - α) ≤ α * (1 - α) * 1 :=
      mul_le_mul_of_nonneg_left (by linarith) a1
    nlinarith
  · have a1 : (α - 1) ^ 2 ≤ 1 / 4 := by nlinarith
    have a2 : α * (α - 1) ^ 2 ≤ 3 / 2 * (1 / 4) :=
      mul_le_mul h a1 (sq_nonneg _) (by norm_num)
    nlinarith

/-- (c) `W₁ = W` on `[1 + 1/√2, ∞)`. -/
theorem W₁_eq_W_of_ge {α : ℝ} (h : 1 + 1 / Real.sqrt 2 ≤ α) : W₁ α = W α := by
  have h1 := inv_sqrt_two_sq'
  have h2 := inv_sqrt_two_pos'
  have hα : 0 < α := by linarith
  rw [W_long h, W₁]
  apply max_eq_right
  rw [div_le_iff₀ (by positivity)]
  have h3 : (1 / Real.sqrt 2) ^ 2 ≤ (α - 1) ^ 2 := pow_le_pow_left₀ h2.le (by linarith) 2
  have h4 : 1 / 2 ≤ (α - 1) ^ 2 := by linarith
  have h5 : (1 : ℝ) / 2 * 1 ≤ (α - 1) ^ 2 * α :=
    mul_le_mul h4 (by linarith) (by norm_num) (sq_nonneg _)
  nlinarith

/-- **(c) The dimension effect**: `W₁ α < W α` on the open middle regime `(3/2, 1 + 1/√2)`. -/
theorem W₁_lt_W {α : ℝ} (h1 : 3 / 2 < α) (h2 : α < 1 + 1 / Real.sqrt 2) : W₁ α < W α := by
  have hα : 0 < α := by linarith
  have h2' : 0 < 2 - α := by linarith [break_lt_two]
  have hden : 0 < 8 * α * (2 - α) := by positivity
  rw [W_mid h1.le h2.le, W₁]
  apply max_lt
  · rw [div_lt_div_iff₀ (by positivity) hden]
    nlinarith
  · rw [lt_div_iff₀ hden]
    -- `1 - 4α(2-α)(α-1)² = (2α² - 4α + 1)²` and `2α² - 4α + 1 < 0` here
    have a1 := inv_sqrt_two_sq'
    have a2 : (α - 1) ^ 2 < (1 / Real.sqrt 2) ^ 2 :=
      pow_lt_pow_left₀ (by linarith) (by linarith) two_ne_zero
    have a3 : 2 * α ^ 2 - 4 * α + 1 < 0 := by nlinarith
    have a4 : 0 < (2 * α ^ 2 - 4 * α + 1) ^ 2 := by
      have := mul_pos_of_neg_of_neg a3 a3
      nlinarith
    nlinarith

/-- **Dimension effect, instance form.**  For `α` in the open middle regime, every
one-dimensional instance has gap *strictly* below the two-dimensional worst case `W α * R²`. -/
theorem one_step_real_lt_W {α R : ℝ} (hR : 0 < R)
    (h1 : 3 / 2 < α) (h2 : α < 1 + 1 / Real.sqrt 2) :
    ∀ v ∈ gapSet ℝ α R, v < W α * R ^ 2 := by
  intro v hv
  have hα : 0 < α := by linarith
  have := (one_step_exact_real_W₁ hα hR).2 hv
  have hlt : W₁ α * R ^ 2 < W α * R ^ 2 :=
    mul_lt_mul_of_pos_right (W₁_lt_W h1 h2) (by positivity)
  linarith

/-- On the line, `W α * R²` is not attained in the open middle regime. -/
theorem W_not_attained_real {α R : ℝ} (hR : 0 < R)
    (h1 : 3 / 2 < α) (h2 : α < 1 + 1 / Real.sqrt 2) :
    W α * R ^ 2 ∉ gapSet ℝ α R :=
  fun hmem => lt_irrefl _ (one_step_real_lt_W hR h1 h2 _ hmem)

/-- Part of (d): on the line the stepsize `313/200 = 1.565` gives a worst case strictly
below `W (3/2) = 1/6`, the best possible value in dimension `≥ 2`.  (So `3/2` is *not* the
best stepsize on the line.) -/
theorem W₁_lt_one_sixth : W₁ (313 / 200) < W (3 / 2) := by
  rw [W_three_halves, W₁]
  apply max_lt <;> norm_num

end ProxExactRates
