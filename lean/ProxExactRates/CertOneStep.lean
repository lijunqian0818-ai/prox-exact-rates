import ProxExactRates.CertPilot

/-!
# One proximal gradient step, long stepsizes (regimes 2 and 3 of Theorem A, upper bounds)

Certificates taken from `theory/checks/thmA_certificate.json` (regimes 2 and 3), cleared of
denominators.  Unlike regime 1, these use the optimality of `x_*`
(`-∇f(x_*) ∈ ∂h(x_*)`) and the inequality `h_slack(1,*)`.

* regime 2 (`3/2 ≤ α < 2`):            `F(x⁺) - F_* ≤ ‖x - x_*‖² / (8α(2-α))`
* regime 3 (`3/2 ≤ α`, `2α²-4α+1 ≥ 0`): `F(x⁺) - F_* ≤ (α-1)²/2 · ‖x - x_*‖²`

The threshold `1 + 1/√2` only enters through the polynomial condition `0 ≤ 2α² - 4α + 1`;
`two_alpha_sq_of_sqrt_two` converts the `√2` form into it.
-/

open InnerProductSpace Set
open scoped RealInnerProductSpace

namespace ProxExactRates

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- **Algebraic certificate, regime 2** (`3/2 ≤ α < 2`), multiplied by `8α(2-α)`. -/
theorem cert_regime2 {x0 x1 xs g0 g1 gs s1 : E} {f0 f1 fs h1 hs α : ℝ}
    (hα : 3 / 2 ≤ α) (hα' : α < 2)
    (hstep : x0 - x1 = α • (g0 + s1))
    (H01 : f1 + ⟪g1, x0 - x1⟫ + 1 / 2 * ‖g1 - g0‖ ^ 2 ≤ f0)
    (Hs1 : f1 + ⟪g1, xs - x1⟫ + 1 / 2 * ‖g1 - gs‖ ^ 2 ≤ fs)
    (H0s : fs + ⟪gs, x0 - xs⟫ + 1 / 2 * ‖gs - g0‖ ^ 2 ≤ f0)
    (Hs0 : f0 + ⟪g0, xs - x0⟫ + 1 / 2 * ‖g0 - gs‖ ^ 2 ≤ fs)
    (M1s : hs + ⟪-gs, x1 - xs⟫ ≤ h1)
    (Ms1 : h1 + ⟪s1, xs - x1⟫ ≤ hs) :
    8 * α * (2 - α) * (f1 + h1 - (fs + hs)) ≤ ‖x0 - xs‖ ^ 2 := by
  have hx1 : x1 = x0 - α • (g0 + s1) := by rw [← hstep]; abel
  subst hx1
  have key : ‖x0 - xs‖ ^ 2 - 8 * α * (2 - α) * (f1 + h1 - (fs + hs))
      = 4 * α * (2 - α) *
          (f0 - (f1 + ⟪g1, x0 - (x0 - α • (g0 + s1))⟫ + 1 / 2 * ‖g1 - g0‖ ^ 2))
      + 4 * α * (2 - α) *
          (fs - (f1 + ⟪g1, xs - (x0 - α • (g0 + s1))⟫ + 1 / 2 * ‖g1 - gs‖ ^ 2))
      + 2 * α * (2 * α - 3) * (f0 - (fs + ⟪gs, x0 - xs⟫ + 1 / 2 * ‖gs - g0‖ ^ 2))
      + 2 * α * (fs - (f0 + ⟪g0, xs - x0⟫ + 1 / 2 * ‖g0 - gs‖ ^ 2))
      + 4 * α * (2 * α - 3) * (h1 - (hs + ⟪-gs, (x0 - α • (g0 + s1)) - xs⟫))
      + 4 * α * (hs - (h1 + ⟪s1, xs - (x0 - α • (g0 + s1))⟫))
      + ‖α • ((-(2 * α)) • g1 + (2 * α) • gs + g0 + (4 : ℝ) • g1 - (3 : ℝ) • gs + (2 : ℝ) • s1)
            - (x0 - xs)‖ ^ 2
      + α * (2 - α) * ‖(2 * α) • g1 - (2 * α) • gs + g0 - (2 : ℝ) • g1 + gs‖ ^ 2 := by
    gram_expand
    ring
  have hα0 : (0 : ℝ) < α := by linarith
  have h2α : (0 : ℝ) < 2 - α := by linarith
  have h23 : (0 : ℝ) ≤ 2 * α - 3 := by linarith
  have n1 := sq_nonneg ‖α • ((-(2 * α)) • g1 + (2 * α) • gs + g0 + (4 : ℝ) • g1 - (3 : ℝ) • gs
    + (2 : ℝ) • s1) - (x0 - xs)‖
  have n2 := mul_nonneg (by positivity : (0 : ℝ) ≤ α * (2 - α))
    (sq_nonneg ‖(2 * α) • g1 - (2 * α) • gs + g0 - (2 : ℝ) • g1 + gs‖)
  have p1 := mul_nonneg (by positivity : (0 : ℝ) ≤ 4 * α * (2 - α)) (sub_nonneg.mpr H01)
  have p2 := mul_nonneg (by positivity : (0 : ℝ) ≤ 4 * α * (2 - α)) (sub_nonneg.mpr Hs1)
  have p3 := mul_nonneg (by positivity : (0 : ℝ) ≤ 2 * α * (2 * α - 3)) (sub_nonneg.mpr H0s)
  have p4 := mul_nonneg (by positivity : (0 : ℝ) ≤ 2 * α) (sub_nonneg.mpr Hs0)
  have p5 := mul_nonneg (by positivity : (0 : ℝ) ≤ 4 * α * (2 * α - 3)) (sub_nonneg.mpr M1s)
  have p6 := mul_nonneg (by positivity : (0 : ℝ) ≤ 4 * α) (sub_nonneg.mpr Ms1)
  linarith

/-- **Algebraic certificate, regime 3** (`3/2 ≤ α`, `0 ≤ 2α² - 4α + 1`). -/
theorem cert_regime3 {x0 x1 xs g0 g1 gs s1 : E} {f0 f1 fs h1 hs α : ℝ}
    (hα : 3 / 2 ≤ α) (hα' : 0 ≤ 2 * α ^ 2 - 4 * α + 1)
    (hstep : x0 - x1 = α • (g0 + s1))
    (H01 : f1 + ⟪g1, x0 - x1⟫ + 1 / 2 * ‖g1 - g0‖ ^ 2 ≤ f0)
    (Hs1 : f1 + ⟪g1, xs - x1⟫ + 1 / 2 * ‖g1 - gs‖ ^ 2 ≤ fs)
    (H0s : fs + ⟪gs, x0 - xs⟫ + 1 / 2 * ‖gs - g0‖ ^ 2 ≤ f0)
    (Hs0 : f0 + ⟪g0, xs - x0⟫ + 1 / 2 * ‖g0 - gs‖ ^ 2 ≤ fs)
    (M1s : hs + ⟪-gs, x1 - xs⟫ ≤ h1)
    (Ms1 : h1 + ⟪s1, xs - x1⟫ ≤ hs) :
    f1 + h1 - (fs + hs) ≤ (α - 1) ^ 2 / 2 * ‖x0 - xs‖ ^ 2 := by
  have hx1 : x1 = x0 - α • (g0 + s1) := by rw [← hstep]; abel
  subst hx1
  have key : (α - 1) ^ 2 / 2 * ‖x0 - xs‖ ^ 2 - (f1 + h1 - (fs + hs))
      = 1 / 2 * (f0 - (f1 + ⟪g1, x0 - (x0 - α • (g0 + s1))⟫ + 1 / 2 * ‖g1 - g0‖ ^ 2))
      + 1 / 2 * (fs - (f1 + ⟪g1, xs - (x0 - α • (g0 + s1))⟫ + 1 / 2 * ‖g1 - gs‖ ^ 2))
      + α * (2 * α - 3) / 2 * (f0 - (fs + ⟪gs, x0 - xs⟫ + 1 / 2 * ‖gs - g0‖ ^ 2))
      + (α - 1) * (2 * α - 1) / 2 * (fs - (f0 + ⟪g0, xs - x0⟫ + 1 / 2 * ‖g0 - gs‖ ^ 2))
      + (α - 1) * (h1 - (hs + ⟪-gs, (x0 - α • (g0 + s1)) - xs⟫))
      + α * (hs - (h1 + ⟪s1, xs - (x0 - α • (g0 + s1))⟫))
      + 1 / 4 * ‖α • (g0 + gs + (2 : ℝ) • s1) - (x0 - xs) + g1 - gs‖ ^ 2
      + 1 / 4 * ‖α • g0 - α • gs - g0 + g1‖ ^ 2
      + (2 * α ^ 2 - 4 * α + 1) / 4 * ‖(x0 - xs) - g0 + gs‖ ^ 2 := by
    gram_expand
    ring
  have hα0 : (0 : ℝ) < α := by linarith
  have h1α : (0 : ℝ) ≤ α - 1 := by linarith
  have h21 : (0 : ℝ) ≤ 2 * α - 1 := by linarith
  have h23 : (0 : ℝ) ≤ 2 * α - 3 := by linarith
  have n1 := sq_nonneg ‖α • (g0 + gs + (2 : ℝ) • s1) - (x0 - xs) + g1 - gs‖
  have n2 := sq_nonneg ‖α • g0 - α • gs - g0 + g1‖
  have n3 := mul_nonneg (by positivity : (0 : ℝ) ≤ (2 * α ^ 2 - 4 * α + 1) / 4)
    (sq_nonneg ‖(x0 - xs) - g0 + gs‖)
  have p1 := sub_nonneg.mpr H01
  have p2 := sub_nonneg.mpr Hs1
  have p3 := mul_nonneg (by positivity : (0 : ℝ) ≤ α * (2 * α - 3) / 2) (sub_nonneg.mpr H0s)
  have p4 := mul_nonneg (by positivity : (0 : ℝ) ≤ (α - 1) * (2 * α - 1) / 2)
    (sub_nonneg.mpr Hs0)
  have p5 := mul_nonneg h1α (sub_nonneg.mpr M1s)
  have p6 := mul_nonneg hα0.le (sub_nonneg.mpr Ms1)
  linarith

/-- The `√2` form of the regime-3 threshold: `1 + 1/√2 ≤ α` implies `0 ≤ 2α² - 4α + 1`.
The proof only uses `r > 0` and `r² = 2`. -/
theorem two_alpha_sq_of_sqrt_two {α r : ℝ} (hr : 0 < r) (hr2 : r ^ 2 = 2) (hα : 1 + 1 / r ≤ α) :
    0 ≤ 2 * α ^ 2 - 4 * α + 1 := by
  have h1 : 0 < 1 / r := by positivity
  have h2 : (1 / r) ^ 2 = 1 / 2 := by rw [div_pow, hr2]; norm_num
  have h3 : (1 / r) ^ 2 ≤ (α - 1) ^ 2 := pow_le_pow_left₀ h1.le (by linarith) 2
  nlinarith

section FunctionLevel

variable {f h : E → ℝ} {f' : E → E} {D : Set E} {α : ℝ} {x p xs : E}

/-- The six inequalities used by the regime 2 / 3 certificates, at function level. -/
private theorem six_ineqs (hα : 0 < α)
    (hconv : ConvexOn ℝ univ f) (hf : ∀ x, HasGradAt f (f' x) x) (hL : GradLipschitz f' 1)
    (hxs : xs ∈ D) (hsub : IsSubgradWithinAt h D (-f' xs) xs)
    (hp : IsProxGradStep f' h D α x p) :
    x - p = α • (f' x + (α⁻¹ • (x - p) - f' x)) ∧
    f p + ⟪f' p, x - p⟫ + 1 / 2 * ‖f' p - f' x‖ ^ 2 ≤ f x ∧
    f p + ⟪f' p, xs - p⟫ + 1 / 2 * ‖f' p - f' xs‖ ^ 2 ≤ f xs ∧
    f xs + ⟪f' xs, x - xs⟫ + 1 / 2 * ‖f' xs - f' x‖ ^ 2 ≤ f x ∧
    f x + ⟪f' x, xs - x⟫ + 1 / 2 * ‖f' x - f' xs‖ ^ 2 ≤ f xs ∧
    h xs + ⟪-f' xs, p - xs⟫ ≤ h p ∧
    h p + ⟪α⁻¹ • (x - p) - f' x, xs - p⟫ ≤ h xs := by
  have I := smooth_convex_interp one_pos hconv hf hL
  have H01 := I p x
  have Hs1 := I p xs
  have H0s := I xs x
  have Hs0 := I x xs
  norm_num at H01 Hs1 H0s Hs0
  refine ⟨?_, H01, Hs1, H0s, Hs0, hsub p hp.1, hp.2 xs hxs⟩
  rw [add_sub_cancel, smul_smul, mul_inv_cancel₀ hα.ne', one_smul]

/-- **Regime 2, function level** (`3/2 ≤ α < 2`, `L = 1`):
`F(x⁺) - F(x_*) ≤ ‖x - x_*‖² / (8α(2-α))`. -/
theorem one_step_rate_mid (hα : 3 / 2 ≤ α) (hα' : α < 2)
    (hconv : ConvexOn ℝ univ f) (hf : ∀ x, HasGradAt f (f' x) x) (hL : GradLipschitz f' 1)
    (hxs : xs ∈ D) (hsub : IsSubgradWithinAt h D (-f' xs) xs)
    (hp : IsProxGradStep f' h D α x p) :
    f p + h p - (f xs + h xs) ≤ ‖x - xs‖ ^ 2 / (8 * α * (2 - α)) := by
  obtain ⟨hstep, H01, Hs1, H0s, Hs0, M1s, Ms1⟩ :=
    six_ineqs (by linarith) hconv hf hL hxs hsub hp
  have := cert_regime2 hα hα' hstep H01 Hs1 H0s Hs0 M1s Ms1
  have hpos : (0 : ℝ) < 8 * α * (2 - α) := by
    have : (0 : ℝ) < α := by linarith
    have : (0 : ℝ) < 2 - α := by linarith
    positivity
  rw [le_div_iff₀ hpos]
  linarith

/-- **Regime 3, function level** (`3/2 ≤ α`, `0 ≤ 2α² - 4α + 1`, `L = 1`):
`F(x⁺) - F(x_*) ≤ (α-1)²/2 · ‖x - x_*‖²`. -/
theorem one_step_rate_long (hα : 3 / 2 ≤ α) (hα' : 0 ≤ 2 * α ^ 2 - 4 * α + 1)
    (hconv : ConvexOn ℝ univ f) (hf : ∀ x, HasGradAt f (f' x) x) (hL : GradLipschitz f' 1)
    (hxs : xs ∈ D) (hsub : IsSubgradWithinAt h D (-f' xs) xs)
    (hp : IsProxGradStep f' h D α x p) :
    f p + h p - (f xs + h xs) ≤ (α - 1) ^ 2 / 2 * ‖x - xs‖ ^ 2 := by
  obtain ⟨hstep, H01, Hs1, H0s, Hs0, M1s, Ms1⟩ :=
    six_ineqs (by linarith) hconv hf hL hxs hsub hp
  exact cert_regime3 hα hα' hstep H01 Hs1 H0s Hs0 M1s Ms1

/-- **Theorem A, upper bounds, with genuine prox and genuine minimiser** (`L = 1`).
`xs` minimises `f + h` over the convex domain `D`, `p = prox_{αh}(x - α ∇f(x))`. -/
theorem one_step_upper_bounds (hα : 0 < α)
    (hconv : ConvexOn ℝ univ f) (hf : ∀ x, HasGradAt f (f' x) x) (hL : GradLipschitz f' 1)
    (hh : ConvexOn ℝ D h) (hmin : IsMinimizerWithin f h D xs)
    (hp : IsProxWithin h D α (x - α • f' x) p) :
    (α ≤ 3 / 2 → f p + h p - (f xs + h xs) ≤ ‖x - xs‖ ^ 2 / (4 * α)) ∧
    (3 / 2 ≤ α → α < 2 → f p + h p - (f xs + h xs) ≤ ‖x - xs‖ ^ 2 / (8 * α * (2 - α))) ∧
    (1 + 1 / Real.sqrt 2 ≤ α →
      f p + h p - (f xs + h xs) ≤ (α - 1) ^ 2 / 2 * ‖x - xs‖ ^ 2) := by
  have hstep := isProxGradStep_of_prox hα.ne' hh hp
  have hsub := subgrad_of_minimizer hh (hf xs) hmin
  refine ⟨fun h1 => one_step_rate_short hα h1 hconv hf hL hmin.1 hstep,
    fun h1 h2 => one_step_rate_mid h1 h2 hconv hf hL hmin.1 hsub hstep, fun h1 => ?_⟩
  have hr : (0 : ℝ) < Real.sqrt 2 := Real.sqrt_pos.mpr two_pos
  have hr2 : Real.sqrt 2 ^ 2 = 2 := Real.sq_sqrt two_pos.le
  have hpoly := two_alpha_sq_of_sqrt_two hr hr2 h1
  have h32 : 3 / 2 ≤ α := by
    have : (1 : ℝ) / 2 ≤ 1 / Real.sqrt 2 := by
      rw [div_le_div_iff₀ two_pos hr]
      nlinarith
    linarith
  exact one_step_rate_long h32 hpoly hconv hf hL hmin.1 hsub hstep

end FunctionLevel

end ProxExactRates
