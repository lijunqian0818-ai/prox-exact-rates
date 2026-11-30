import ProxExactRates.CertOneStep

/-!
# One proximal gradient step: lower-bound (extremal) instances for the one-step theorem

For each of the three regimes we exhibit an explicit instance `(f, f', h, x_*, x_0, x_1)` that
satisfies the *same* hypotheses as the upper-bound theorem `one_step_upper_bounds`
(`f` convex, `HasGradAt`, `f'` 1-Lipschitz, `h` convex, `x_*` a genuine minimiser of `f + h`,
`x_1` a genuine prox point), with `D = univ` (finite-valued `h`), and for which
`F x_1 - F x_* = W(α) * ‖x_0 - x_*‖²` with `‖x_0 - x_*‖ = R`.

* regime 1: `E = ℝ`, `f = 0`, `h = (R/(2α))|x|`, `x_0 = R`, `x_1 = R/2`     (`lower_short_real`)
* regime 3: `E = ℝ`, `f = x²/2`, `h = 0`, `x_0 = R`, `x_1 = (1-α)R`         (`lower_long_real`)
* regime 2: any `E` with an orthonormal pair `e₁, e₂`,
  `f z = ⟪e₁,z⟫²/2`, `h z = max 0 ⟪s,z⟫`                                     (`lower_mid`)
  and its specialisation to `EuclideanSpace ℝ (Fin 2)`                       (`lower_mid_euclid`).

`lower_short` / `lower_long` are the coordinate-free versions of regimes 1 / 3 in any `E`
containing a unit vector.
-/

open InnerProductSpace Set
open scoped RealInnerProductSpace

namespace ProxExactRates

section General

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- The hypotheses of the one-step theorem for a finite-valued `h` (`D = univ`), bundled.
These are exactly the hypotheses of `one_step_upper_bounds` with `D = univ`, plus continuity
of `h` (which the upper bound does not need). -/
structure OneStepInstance (α : ℝ) (f h : E → ℝ) (f' : E → E) (x0 x1 xs : E) : Prop where
  f_convex : ConvexOn ℝ univ f
  f_grad : ∀ x, HasGradAt f (f' x) x
  f_lip : GradLipschitz f' 1
  h_convex : ConvexOn ℝ univ h
  h_cont : Continuous h
  minimizer : IsMinimizerWithin f h univ xs
  prox : IsProxWithin h univ α (x0 - α • f' x0) x1

/-- Converse of `subgrad_of_isProxWithin` (no convexity needed): if `(z - p)/α` is a
subgradient of `h` at `p ∈ D`, then `p = prox_{αh}(z)`. -/
theorem isProxWithin_of_subgrad {h : E → ℝ} {D : Set E} {α : ℝ} {z p : E} (hα : 0 < α)
    (hp : p ∈ D) (hs : IsSubgradWithinAt h D (α⁻¹ • (z - p)) p) :
    IsProxWithin h D α z p := by
  refine ⟨hp, fun y hy => ?_⟩
  have h1 := hs y hy
  rw [real_inner_smul_left] at h1
  have key : ‖y - z‖ ^ 2 = ‖p - z‖ ^ 2 + ‖y - p‖ ^ 2 - 2 * ⟪z - p, y - p⟫ := by
    gram_expand
    ring
  have e : 1 / (2 * α) * (‖p - z‖ ^ 2 + ‖y - p‖ ^ 2 - 2 * ⟪z - p, y - p⟫)
      = 1 / (2 * α) * ‖p - z‖ ^ 2 + 1 / (2 * α) * ‖y - p‖ ^ 2 - α⁻¹ * ⟪z - p, y - p⟫ := by
    field_simp
  have n : 0 ≤ 1 / (2 * α) * ‖y - p‖ ^ 2 := by positivity
  rw [key, e]
  linarith

/-! ### The rank-one quadratic `z ↦ ⟪e,z⟫²/2` and the hinge `z ↦ max 0 ⟪s,z⟫` -/

theorem convexOn_half_inner_sq (e : E) : ConvexOn ℝ univ (fun z : E => ⟪e, z⟫ ^ 2 / 2) := by
  refine ⟨convex_univ, fun x _ z _ a b ha hb hab => ?_⟩
  simp only [inner_add_right, real_inner_smul_right, smul_eq_mul]
  obtain rfl : b = 1 - a := by linarith
  have := mul_nonneg (mul_nonneg ha hb) (sq_nonneg (⟪e, x⟫ - ⟪e, z⟫))
  nlinarith

theorem hasGradAt_half_inner_sq (e z : E) :
    HasGradAt (fun z : E => ⟪e, z⟫ ^ 2 / 2) (⟪e, z⟫ • e) z := by
  unfold HasGradAt
  have h1 : HasFDerivAt (fun z : E => ⟪e, z⟫) (innerSL ℝ e) z := (innerSL ℝ e).hasFDerivAt
  have h2 := (h1.pow 2).const_mul (1 / 2)
  have h3 : (fun z : E => ⟪e, z⟫ ^ 2 / 2) = fun z : E => 1 / 2 * ⟪e, z⟫ ^ 2 := by
    ext; ring
  rw [h3]
  convert h2 using 1
  ext v
  simp
  ring

theorem gradLipschitz_inner_smul {e : E} (he : ‖e‖ = 1) :
    GradLipschitz (fun z : E => ⟪e, z⟫ • e) 1 := by
  intro a b
  show ‖⟪e, a⟫ • e - ⟪e, b⟫ • e‖ ≤ 1 * ‖a - b‖
  rw [← sub_smul, ← inner_sub_right, norm_smul, he, mul_one, one_mul, Real.norm_eq_abs]
  have := abs_real_inner_le_norm e (a - b)
  rwa [he, one_mul] at this

theorem convexOn_hinge (s : E) : ConvexOn ℝ univ (fun z : E => max 0 ⟪s, z⟫) := by
  refine ⟨convex_univ, fun x _ z _ a b ha hb _ => ?_⟩
  simp only [inner_add_right, real_inner_smul_right, smul_eq_mul]
  have hx := mul_le_mul_of_nonneg_left (le_max_right 0 ⟪s, x⟫) ha
  have hz := mul_le_mul_of_nonneg_left (le_max_right 0 ⟪s, z⟫) hb
  have hx0 := mul_nonneg ha (le_max_left 0 ⟪s, x⟫)
  have hz0 := mul_nonneg hb (le_max_left 0 ⟪s, z⟫)
  apply max_le <;> linarith

/-- **Abstract middle-regime instance.** For a unit vector `e` and any `s, x0, y` with
`⟪s, y⟫ = 0` (the hinge has its kink at `y`) and `x0 - α ∇f(x0) - y = α s` (prox optimality),
the data `f z = ⟪e,z⟫²/2`, `h z = max 0 ⟪s,z⟫`, `x_* = 0`, `x_1 = y` satisfy all hypotheses
of the one-step theorem. -/
theorem instance_quadratic_hinge {e s x0 y : E} {α : ℝ} (hα : 0 < α) (he : ‖e‖ = 1)
    (hsy : ⟪s, y⟫ = 0) (hstep : x0 - α • (⟪e, x0⟫ • e) - y = α • s) :
    OneStepInstance α (fun z : E => ⟪e, z⟫ ^ 2 / 2) (fun z : E => max 0 ⟪s, z⟫)
      (fun z : E => ⟪e, z⟫ • e) x0 y 0 where
  f_convex := convexOn_half_inner_sq e
  f_grad := hasGradAt_half_inner_sq e
  f_lip := gradLipschitz_inner_smul he
  h_convex := convexOn_hinge s
  h_cont := by fun_prop
  minimizer := by
    refine ⟨mem_univ _, fun z _ => ?_⟩
    simp only [inner_zero_right]
    have h1 := le_max_left 0 ⟪s, z⟫
    have h2 := sq_nonneg ⟪e, z⟫
    rw [max_self]
    linarith
  prox := by
    apply isProxWithin_of_subgrad hα (mem_univ _)
    show IsSubgradWithinAt _ univ (α⁻¹ • (x0 - α • (⟪e, x0⟫ • e) - y)) y
    rw [hstep, smul_smul, inv_mul_cancel₀ hα.ne', one_smul]
    intro z _
    show max 0 ⟪s, y⟫ + ⟪s, z - y⟫ ≤ max 0 ⟪s, z⟫
    rw [hsy, max_self, zero_add, inner_sub_right, hsy, sub_zero]
    exact le_max_right _ _

/-- **Regime 2 instance** in any real inner product space containing an orthonormal pair.
Valid whenever `2(α-1)² ≤ 1` and `0 < α` (in particular for `3/2 ≤ α ≤ 1 + 1/√2`).
The gap is `R² / (8α(2-α))` with `‖x_0 - x_*‖ = R`. -/
theorem lower_mid {e1 e2 : E} (h1 : ‖e1‖ = 1) (h2 : ‖e2‖ = 1) (h12 : ⟪e1, e2⟫ = 0)
    {α R : ℝ} (hα : 0 < α) (hα' : 2 * (α - 1) ^ 2 ≤ 1) (hR : 0 < R) :
    ∃ s x0 y : E,
      OneStepInstance α (fun z : E => ⟪e1, z⟫ ^ 2 / 2) (fun z : E => max 0 ⟪s, z⟫)
        (fun z : E => ⟪e1, z⟫ • e1) x0 y 0 ∧
      ‖x0 - 0‖ = R ∧
      (⟪e1, y⟫ ^ 2 / 2 + max 0 ⟪s, y⟫) - (⟪e1, (0 : E)⟫ ^ 2 / 2 + max 0 ⟪s, (0 : E)⟫)
        = 1 / (8 * α * (2 - α)) * R ^ 2 := by
  have hpos : 0 < α * (2 - α) := by nlinarith
  obtain ⟨q, hq, hq2⟩ : ∃ q : ℝ, 0 < q ∧ q ^ 2 = α * (2 - α) :=
    ⟨Real.sqrt (α * (2 - α)), Real.sqrt_pos.mpr hpos, Real.sq_sqrt hpos.le⟩
  obtain ⟨w, hw2⟩ : ∃ w : ℝ, w ^ 2 = 1 - 2 * (α - 1) ^ 2 :=
    ⟨Real.sqrt (1 - 2 * (α - 1) ^ 2), Real.sq_sqrt (by linarith)⟩
  have h11 : ⟪e1, e1⟫ = 1 := by rw [real_inner_self_eq_norm_sq, h1]; norm_num
  have h22 : ⟪e2, e2⟫ = 1 := by rw [real_inner_self_eq_norm_sq, h2]; norm_num
  have h21 : ⟪e2, e1⟫ = 0 := by rw [real_inner_comm]; exact h12
  have hqne : q ≠ 0 := hq.ne'
  have hαne : α ≠ 0 := hα.ne'
  set s : E := R • (((1 - 2 * (α - 1) ^ 2) / (2 * α * q)) • e1 + (w / (2 * α * q)) • e2) with hs
  set x0 : E := R • (((α - 1) / q) • e1 + (w / q) • e2) with hx0
  set y : E := R • ((-1 / (2 * q)) • e1 + (w / (2 * q)) • e2) with hy
  have hsy : ⟪s, y⟫ = 0 := by
    have : ⟪s, y⟫ = R * R * (w ^ 2 - (1 - 2 * (α - 1) ^ 2)) / (4 * α * q ^ 2) := by
      simp only [hs, hy, inner_add_left, inner_add_right, real_inner_smul_left,
        real_inner_smul_right, h11, h22, h12, h21]
      field_simp
      ring
    rw [this, hw2, sub_self, mul_zero, zero_div]
  have hin : ⟪e1, x0⟫ = R * ((α - 1) / q) := by
    simp only [hx0, inner_add_right, real_inner_smul_right, h11, h12]
    ring
  have hiny : ⟪e1, y⟫ = R * (-1 / (2 * q)) := by
    simp only [hy, inner_add_right, real_inner_smul_right, h11, h12]
    ring
  have hstep : x0 - α • (⟪e1, x0⟫ • e1) - y = α • s := by
    rw [hin, hs, hx0, hy]
    match_scalars
    · field_simp
      ring
    · field_simp
      ring
  have hnorm : ‖x0‖ ^ 2 = R ^ 2 := by
    have : ‖x0‖ ^ 2 = R ^ 2 * ((α - 1) ^ 2 + w ^ 2) / q ^ 2 := by
      rw [← real_inner_self_eq_norm_sq]
      simp only [hx0, inner_add_left, inner_add_right, real_inner_smul_left,
        real_inner_smul_right, h11, h22, h12, h21]
      field_simp
      ring
    rw [this, hw2, hq2, div_eq_iff hpos.ne']
    ring
  refine ⟨s, x0, y, instance_quadratic_hinge hα h1 hsy hstep, ?_, ?_⟩
  · rw [sub_zero]
    exact (sq_eq_sq₀ (norm_nonneg _) hR.le).mp hnorm
  · rw [hiny, hsy, inner_zero_right, inner_zero_right, max_self]
    have : (R * (-1 / (2 * q))) ^ 2 / 2 = 1 / (8 * q ^ 2) * R ^ 2 := by
      field_simp
      ring
    rw [this, hq2]
    ring

/-- `2(α-1)² ≤ 1` on the middle regime `3/2 ≤ α ≤ 1 + 1/√2`. -/
theorem mid_regime_poly {α : ℝ} (hα : 3 / 2 ≤ α) (hα' : α ≤ 1 + 1 / Real.sqrt 2) :
    2 * (α - 1) ^ 2 ≤ 1 := by
  have hr : (0 : ℝ) < Real.sqrt 2 := Real.sqrt_pos.mpr two_pos
  have hr2 : Real.sqrt 2 ^ 2 = 2 := Real.sq_sqrt two_pos.le
  have h2 : (1 / Real.sqrt 2) ^ 2 = 1 / 2 := by rw [div_pow, hr2]; norm_num
  have h3 : (α - 1) ^ 2 ≤ (1 / Real.sqrt 2) ^ 2 :=
    pow_le_pow_left₀ (by linarith) (by linarith) 2
  linarith

/-- **Regime 1 instance, coordinate-free**: `f = 0`, `h z = (R/(2α)) |⟪e,z⟫|`, `x_0 = R e`,
`x_1 = (R/2) e`, `x_* = 0`; gap `R²/(4α)`.  Valid for every `α > 0`. -/
theorem lower_short {e : E} (he : ‖e‖ = 1) {α R : ℝ} (hα : 0 < α) (hR : 0 < R) :
    OneStepInstance α (fun _ : E => (0 : ℝ)) (fun z : E => R / (2 * α) * |⟪e, z⟫|)
      (fun _ : E => (0 : E)) (R • e) ((R / 2) • e) 0 ∧
    ‖R • e - 0‖ = R ∧
    ((0 : ℝ) + R / (2 * α) * |⟪e, (R / 2) • e⟫|) - (0 + R / (2 * α) * |⟪e, (0 : E)⟫|)
      = 1 / (4 * α) * R ^ 2 := by
  have h11 : ⟪e, e⟫ = 1 := by rw [real_inner_self_eq_norm_sq, he]; norm_num
  have hc : 0 ≤ R / (2 * α) := by positivity
  refine ⟨⟨convexOn_const 0 convex_univ, fun x => ?_, fun a b => ?_, ?_, by fun_prop, ?_, ?_⟩,
    ?_, ?_⟩
  · unfold HasGradAt
    rw [map_zero]
    exact hasFDerivAt_const 0 x
  · simp
  · refine ⟨convex_univ, fun x _ z _ a b ha hb _ => ?_⟩
    simp only [inner_add_right, real_inner_smul_right, smul_eq_mul]
    have := abs_add_le (a * ⟪e, x⟫) (b * ⟪e, z⟫)
    rw [abs_mul, abs_mul, abs_of_nonneg ha, abs_of_nonneg hb] at this
    have := mul_le_mul_of_nonneg_left this hc
    linarith
  · refine ⟨mem_univ _, fun z _ => ?_⟩
    simp only [inner_zero_right, abs_zero, mul_zero, zero_add]
    positivity
  · refine ⟨mem_univ _, fun z _ => ?_⟩
    show R / (2 * α) * |⟪e, (R / 2) • e⟫| + 1 / (2 * α) * ‖(R / 2) • e - (R • e - α • (0 : E))‖ ^ 2
      ≤ R / (2 * α) * |⟪e, z⟫| + 1 / (2 * α) * ‖z - (R • e - α • (0 : E))‖ ^ 2
    rw [smul_zero, sub_zero, real_inner_smul_right, h11, mul_one, abs_of_pos (half_pos hR)]
    have e1 : (R / 2) • e - R • e = (-(R / 2)) • e := by
      rw [← sub_smul]; congr 1; ring
    rw [e1, norm_smul, he, mul_one, Real.norm_eq_abs, sq_abs]
    -- Cauchy–Schwarz: (⟪e,z⟫ - R)² ≤ ‖z - R e‖²
    have hcs : (⟪e, z⟫ - R) ^ 2 ≤ ‖z - R • e‖ ^ 2 := by
      have h3 : ⟪e, z - R • e⟫ = ⟪e, z⟫ - R := by
        rw [inner_sub_right, real_inner_smul_right, h11, mul_one]
      have h4 := abs_real_inner_le_norm e (z - R • e)
      rw [he, one_mul, h3] at h4
      calc (⟪e, z⟫ - R) ^ 2 = |⟪e, z⟫ - R| ^ 2 := (sq_abs _).symm
        _ ≤ ‖z - R • e‖ ^ 2 := pow_le_pow_left₀ (abs_nonneg _) h4 2
    have hy := mul_le_mul_of_nonneg_left (le_abs_self ⟪e, z⟫) hR.le
    have h2 : (0 : ℝ) ≤ 1 / (2 * α) := by positivity
    have main : R * (R / 2) + (-(R / 2)) ^ 2 ≤ R * |⟪e, z⟫| + ‖z - R • e‖ ^ 2 := by
      nlinarith [sq_nonneg (⟪e, z⟫ - R / 2)]
    have := mul_le_mul_of_nonneg_left main h2
    have e2 : R / (2 * α) * (R / 2) + 1 / (2 * α) * (-(R / 2)) ^ 2
        = 1 / (2 * α) * (R * (R / 2) + (-(R / 2)) ^ 2) := by ring
    have e3 : R / (2 * α) * |⟪e, z⟫| + 1 / (2 * α) * ‖z - R • e‖ ^ 2
        = 1 / (2 * α) * (R * |⟪e, z⟫| + ‖z - R • e‖ ^ 2) := by ring
    rw [e2, e3]
    exact this
  · rw [sub_zero, norm_smul, he, mul_one, Real.norm_eq_abs, abs_of_pos hR]
  · rw [real_inner_smul_right, h11, mul_one, abs_of_pos (half_pos hR), inner_zero_right,
      abs_zero]
    field_simp
    ring

/-- **Regime 3 instance, coordinate-free**: `f = ‖·‖²/2`, `h = 0`, `x_0 = R e`,
`x_1 = (1-α) R e`, `x_* = 0`; gap `(α-1)² R²/2`.  Valid for every `α > 0`. -/
theorem lower_long {e : E} (he : ‖e‖ = 1) {α R : ℝ} (hα : 0 < α) (hR : 0 < R) :
    OneStepInstance α (fun z : E => ‖z‖ ^ 2 / 2) (fun _ : E => (0 : ℝ))
      (fun z : E => z) (R • e) (((1 - α) * R) • e) 0 ∧
    ‖R • e - 0‖ = R ∧
    (‖((1 - α) * R) • e‖ ^ 2 / 2 + (0 : ℝ)) - (‖(0 : E)‖ ^ 2 / 2 + 0)
      = (α - 1) ^ 2 / 2 * R ^ 2 := by
  refine ⟨⟨?_, fun x => ?_, fun a b => ?_, convexOn_const 0 convex_univ, continuous_const,
    ?_, ?_⟩, ?_, ?_⟩
  · refine ⟨convex_univ, fun x _ z _ a b ha hb hab => ?_⟩
    obtain rfl : b = 1 - a := by linarith
    have key : a • (‖x‖ ^ 2 / 2) + (1 - a) • (‖z‖ ^ 2 / 2) - ‖a • x + (1 - a) • z‖ ^ 2 / 2
        = a * (1 - a) / 2 * ‖x - z‖ ^ 2 := by
      simp only [smul_eq_mul]
      gram_expand
      ring
    have : 0 ≤ a * (1 - a) / 2 * ‖x - z‖ ^ 2 := by positivity
    show ‖a • x + (1 - a) • z‖ ^ 2 / 2 ≤ a • (‖x‖ ^ 2 / 2) + (1 - a) • (‖z‖ ^ 2 / 2)
    linarith
  · unfold HasGradAt
    have h2 := ((hasStrictFDerivAt_norm_sq x).hasFDerivAt).const_mul (1 / 2)
    have h3 : (fun z : E => ‖z‖ ^ 2 / 2) = fun z : E => 1 / 2 * ‖z‖ ^ 2 := by
      ext; ring
    rw [h3]
    convert h2 using 1
    ext v
    simp
  · simp
  · refine ⟨mem_univ _, fun z _ => ?_⟩
    show ‖(0 : E)‖ ^ 2 / 2 + 0 ≤ ‖z‖ ^ 2 / 2 + 0
    rw [norm_zero]
    nlinarith [sq_nonneg ‖z‖]
  · refine ⟨mem_univ _, fun z _ => ?_⟩
    show (0 : ℝ) + 1 / (2 * α) * ‖((1 - α) * R) • e - (R • e - α • R • e)‖ ^ 2
      ≤ 0 + 1 / (2 * α) * ‖z - (R • e - α • R • e)‖ ^ 2
    have e1 : ((1 - α) * R) • e - (R • e - α • R • e) = 0 := by
      rw [smul_smul, ← sub_smul, ← sub_smul]
      have : (1 - α) * R - (R - α * R) = 0 := by ring
      rw [this, zero_smul]
    rw [e1, norm_zero]
    have : (0 : ℝ) ≤ 1 / (2 * α) * ‖z - (R • e - α • R • e)‖ ^ 2 := by positivity
    simpa using this
  · rw [sub_zero, norm_smul, he, mul_one, Real.norm_eq_abs, abs_of_pos hR]
  · rw [norm_smul, he, mul_one, norm_zero, Real.norm_eq_abs, sq_abs]
    ring

end General

/-! ### Concrete instances on `ℝ` and on `EuclideanSpace ℝ (Fin 2)` -/

/-- **Regime 1 instance on `ℝ`** (valid for every `α > 0`): `f = 0`, `h x = (R/(2α))|x|`,
`x_0 = R`, `x_1 = R/2`, `x_* = 0`.  For `R = 1` this is `h = c|x|` with `c = 1/(2α)`. -/
theorem lower_short_real {α R : ℝ} (hα : 0 < α) (hR : 0 < R) :
    OneStepInstance α (fun _ : ℝ => (0 : ℝ)) (fun x : ℝ => R / (2 * α) * |x|)
      (fun _ : ℝ => (0 : ℝ)) R (R / 2) 0 ∧
    ‖R - 0‖ = R ∧
    ((0 : ℝ) + R / (2 * α) * |R / 2|) - (0 + R / (2 * α) * |(0 : ℝ)|) = 1 / (4 * α) * R ^ 2 := by
  have hc : 0 ≤ R / (2 * α) := by positivity
  refine ⟨⟨convexOn_const 0 convex_univ, fun x => ?_, fun a b => ?_, ?_, by fun_prop, ?_, ?_⟩,
    ?_, ?_⟩
  · unfold HasGradAt
    rw [map_zero]
    exact hasFDerivAt_const 0 x
  · simp
  · refine ⟨convex_univ, fun x _ z _ a b ha hb _ => ?_⟩
    simp only [smul_eq_mul]
    have := abs_add_le (a * x) (b * z)
    rw [abs_mul, abs_mul, abs_of_nonneg ha, abs_of_nonneg hb] at this
    have := mul_le_mul_of_nonneg_left this hc
    linarith
  · refine ⟨mem_univ _, fun z _ => ?_⟩
    simp only [abs_zero, mul_zero, zero_add]
    positivity
  · refine ⟨mem_univ _, fun z _ => ?_⟩
    show R / (2 * α) * |R / 2| + 1 / (2 * α) * ‖R / 2 - (R - α • (0 : ℝ))‖ ^ 2
      ≤ R / (2 * α) * |z| + 1 / (2 * α) * ‖z - (R - α • (0 : ℝ))‖ ^ 2
    rw [smul_zero, sub_zero, abs_of_pos (half_pos hR), Real.norm_eq_abs, Real.norm_eq_abs,
      sq_abs, sq_abs]
    have hy := mul_le_mul_of_nonneg_left (le_abs_self z) hR.le
    have h2 : (0 : ℝ) ≤ 1 / (2 * α) := by positivity
    have main : R * (R / 2) + (R / 2 - R) ^ 2 ≤ R * |z| + (z - R) ^ 2 := by
      nlinarith [sq_nonneg (z - R / 2)]
    have := mul_le_mul_of_nonneg_left main h2
    have e2 : R / (2 * α) * (R / 2) + 1 / (2 * α) * (R / 2 - R) ^ 2
        = 1 / (2 * α) * (R * (R / 2) + (R / 2 - R) ^ 2) := by ring
    have e3 : R / (2 * α) * |z| + 1 / (2 * α) * (z - R) ^ 2
        = 1 / (2 * α) * (R * |z| + (z - R) ^ 2) := by ring
    rw [e2, e3]
    exact this
  · rw [sub_zero, Real.norm_eq_abs, abs_of_pos hR]
  · rw [abs_of_pos (half_pos hR), abs_zero]
    field_simp
    ring

/-- **Regime 3 instance on `ℝ`** (valid for every `α > 0`): `f x = x²/2`, `h = 0`,
`x_0 = R`, `x_1 = (1-α) R`, `x_* = 0`. -/
theorem lower_long_real {α R : ℝ} (hα : 0 < α) (hR : 0 < R) :
    OneStepInstance α (fun x : ℝ => x ^ 2 / 2) (fun _ : ℝ => (0 : ℝ))
      (fun x : ℝ => x) R ((1 - α) * R) 0 ∧
    ‖R - 0‖ = R ∧
    (((1 - α) * R) ^ 2 / 2 + (0 : ℝ)) - ((0 : ℝ) ^ 2 / 2 + 0) = (α - 1) ^ 2 / 2 * R ^ 2 := by
  refine ⟨⟨?_, fun x => ?_, fun a b => ?_, convexOn_const 0 convex_univ, continuous_const,
    ?_, ?_⟩, ?_, ?_⟩
  · refine ⟨convex_univ, fun x _ z _ a b ha hb hab => ?_⟩
    simp only [smul_eq_mul]
    obtain rfl : b = 1 - a := by linarith
    have := mul_nonneg (mul_nonneg ha hb) (sq_nonneg (x - z))
    nlinarith
  · unfold HasGradAt
    rw [hasFDerivAt_iff_hasDerivAt]
    convert (hasDerivAt_pow 2 x).div_const 2 using 1
    simp
  · simp
  · refine ⟨mem_univ _, fun z _ => ?_⟩
    show (0 : ℝ) ^ 2 / 2 + 0 ≤ z ^ 2 / 2 + 0
    nlinarith [sq_nonneg z]
  · refine ⟨mem_univ _, fun z _ => ?_⟩
    show (0 : ℝ) + 1 / (2 * α) * ‖(1 - α) * R - (R - α • R)‖ ^ 2
      ≤ 0 + 1 / (2 * α) * ‖z - (R - α • R)‖ ^ 2
    have e1 : (1 - α) * R - (R - α • R) = 0 := by
      rw [smul_eq_mul]; ring
    rw [e1, norm_zero]
    have : (0 : ℝ) ≤ 1 / (2 * α) * ‖z - (R - α • R)‖ ^ 2 := by positivity
    simpa using this
  · rw [sub_zero, Real.norm_eq_abs, abs_of_pos hR]
  · ring

/-- **Regime 2 instance on `EuclideanSpace ℝ (Fin 2)`**: `f z = z₀²/2`, `h z = max 0 ⟪s,z⟫`. -/
theorem lower_mid_euclid {α R : ℝ} (hα : 0 < α) (hα' : 2 * (α - 1) ^ 2 ≤ 1) (hR : 0 < R) :
    ∃ s x0 y : EuclideanSpace ℝ (Fin 2),
      OneStepInstance α (fun z : EuclideanSpace ℝ (Fin 2) => z 0 ^ 2 / 2)
        (fun z => max 0 ⟪s, z⟫) (fun z => z 0 • EuclideanSpace.single 0 1) x0 y 0 ∧
      ‖x0 - 0‖ = R ∧
      (y 0 ^ 2 / 2 + max 0 ⟪s, y⟫)
          - ((0 : EuclideanSpace ℝ (Fin 2)) 0 ^ 2 / 2
              + max 0 ⟪s, (0 : EuclideanSpace ℝ (Fin 2))⟫)
        = 1 / (8 * α * (2 - α)) * R ^ 2 := by
  have hin : ∀ z : EuclideanSpace ℝ (Fin 2),
      ⟪(EuclideanSpace.single 0 1 : EuclideanSpace ℝ (Fin 2)), z⟫ = z 0 := by
    intro z
    simp [EuclideanSpace.inner_single_left]
  have h := lower_mid (E := EuclideanSpace ℝ (Fin 2))
    (e1 := EuclideanSpace.single 0 1) (e2 := EuclideanSpace.single 1 1)
    (by simp) (by simp) (by simp [EuclideanSpace.inner_single_left]) hα hα' hR
  simpa only [hin] using h

end ProxExactRates
