import ProxExactRates.OneStepExact

/-!
# Projected gradient descent: the middle-regime instance with an indicator function

Projected gradient descent is proximal gradient descent with `h = ι_C` for a closed convex set
`C`.  In this project's modelling ("domain `D` + real-valued `h`") this is `D = C`, `h = 0`:
`IsProxWithin (fun _ => 0) C α z p` says exactly that `p ∈ C` and `‖p - z‖ ≤ ‖y - z‖` for all
`y ∈ C`, i.e. `p = P_C(z)`.

We show that the middle-regime value `R²/(8α(2-α))` of the one-step theorem is attained inside
this subclass, in any real inner product space containing an orthonormal pair, in two ways:

* `lower_mid_projected`, first instance : `f z = ⟪e₁,z⟫²/2`, `C = {z | ⟪s,z⟫ ≤ 0}`; projection
  active, the starting point is outside `C`  (the hinge of `lower_mid` replaced by an indicator);
* `lower_mid_projected`, second instance : `f z = ⟪e₁,z⟫²/2 + ⟪s,z⟫`, `C = {z | 0 ≤ ⟪s,z⟫}`; the
  starting point lies in `C` and the gradient step lands on the boundary of `C`.

`ProjInstance.gap_le` records that every such instance obeys the upper bound `W α`.
-/

open InnerProductSpace Set
open scoped RealInnerProductSpace

namespace ProxExactRates

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- One step of projected gradient descent on `min_{z ∈ C} f z`:
the hypotheses of `one_step_upper_bounds` with `D = C` and `h = 0`, plus closedness of `C`. -/
structure ProjInstance (α : ℝ) (f : E → ℝ) (f' : E → E) (C : Set E) (x0 x1 xs : E) : Prop where
  C_convex : Convex ℝ C
  C_closed : IsClosed C
  f_convex : ConvexOn ℝ univ f
  f_grad : ∀ x, HasGradAt f (f' x) x
  f_lip : GradLipschitz f' 1
  minimizer : IsMinimizerWithin f (fun _ => (0 : ℝ)) C xs
  proj : IsProxWithin (fun _ => (0 : ℝ)) C α (x0 - α • f' x0) x1

/-- With `h = 0` on `D = C`, `IsProxWithin` is the metric projection onto `C`. -/
theorem isProxWithin_zero_iff {C : Set E} {α : ℝ} (hα : 0 < α) {z p : E} :
    IsProxWithin (fun _ => (0 : ℝ)) C α z p ↔ p ∈ C ∧ ∀ y ∈ C, ‖p - z‖ ≤ ‖y - z‖ := by
  have hc : (0 : ℝ) < 1 / (2 * α) := by positivity
  constructor
  · rintro ⟨hp, H⟩
    refine ⟨hp, fun y hy => ?_⟩
    have h1 := H y hy
    simp only [zero_add] at h1
    have h2 : ‖p - z‖ ^ 2 ≤ ‖y - z‖ ^ 2 := le_of_mul_le_mul_left h1 hc
    exact (sq_le_sq₀ (norm_nonneg _) (norm_nonneg _)).mp h2
  · rintro ⟨hp, H⟩
    refine ⟨hp, fun y hy => ?_⟩
    have h2 : ‖p - z‖ ^ 2 ≤ ‖y - z‖ ^ 2 := pow_le_pow_left₀ (norm_nonneg _) (H y hy) 2
    simp only [zero_add]
    exact mul_le_mul_of_nonneg_left h2 hc.le

/-- Every projected-gradient instance obeys the upper bound of the one-step theorem. -/
theorem ProjInstance.gap_le {α : ℝ} {f : E → ℝ} {f' : E → E} {C : Set E} {x0 x1 xs : E}
    (hα : 0 < α) (I : ProjInstance α f f' C x0 x1 xs) :
    f x1 - f xs ≤ W α * ‖x0 - xs‖ ^ 2 := by
  have := one_step_le_W hα I.f_convex I.f_grad I.f_lip (convexOn_const 0 I.C_convex)
    I.minimizer I.proj
  simpa using this

theorem convex_halfspace_le (s : E) : Convex ℝ {z : E | ⟪s, z⟫ ≤ 0} := by
  intro x hx z hz a b ha hb _
  simp only [mem_ofPred_eq, inner_add_right, real_inner_smul_right] at *
  have h1 := mul_le_mul_of_nonneg_left hx ha
  have h2 := mul_le_mul_of_nonneg_left hz hb
  linarith

theorem convex_halfspace_ge (s : E) : Convex ℝ {z : E | 0 ≤ ⟪s, z⟫} := by
  intro x hx z hz a b ha hb _
  simp only [mem_ofPred_eq, inner_add_right, real_inner_smul_right] at *
  have h1 := mul_nonneg ha hx
  have h2 := mul_nonneg hb hz
  linarith

theorem isClosed_halfspace_le (s : E) : IsClosed {z : E | ⟪s, z⟫ ≤ 0} :=
  isClosed_le (by fun_prop) continuous_const

theorem isClosed_halfspace_ge (s : E) : IsClosed {z : E | 0 ≤ ⟪s, z⟫} :=
  isClosed_le continuous_const (by fun_prop)

/-- **Abstract middle-regime instance, indicator version.** Same data as
`instance_quadratic_hinge`, with the hinge `max 0 ⟪s,·⟫` replaced by the indicator of the
half-space `{z | ⟪s,z⟫ ≤ 0}`. -/
theorem instance_quadratic_halfspace {e s x0 y : E} {α : ℝ} (hα : 0 < α) (he : ‖e‖ = 1)
    (hsy : ⟪s, y⟫ = 0) (hstep : x0 - α • (⟪e, x0⟫ • e) - y = α • s) :
    ProjInstance α (fun z : E => ⟪e, z⟫ ^ 2 / 2) (fun z : E => ⟪e, z⟫ • e)
      {z : E | ⟪s, z⟫ ≤ 0} x0 y 0 where
  C_convex := convex_halfspace_le s
  C_closed := isClosed_halfspace_le s
  f_convex := convexOn_half_inner_sq e
  f_grad := hasGradAt_half_inner_sq e
  f_lip := gradLipschitz_inner_smul he
  minimizer := by
    refine ⟨by simp, fun z _ => ?_⟩
    simp only [inner_zero_right, add_zero]
    have h2 := sq_nonneg ⟪e, z⟫
    linarith
  proj := by
    apply isProxWithin_of_subgrad hα (by simp [hsy])
    show IsSubgradWithinAt _ _ (α⁻¹ • (x0 - α • (⟪e, x0⟫ • e) - y)) y
    rw [hstep, smul_smul, inv_mul_cancel₀ hα.ne', one_smul]
    intro z hz
    have hz' : ⟪s, z⟫ ≤ 0 := hz
    show (0 : ℝ) + ⟪s, z - y⟫ ≤ 0
    rw [inner_sub_right, hsy]
    linarith

/-- The gradient map of `z ↦ ⟪e,z⟫²/2 + ⟪s,z⟫`. -/
theorem hasGradAt_half_inner_sq_add_inner (e s z : E) :
    HasGradAt (fun z : E => ⟪e, z⟫ ^ 2 / 2 + ⟪s, z⟫) (⟪e, z⟫ • e + s) z := by
  unfold HasGradAt
  have h1 : HasFDerivAt (fun z : E => ⟪e, z⟫ ^ 2 / 2) (innerSL ℝ (⟪e, z⟫ • e)) z :=
    hasGradAt_half_inner_sq e z
  have h2 : HasFDerivAt (fun z : E => ⟪s, z⟫) (innerSL ℝ s) z := (innerSL ℝ s).hasFDerivAt
  have h3 := h1.add h2
  convert h3 using 1
  ext v
  simp

/-- **Abstract middle-regime instance, feasible start.** `f z = ⟪e,z⟫²/2 + ⟪s,z⟫` on the
half-space `C = {z | 0 ≤ ⟪s,z⟫}`: if `x0 ∈ C` and the plain gradient step from `x0` equals `y`
with `⟪s,y⟫ = 0`, then `y = P_C(x0 - α ∇f(x0))` and all hypotheses hold with `x_* = 0`. -/
theorem instance_quadratic_halfspace_feasible {e s x0 y : E} {α : ℝ} (hα : 0 < α) (he : ‖e‖ = 1)
    (hsy : ⟪s, y⟫ = 0) (hstep : x0 - α • (⟪e, x0⟫ • e) - y = α • s) :
    ProjInstance α (fun z : E => ⟪e, z⟫ ^ 2 / 2 + ⟪s, z⟫) (fun z : E => ⟪e, z⟫ • e + s)
      {z : E | 0 ≤ ⟪s, z⟫} x0 y 0 where
  C_convex := convex_halfspace_ge s
  C_closed := isClosed_halfspace_ge s
  f_convex := by
    refine (convexOn_half_inner_sq e).add ⟨convex_univ, fun x _ z _ a b _ _ _ => ?_⟩
    simp only [inner_add_right, real_inner_smul_right, smul_eq_mul]
    exact le_refl _
  f_grad := hasGradAt_half_inner_sq_add_inner e s
  f_lip := by
    intro a b
    have := gradLipschitz_inner_smul he a b
    show ‖⟪e, a⟫ • e + s - (⟪e, b⟫ • e + s)‖ ≤ 1 * ‖a - b‖
    rwa [add_sub_add_right_eq_sub]
  minimizer := by
    refine ⟨by simp, fun z hz => ?_⟩
    have hz' : 0 ≤ ⟪s, z⟫ := hz
    simp only [inner_zero_right, add_zero]
    have h2 := sq_nonneg ⟪e, z⟫
    norm_num
    linarith
  proj := by
    have hv : x0 - α • (⟪e, x0⟫ • e + s) = y := by
      have : x0 - α • (⟪e, x0⟫ • e + s) = (x0 - α • (⟪e, x0⟫ • e) - y) - α • s + y := by
        rw [smul_add]; abel
      rw [this, hstep, sub_self, zero_add]
    show IsProxWithin _ _ α (x0 - α • (⟪e, x0⟫ • e + s)) y
    rw [hv]
    refine ⟨by simp [hsy], fun z _ => ?_⟩
    have hnn : (0 : ℝ) ≤ 1 / (2 * α) * ‖z - y‖ ^ 2 := by positivity
    simpa using hnn

/-- **Middle-regime value for projected gradient descent** (projection active).
In any real inner product space with an orthonormal pair, for `0 < α`, `2(α-1)² ≤ 1`
(in particular `3/2 ≤ α ≤ 1 + 1/√2`) and `R > 0` there are `s, x0, y` such that
`f z = ⟪e₁,z⟫²/2`, `C = {z | ⟪s,z⟫ ≤ 0}`, `x_* = 0` is a projected-gradient instance with
`‖x0 - x_*‖ = R` and gap `R²/(8α(2-α))`. -/
theorem lower_mid_projected {e1 e2 : E} (h1 : ‖e1‖ = 1) (h2 : ‖e2‖ = 1) (h12 : ⟪e1, e2⟫ = 0)
    {α R : ℝ} (hα : 0 < α) (hα' : 2 * (α - 1) ^ 2 ≤ 1) (hR : 0 < R) :
    ∃ s x0 y : E,
      (ProjInstance α (fun z : E => ⟪e1, z⟫ ^ 2 / 2) (fun z : E => ⟪e1, z⟫ • e1)
        {z : E | ⟪s, z⟫ ≤ 0} x0 y 0 ∧
       ProjInstance α (fun z : E => ⟪e1, z⟫ ^ 2 / 2 + ⟪s, z⟫) (fun z : E => ⟪e1, z⟫ • e1 + s)
        {z : E | 0 ≤ ⟪s, z⟫} x0 y 0) ∧
      0 ≤ ⟪s, x0⟫ ∧
      ‖x0 - 0‖ = R ∧
      ⟪e1, y⟫ ^ 2 / 2 - ⟪e1, (0 : E)⟫ ^ 2 / 2 = 1 / (8 * α * (2 - α)) * R ^ 2 ∧
      (⟪e1, y⟫ ^ 2 / 2 + ⟪s, y⟫) - (⟪e1, (0 : E)⟫ ^ 2 / 2 + ⟪s, (0 : E)⟫)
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
  have hsx : 0 ≤ ⟪s, x0⟫ := by
    have : ⟪s, x0⟫ = R * R * ((1 - 2 * (α - 1) ^ 2) * (α - 1) + w ^ 2) / (2 * α * q ^ 2) := by
      simp only [hs, hx0, inner_add_left, inner_add_right, real_inner_smul_left,
        real_inner_smul_right, h11, h22, h12, h21]
      field_simp
      ring
    rw [this, hw2]
    have e : (1 - 2 * (α - 1) ^ 2) * (α - 1) + (1 - 2 * (α - 1) ^ 2)
        = (1 - 2 * (α - 1) ^ 2) * α := by ring
    rw [e]
    have hn : 0 ≤ (1 - 2 * (α - 1) ^ 2) * α := mul_nonneg (by linarith) hα.le
    positivity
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
  have hgap : (R * (-1 / (2 * q))) ^ 2 / 2 = 1 / (8 * α * (2 - α)) * R ^ 2 := by
    have : (R * (-1 / (2 * q))) ^ 2 / 2 = 1 / (8 * q ^ 2) * R ^ 2 := by
      field_simp
      ring
    rw [this, hq2]
    ring
  refine ⟨s, x0, y, ⟨instance_quadratic_halfspace hα h1 hsy hstep,
    instance_quadratic_halfspace_feasible hα h1 hsy hstep⟩, hsx, ?_, ?_, ?_⟩
  · rw [sub_zero]
    exact (sq_eq_sq₀ (norm_nonneg _) hR.le).mp hnorm
  · rw [hiny, inner_zero_right, hgap]
    ring
  · rw [hiny, hsy, inner_zero_right, inner_zero_right, hgap]
    ring

/-- **Projected gradient descent attains `W α R²` on the middle regime** (`dim ≥ 2`):
combination of `lower_mid_projected` with `W_mid`. -/
theorem W_attained_projected_mid {e1 e2 : E} (h1 : ‖e1‖ = 1) (h2 : ‖e2‖ = 1)
    (h12 : ⟪e1, e2⟫ = 0) {α R : ℝ} (hα1 : 3 / 2 ≤ α) (hα2 : α ≤ 1 + 1 / Real.sqrt 2)
    (hR : 0 < R) :
    ∃ (f : E → ℝ) (f' : E → E) (C : Set E) (x0 x1 : E),
      ProjInstance α f f' C x0 x1 0 ∧ x0 ∈ C ∧ ‖x0 - 0‖ = R ∧ f x1 - f 0 = W α * R ^ 2 := by
  have hα : 0 < α := by linarith
  obtain ⟨s, x0, y, ⟨_, I⟩, hsx, hn, _, hg⟩ :=
    lower_mid_projected h1 h2 h12 hα (mid_regime_poly hα1 hα2) hR
  refine ⟨_, _, _, x0, y, I, hsx, hn, ?_⟩
  rw [W_mid hα1 hα2]
  exact hg

end ProxExactRates
