import ProxExactRates.Defs

/-!
# Smooth convex functions: descent lemma and the interpolation inequality (I)

* `hasDerivAt_comp_line`     : derivative of `t ↦ f (x + t • d)`.
* `descent_lemma`            : `f y ≤ f x + ⟪f' x, y - x⟫ + (L/2) ‖y - x‖²` (no convexity needed).
* `convex_first_order`       : `f x + ⟪f' x, y - x⟫ ≤ f y` for convex differentiable `f`.
* `smooth_convex_interp`     : `f x + ⟪f' x, y - x⟫ + (1/(2L)) ‖f' x - f' y‖² ≤ f y`.
-/

open InnerProductSpace Set
open scoped RealInnerProductSpace

namespace ProxExactRates

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Derivative of `f` along a line. -/
theorem hasDerivAt_comp_line {f : E → ℝ} {g : E} (x d : E) (t : ℝ)
    (hf : HasGradAt f g (x + t • d)) :
    HasDerivAt (fun s : ℝ => f (x + s • d)) ⟪g, d⟫ t := by
  have hline : HasDerivAt (fun s : ℝ => x + s • d) d t := by
    simpa using ((hasDerivAt_id t).smul_const d).const_add x
  have hf' : HasFDerivAt f (innerSL ℝ g) (x + t • d) := hf
  have := HasFDerivAt.comp_hasDerivAt (l := f) t hf' hline
  simpa [Function.comp_def] using this

/-- **Descent lemma.** If `f` has an `L`-Lipschitz gradient `f'`, then
`f y ≤ f x + ⟪f' x, y - x⟫ + (L/2) ‖y - x‖²`. -/
theorem descent_lemma {f : E → ℝ} {f' : E → E} {L : ℝ}
    (hf : ∀ x, HasGradAt f (f' x) x) (hL : GradLipschitz f' L) (x y : E) :
    f y ≤ f x + ⟪f' x, y - x⟫ + L / 2 * ‖y - x‖ ^ 2 := by
  set d : E := y - x with hd
  -- the auxiliary function is antitone on `[0, ∞)`
  let φ : ℝ → ℝ := fun t => f (x + t • d) - t * ⟪f' x, d⟫ - L / 2 * t ^ 2 * ‖d‖ ^ 2
  have hφ : ∀ t, HasDerivAt φ (⟪f' (x + t • d), d⟫ - ⟪f' x, d⟫ - L * t * ‖d‖ ^ 2) t := by
    intro t
    have h1 := hasDerivAt_comp_line x d t (hf (x + t • d))
    have h2 : HasDerivAt (fun s : ℝ => s * ⟪f' x, d⟫) ⟪f' x, d⟫ t := by
      simpa using (hasDerivAt_id t).mul_const ⟪f' x, d⟫
    have h3 : HasDerivAt (fun s : ℝ => L / 2 * s ^ 2 * ‖d‖ ^ 2) (L * t * ‖d‖ ^ 2) t := by
      have := (((hasDerivAt_pow 2 t).const_mul (L / 2)).mul_const (‖d‖ ^ 2))
      convert this using 1
      push_cast
      ring
    exact (h1.sub h2).sub h3
  have hanti : AntitoneOn φ (Ici (0 : ℝ)) := by
    apply antitoneOn_of_deriv_nonpos (convex_Ici 0)
    · exact fun t _ => (hφ t).continuousAt.continuousWithinAt
    · exact fun t _ => (hφ t).differentiableAt.differentiableWithinAt
    · intro t ht
      rw [interior_Ici] at ht
      have ht0 : (0 : ℝ) < t := ht
      rw [(hφ t).deriv]
      have h1 : ⟪f' (x + t • d), d⟫ - ⟪f' x, d⟫ = ⟪f' (x + t • d) - f' x, d⟫ := by
        rw [inner_sub_left]
      have h2 : ⟪f' (x + t • d) - f' x, d⟫ ≤ ‖f' (x + t • d) - f' x‖ * ‖d‖ :=
        real_inner_le_norm _ _
      have h3 : ‖f' (x + t • d) - f' x‖ ≤ L * (t * ‖d‖) := by
        have := hL (x + t • d) x
        rwa [add_sub_cancel_left, norm_smul, Real.norm_of_nonneg ht0.le] at this
      have h4 : ‖f' (x + t • d) - f' x‖ * ‖d‖ ≤ L * (t * ‖d‖) * ‖d‖ :=
        mul_le_mul_of_nonneg_right h3 (norm_nonneg d)
      nlinarith
  have h01 := hanti (mem_Ici.mpr (le_refl (0 : ℝ))) (mem_Ici.mpr (zero_le_one' ℝ))
    (zero_le_one' ℝ)
  have hxd : x + d = y := by simp [hd]
  simp only [φ, one_smul, zero_smul, add_zero, hxd] at h01
  nlinarith

/-- **First-order condition for convexity**: a convex differentiable function lies above its
tangent planes. -/
theorem convex_first_order {f : E → ℝ} {g : E} (hconv : ConvexOn ℝ univ f) {x : E}
    (hf : HasGradAt f g x) (y : E) :
    f x + ⟪g, y - x⟫ ≤ f y := by
  set d : E := y - x with hd
  let ψ : ℝ → ℝ := fun t => f (x + t • d)
  have hψconv : ConvexOn ℝ univ ψ := by
    refine ⟨convex_univ, ?_⟩
    intro s _ t _ a b ha hb hab
    have key : x + (a • s + b • t) • d = a • (x + s • d) + b • (x + t • d) := by
      have : x = a • x + b • x := by rw [← add_smul, hab, one_smul]
      nth_rewrite 1 [this]
      simp only [smul_add, add_smul, smul_smul]
      abel
    simp only [ψ]
    rw [key]
    exact hconv.2 (mem_univ _) (mem_univ _) ha hb hab
  have hψ0 : HasDerivAt ψ ⟪g, d⟫ 0 :=
    hasDerivAt_comp_line x d 0 (by simpa using hf)
  have := hψconv.le_slope_of_hasDerivAt (mem_univ 0) (mem_univ 1) zero_lt_one hψ0
  have hxd : x + d = y := by simp [hd]
  simp only [slope, ψ, sub_zero, inv_one, vsub_eq_sub, one_smul, zero_smul, add_zero,
    smul_eq_mul, one_mul, hxd] at this
  linarith

/-- **Smooth convex interpolation inequality (I).** For `f` convex with `L`-Lipschitz
gradient `f'`, `L > 0`:
`f x + ⟪f' x, y - x⟫ + (1/(2L)) ‖f' x - f' y‖² ≤ f y`. -/
theorem smooth_convex_interp {f : E → ℝ} {f' : E → E} {L : ℝ} (hLpos : 0 < L)
    (hconv : ConvexOn ℝ univ f) (hf : ∀ x, HasGradAt f (f' x) x)
    (hL : GradLipschitz f' L) (x y : E) :
    f x + ⟪f' x, y - x⟫ + 1 / (2 * L) * ‖f' x - f' y‖ ^ 2 ≤ f y := by
  set g : E := f' y - f' x with hg
  set z : E := y - L⁻¹ • g with hz
  have h1 := convex_first_order hconv (hf x) z
  have h2 := descent_lemma hf hL y z
  have hzy : z - y = -(L⁻¹ • g) := by simp [hz]
  have hzx : z - x = (y - x) - L⁻¹ • g := by simp [hz]; abel
  rw [hzy, norm_neg, norm_smul, inner_neg_right, inner_smul_right] at h2
  rw [hzx, inner_sub_right, inner_smul_right] at h1
  have hgg : ⟪f' y, g⟫ - ⟪f' x, g⟫ = ‖g‖ ^ 2 := by
    rw [← inner_sub_left, real_inner_self_eq_norm_sq]
  have hnorm : ‖f' x - f' y‖ = ‖g‖ := by rw [hg, norm_sub_rev]
  rw [hnorm]
  have hLi : ‖L⁻¹‖ = L⁻¹ := Real.norm_of_nonneg (inv_nonneg.mpr hLpos.le)
  rw [hLi] at h2
  have e1 : L / 2 * (L⁻¹ * ‖g‖) ^ 2 = 1 / (2 * L) * ‖g‖ ^ 2 := by
    field_simp
  have e2 : L⁻¹ * ⟪f' y, g⟫ - L⁻¹ * ⟪f' x, g⟫ = 1 / L * ‖g‖ ^ 2 := by
    rw [← mul_sub, hgg]; ring
  have e3 : 1 / L * ‖g‖ ^ 2 = 2 * (1 / (2 * L) * ‖g‖ ^ 2) := by
    field_simp
  rw [e1] at h2
  linarith

/-- Version of (I) with Mathlib's `LipschitzWith`. -/
theorem smooth_convex_interp' {f : E → ℝ} {f' : E → E} {K : NNReal} (hK : 0 < K)
    (hconv : ConvexOn ℝ univ f) (hf : ∀ x, HasGradAt f (f' x) x)
    (hL : LipschitzWith K f') (x y : E) :
    f x + ⟪f' x, y - x⟫ + 1 / (2 * (K : ℝ)) * ‖f' x - f' y‖ ^ 2 ≤ f y :=
  smooth_convex_interp (by exact_mod_cast hK) hconv hf (GradLipschitz.of_lipschitzWith hL) x y

end ProxExactRates
