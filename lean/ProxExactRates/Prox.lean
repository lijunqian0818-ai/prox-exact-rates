import ProxExactRates.SmoothConvex

/-!
# Optimality conditions (II): from minimisers to subgradient relations

* `subgrad_of_isMin_add`     : if `u` minimises `g + h` over a convex `D`, `g` is differentiable
  at `u` with gradient `g'` and `h` is convex on `D`, then `-g'` is a subgradient of `h` at `u`.
  (No convexity of `g` is needed.)
* `subgrad_of_minimizer`     : `x_*` minimises `f + h`  ⟹  `-f' x_*  ∈ ∂h(x_*)`.
* `hasGradAt_prox_quadratic` : gradient of `y ↦ ‖y - z‖²/(2α)`.
* `subgrad_of_isProxWithin`  : `p = prox_{αh}(z)`  ⟹  `(z - p)/α ∈ ∂h(p)`.
* `isProxGradStep_of_prox`   : `p = prox_{αh}(x - α f' x)` ⟹ `IsProxGradStep f' h D α x p`.
-/

open InnerProductSpace Set Filter Topology
open scoped RealInnerProductSpace

namespace ProxExactRates

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- First-order optimality for a composite objective `g + h` on a convex domain. -/
theorem subgrad_of_isMin_add {g h : E → ℝ} {D : Set E} {g' u : E}
    (hh : ConvexOn ℝ D h) (hg : HasGradAt g g' u) (hu : u ∈ D)
    (hmin : ∀ y ∈ D, g u + h u ≤ g y + h y) :
    IsSubgradWithinAt h D (-g') u := by
  intro y hy
  set d : E := y - u with hd
  have hψ : HasDerivAt (fun t : ℝ => g (u + t • d)) ⟪g', d⟫ 0 :=
    hasDerivAt_comp_line u d 0 (by simpa using hg)
  have hlim := hψ.tendsto_slope_zero_right
  have hev : ∀ᶠ t : ℝ in 𝓝[>] 0, h u - h y ≤ t⁻¹ • (g (u + (0 + t) • d) - g (u + (0 : ℝ) • d)) := by
    filter_upwards [Ioc_mem_nhdsGT (zero_lt_one' ℝ)] with t ht
    obtain ⟨ht0, ht1⟩ := ht
    have hpt : u + t • d = (1 - t) • u + t • y := by
      simp only [hd, smul_sub, sub_smul, one_smul]; abel
    have hmem : u + t • d ∈ D := by
      rw [hpt]
      exact hh.1 hu hy (by linarith) ht0.le (by ring)
    have hconv : h (u + t • d) ≤ (1 - t) * h u + t * h y := by
      rw [hpt]
      have := hh.2 hu hy (show (0 : ℝ) ≤ 1 - t by linarith) ht0.le (by ring)
      simpa [smul_eq_mul] using this
    have hm := hmin _ hmem
    simp only [zero_add, zero_smul, add_zero, smul_eq_mul]
    rw [le_inv_mul_iff₀ ht0]
    nlinarith
  have := ge_of_tendsto hlim hev
  rw [inner_neg_left]
  linarith

/-- If `xs` minimises `f + h` over the convex set `D`, then `-f' xs` is a subgradient of `h`
at `xs`. -/
theorem subgrad_of_minimizer {f h : E → ℝ} {D : Set E} {g xs : E}
    (hh : ConvexOn ℝ D h) (hf : HasGradAt f g xs) (hmin : IsMinimizerWithin f h D xs) :
    IsSubgradWithinAt h D (-g) xs :=
  subgrad_of_isMin_add hh hf hmin.1 hmin.2

/-- Gradient of the proximal quadratic. -/
theorem hasGradAt_prox_quadratic {α : ℝ} (hα : α ≠ 0) (z p : E) :
    HasGradAt (fun y : E => (1 / (2 * α)) * ‖y - z‖ ^ 2) (α⁻¹ • (p - z)) p := by
  have h0 : HasFDerivAt (fun y : E => y - z) (ContinuousLinearMap.id ℝ E) p :=
    (hasFDerivAt_id p).sub_const z
  have hn : HasFDerivAt (fun w : E => ‖w‖ ^ 2) (2 • innerSL ℝ (p - z)) (p - z) :=
    (hasStrictFDerivAt_norm_sq (p - z)).hasFDerivAt
  have h1 : HasFDerivAt (fun y : E => ‖y - z‖ ^ 2)
      ((2 • innerSL ℝ (p - z)).comp (ContinuousLinearMap.id ℝ E)) p :=
    HasFDerivAt.comp (g := fun w : E => ‖w‖ ^ 2) p hn h0
  have h2 := h1.const_mul (1 / (2 * α))
  unfold HasGradAt
  convert h2 using 1
  ext v
  simp
  field_simp

/-- **Prox optimality.** If `p = prox_{αh}(z)` (minimiser over the convex domain `D`), then
`(z - p)/α` is a subgradient of `h` at `p`. -/
theorem subgrad_of_isProxWithin {h : E → ℝ} {D : Set E} {α : ℝ} {z p : E} (hα : α ≠ 0)
    (hh : ConvexOn ℝ D h) (hp : IsProxWithin h D α z p) :
    IsSubgradWithinAt h D (α⁻¹ • (z - p)) p := by
  have := subgrad_of_isMin_add (g := fun y : E => (1 / (2 * α)) * ‖y - z‖ ^ 2) hh
    (hasGradAt_prox_quadratic hα z p) hp.1 (fun y hy => by linarith [hp.2 y hy])
  have e : -(α⁻¹ • (p - z)) = α⁻¹ • (z - p) := by rw [← smul_neg, neg_sub]
  rwa [e] at this

/-- The genuine proximal gradient step `p = prox_{αh}(x - α ∇f(x))` satisfies the certificate
form `IsProxGradStep`. -/
theorem isProxGradStep_of_prox {f' : E → E} {h : E → ℝ} {D : Set E} {α : ℝ} {x p : E}
    (hα : α ≠ 0) (hh : ConvexOn ℝ D h) (hp : IsProxWithin h D α (x - α • f' x) p) :
    IsProxGradStep f' h D α x p := by
  refine ⟨hp.1, ?_⟩
  have := subgrad_of_isProxWithin hα hh hp
  have e : α⁻¹ • (x - α • f' x - p) = α⁻¹ • (x - p) - f' x := by
    rw [sub_right_comm, smul_sub, smul_smul, inv_mul_cancel₀ hα, one_smul]
  rwa [e] at this

/-- Everywhere-finite version (`D = univ`). -/
theorem subgrad_of_prox_univ {h : E → ℝ} {α : ℝ} {z p : E} (hα : α ≠ 0)
    (hh : ConvexOn ℝ univ h)
    (hp : ∀ y, h p + (1 / (2 * α)) * ‖p - z‖ ^ 2 ≤ h y + (1 / (2 * α)) * ‖y - z‖ ^ 2) :
    IsSubgradAt h (α⁻¹ • (z - p)) p :=
  isSubgradWithinAt_univ.mp (subgrad_of_isProxWithin hα hh ⟨mem_univ _, fun y _ => hp y⟩)

end ProxExactRates
