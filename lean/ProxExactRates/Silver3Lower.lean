import ProxExactRates.CertSilver3

/-!
# Three silver steps (lower bound and exactness): the constant `(√2 - 1)/8` cannot be improved

The extremal instance, on `E = ℝ`, scaled by `R > 0`:

`f = 0`, `h(x) = b·|x|` with `b = (√2 - 1)/4 · R`, `x₀ = R`, `x_* = 0`.

The prox of `α·b·|·|` at `z ≥ α·b` is `z - α·b` (soft thresholding on the positive side), so
`x₁ = R - √2 b`, `x₂ = x₁ - 2b`, `x₃ = x₂ - √2 b = R/2`, and
`F(x₃) - F(x_*) = b·R/2 = (√2 - 1)/8 · R²`.

Main statements:

* `silver3_lower_instance`   : the instance, for every `R > 0`, with every hypothesis of
  `silver3_upper_bound` verified (`D = univ`), and equality in the bound.
* `silver3_constant_optimal` : any constant `c` valid for all one-dimensional instances
  satisfies `(√2 - 1)/8 ≤ c`.
* `silver3_exact`            : upper bound (any real inner product space) together with
  optimality of the constant.

All helper lemmas live in the namespace `ProxExactRates.Silver3`.
-/

open InnerProductSpace Set
open scoped RealInnerProductSpace

namespace ProxExactRates

namespace Silver3

/-- The zero function on `ℝ` has gradient `0` everywhere. -/
theorem hasGradAt_zero (x : ℝ) : HasGradAt (fun _ : ℝ => (0 : ℝ)) 0 x := by
  have h0 : innerSL ℝ (0 : ℝ) = 0 := map_zero _
  rw [HasGradAt, h0]
  exact hasFDerivAt_const (0 : ℝ) x

/-- `x ↦ b·|x|` is convex for `b ≥ 0`. -/
theorem convexOn_mul_abs {b : ℝ} (hb : 0 ≤ b) : ConvexOn ℝ univ (fun x : ℝ => b * |x|) := by
  have h : ConvexOn ℝ (univ : Set ℝ) (fun x : ℝ => b • ‖x‖) :=
    (convexOn_norm (convex_univ : Convex ℝ (univ : Set ℝ))).smul hb
  simpa only [Real.norm_eq_abs, smul_eq_mul] using h

/-- Soft thresholding on the positive side: for `b ≥ 0`, `α > 0` and `z ≥ α·b`,
`prox_{α·b|·|}(z) = z - α·b`. -/
theorem isProx_mul_abs {b α z : ℝ} (hb : 0 ≤ b) (hα : 0 < α) (hz : α * b ≤ z) :
    IsProxWithin (fun x : ℝ => b * |x|) univ α z (z - α * b) := by
  refine ⟨mem_univ _, fun y _ => ?_⟩
  simp only [Real.norm_eq_abs, sq_abs]
  rw [abs_of_nonneg (by linarith : (0 : ℝ) ≤ z - α * b)]
  have hy : b * y ≤ b * |y| := mul_le_mul_of_nonneg_left (le_abs_self y) hb
  have key : b * y + 1 / (2 * α) * (y - z) ^ 2
      - (b * (z - α * b) + 1 / (2 * α) * (z - α * b - z) ^ 2)
      = 1 / (2 * α) * (y - z + α * b) ^ 2 := by
    field_simp
    ring
  have hsq : 0 ≤ 1 / (2 * α) * (y - z + α * b) ^ 2 := by positivity
  linarith

end Silver3

/-- **Lower-bound instance for the three-step silver bound, with `r` in place of `√2`.**
`f = 0`, `h = b|·|`, `b = (r - 1)/4 · R`, `x₀ = R`, `x_* = 0`; the three iterates are
`R - r b`, `R - r b - 2b`, `R - r b - 2b - r b = R/2`. -/
theorem silver3_lower_instance_of_sq_two {r R : ℝ} (hr : 0 < r) (hr2 : r ^ 2 = 2) (hR : 0 < R) :
    ∃ (f h f' : ℝ → ℝ) (x0 x1 x2 x3 xs : ℝ),
      ConvexOn ℝ univ f ∧ (∀ x, HasGradAt f (f' x) x) ∧ GradLipschitz f' 1 ∧
      ConvexOn ℝ univ h ∧ IsMinimizerWithin f h univ xs ∧
      IsProxWithin h univ r (x0 - r • f' x0) x1 ∧
      IsProxWithin h univ 2 (x1 - (2 : ℝ) • f' x1) x2 ∧
      IsProxWithin h univ r (x2 - r • f' x2) x3 ∧
      ‖x0 - xs‖ = R ∧ x3 = R / 2 ∧
      f x3 + h x3 - (f xs + h xs) = (r - 1) / 8 * ‖x0 - xs‖ ^ 2 := by
  obtain ⟨hlo, hhi⟩ := sq_two_bounds hr hr2
  set b : ℝ := (r - 1) / 4 * R with hbdef
  have hb : 0 ≤ b := by
    have : 0 ≤ (r - 1) / 4 := by linarith
    exact mul_nonneg this hR.le
  have hrb : 0 ≤ r * b := mul_nonneg hr.le hb
  -- total displacement: `(2 + 2r) b = R/2`
  have hsum : r * b + 2 * b + r * b = R / 2 := by
    have e : r * b + 2 * b + r * b = (r ^ 2 - 1) / 2 * R := by rw [hbdef]; ring
    rw [e, hr2]; ring
  refine ⟨fun _ => 0, fun x => b * |x|, fun _ => 0, R, R - r * b, R - r * b - 2 * b,
    R - r * b - 2 * b - r * b, 0, convexOn_const 0 convex_univ, Silver3.hasGradAt_zero, ?_,
    Silver3.convexOn_mul_abs hb, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro x y
    simp
  · refine ⟨mem_univ _, fun y _ => ?_⟩
    have : 0 ≤ b * |y| := mul_nonneg hb (abs_nonneg y)
    simpa using this
  · have h := Silver3.isProx_mul_abs (z := R) hb hr (by linarith)
    simpa using h
  · have h := Silver3.isProx_mul_abs (z := R - r * b) hb two_pos (by linarith)
    simpa using h
  · have h := Silver3.isProx_mul_abs (z := R - r * b - 2 * b) hb hr (by linarith)
    simpa using h
  · simp [abs_of_pos hR]
  · linarith
  · have hx3 : R - r * b - 2 * b - r * b = R / 2 := by linarith
    have hR2 : |R / 2| = R / 2 := abs_of_pos (by linarith)
    simp only [hx3, hR2, sub_zero, abs_zero, mul_zero, zero_add, Real.norm_eq_abs, sq_abs]
    rw [hbdef]
    ring

/-- **Lower-bound instance for the three-step silver bound.**  For every `R > 0` there is a
one-dimensional instance with `h` finite everywhere, satisfying every hypothesis of
`silver3_upper_bound`, with `‖x₀ - x_*‖ = R` and `F(x₃) - F(x_*) = (√2 - 1)/8 · R²`. -/
theorem silver3_lower_instance {R : ℝ} (hR : 0 < R) :
    ∃ (f h f' : ℝ → ℝ) (x0 x1 x2 x3 xs : ℝ),
      ConvexOn ℝ univ f ∧ (∀ x, HasGradAt f (f' x) x) ∧ GradLipschitz f' 1 ∧
      ConvexOn ℝ univ h ∧ IsMinimizerWithin f h univ xs ∧
      IsProxWithin h univ (Real.sqrt 2) (x0 - Real.sqrt 2 • f' x0) x1 ∧
      IsProxWithin h univ 2 (x1 - (2 : ℝ) • f' x1) x2 ∧
      IsProxWithin h univ (Real.sqrt 2) (x2 - Real.sqrt 2 • f' x2) x3 ∧
      ‖x0 - xs‖ = R ∧
      f x3 + h x3 - (f xs + h xs) = (Real.sqrt 2 - 1) / 8 * R ^ 2 := by
  obtain ⟨f, h, f', x0, x1, x2, x3, xs, h1, h2, h3, h4, h5, h6, h7, h8, h9, -, h11⟩ :=
    silver3_lower_instance_of_sq_two (Real.sqrt_pos.mpr two_pos) (Real.sq_sqrt two_pos.le) hR
  exact ⟨f, h, f', x0, x1, x2, x3, xs, h1, h2, h3, h4, h5, h6, h7, h8, h9, by rw [h11, h9]⟩

/-- **The constant of the three-step silver bound cannot be improved.**  If `c` is such that the
bound `F(x₃) - F(x_*) ≤ c · ‖x₀ - x_*‖²` holds for every one-dimensional instance (`E = ℝ`,
`h` finite everywhere), then `(√2 - 1)/8 ≤ c`. -/
theorem silver3_constant_optimal (c : ℝ)
    (hc : ∀ (f h f' : ℝ → ℝ) (x0 x1 x2 x3 xs : ℝ),
      ConvexOn ℝ univ f → (∀ x, HasGradAt f (f' x) x) → GradLipschitz f' 1 →
      ConvexOn ℝ univ h → IsMinimizerWithin f h univ xs →
      IsProxWithin h univ (Real.sqrt 2) (x0 - Real.sqrt 2 • f' x0) x1 →
      IsProxWithin h univ 2 (x1 - (2 : ℝ) • f' x1) x2 →
      IsProxWithin h univ (Real.sqrt 2) (x2 - Real.sqrt 2 • f' x2) x3 →
      f x3 + h x3 - (f xs + h xs) ≤ c * ‖x0 - xs‖ ^ 2) :
    (Real.sqrt 2 - 1) / 8 ≤ c := by
  obtain ⟨f, h, f', x0, x1, x2, x3, xs, h1, h2, h3, h4, h5, h6, h7, h8, h9, h10⟩ :=
    silver3_lower_instance one_pos
  have := hc f h f' x0 x1 x2 x3 xs h1 h2 h3 h4 h5 h6 h7 h8
  rw [h10, h9] at this
  linarith

/-- **Exact worst-case constant of the three-step silver schedule, `L = 1`.**

1. *Upper bound.*  In every real inner product space `E`: if `f` is convex with 1-Lipschitz
   gradient, `h` is convex on a convex domain `D`, `xs` minimises `f + h` over `D` and
   `x₁, x₂, x₃` are the proximal gradient iterates with stepsizes `(√2, 2, √2)`, then
   `F(x₃) - F(x_*) ≤ (√2 - 1)/8 · ‖x₀ - x_*‖²`.
2. *Tightness.*  For every `R > 0` there is such an instance on `E = ℝ` with `D = univ`,
   `‖x₀ - x_*‖ = R` and `F(x₃) - F(x_*) = (√2 - 1)/8 · R²`. -/
theorem silver3_exact :
    (∀ (E : Type) [NormedAddCommGroup E] [InnerProductSpace ℝ E]
      (f h : E → ℝ) (f' : E → E) (D : Set E) (x0 x1 x2 x3 xs : E),
      ConvexOn ℝ univ f → (∀ x, HasGradAt f (f' x) x) → GradLipschitz f' 1 →
      ConvexOn ℝ D h → IsMinimizerWithin f h D xs →
      IsProxWithin h D (Real.sqrt 2) (x0 - Real.sqrt 2 • f' x0) x1 →
      IsProxWithin h D 2 (x1 - (2 : ℝ) • f' x1) x2 →
      IsProxWithin h D (Real.sqrt 2) (x2 - Real.sqrt 2 • f' x2) x3 →
      f x3 + h x3 - (f xs + h xs) ≤ (Real.sqrt 2 - 1) / 8 * ‖x0 - xs‖ ^ 2) ∧
    (∀ R : ℝ, 0 < R →
      ∃ (f h f' : ℝ → ℝ) (x0 x1 x2 x3 xs : ℝ),
        ConvexOn ℝ univ f ∧ (∀ x, HasGradAt f (f' x) x) ∧ GradLipschitz f' 1 ∧
        ConvexOn ℝ univ h ∧ IsMinimizerWithin f h univ xs ∧
        IsProxWithin h univ (Real.sqrt 2) (x0 - Real.sqrt 2 • f' x0) x1 ∧
        IsProxWithin h univ 2 (x1 - (2 : ℝ) • f' x1) x2 ∧
        IsProxWithin h univ (Real.sqrt 2) (x2 - Real.sqrt 2 • f' x2) x3 ∧
        ‖x0 - xs‖ = R ∧
        f x3 + h x3 - (f xs + h xs) = (Real.sqrt 2 - 1) / 8 * R ^ 2) :=
  ⟨fun _ _ _ _ _ _ _ _ _ _ _ _ hconv hf hL hh hmin hp1 hp2 hp3 =>
      silver3_upper_bound hconv hf hL hh hmin hp1 hp2 hp3,
    fun _ hR => silver3_lower_instance hR⟩

end ProxExactRates
