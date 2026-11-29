import ProxExactRates.CertSilver7
import ProxExactRates.Silver3Lower
import ProxExactRates.GeneralL

/-!
# Seven silver steps (lower bound and exactness): the constant `(5√2 - 6)/56` cannot be improved

Instance (b) of `theory/silver7.md`, Section 5, on `E = ℝ`, scaled by `R > 0`:

`f = 0`, `h(x) = b·|x|` with `b = (5√2 - 6)/28 · R = R / (2 (6 + 5√2))`, `x₀ = R`, `x_* = 0`.

The prox of `α·b·|·|` at `z ≥ α·b` is `z - α·b` (soft thresholding on the positive side,
`Silver3.isProx_mul_abs`), so with the stepsizes `(√2, 2, √2, 2 + √2, √2, 2, √2)` every step
subtracts `α_t b`, `x₇ = R - (6 + 5√2) b = R/2`, and
`F(x₇) - F(x_*) = b·R/2 = (5√2 - 6)/56 · R² = R² / (4ρ³ - 4)`, `ρ = 1 + √2`.

Main statements (`L = 1`):

* `silver7_lower_instance`   : the instance, for every `R > 0`, with every hypothesis of
  `silver7_rate_prox` verified (`D = univ`, `xs` a genuine minimiser), and equality in the bound.
* `silver7_constant_optimal` : any constant `c` valid for all one-dimensional instances
  satisfies `(5√2 - 6)/56 ≤ c`.
* `silver7_exact`            : upper bound (any real inner product space) together with
  attainment for every `R > 0`.

General `L > 0` (stepsizes `α_t / L`):

* `silver7_rate_prox_general_L`, `silver7_upper_bound_general_L` : upper bound.
* `silver7_lower_instance_general_L`, `silver7_exact_general_L`,
  `silver7_constant_optimal_general_L` : attainment, exact value, optimality of the constant.
-/

open InnerProductSpace Set
open scoped RealInnerProductSpace

namespace ProxExactRates

/-- `b = (5r - 6)/28 · R` is the same number as `R / (2 (6 + 5r))` when `r ^ 2 = 2`. -/
theorem silver7_slope_eq {r R : ℝ} (hr : 0 < r) (hr2 : r ^ 2 = 2) :
    (5 * r - 6) / 28 * R = R / (2 * (6 + 5 * r)) := by
  have hpos : (0 : ℝ) < 2 * (6 + 5 * r) := by positivity
  rw [eq_div_iff hpos.ne']
  have e : (5 * r - 6) / 28 * R * (2 * (6 + 5 * r)) = (25 * r ^ 2 - 36) / 14 * R := by ring
  rw [e, hr2]
  ring

/-- **Lower-bound instance for the 7-step silver schedule, with `r` in place of `√2`.**
`f = 0`, `h = b|·|`, `b = (5r - 6)/28 · R`, `x₀ = R`, `x_* = 0`; the iterates are
`x_{t+1} = x_t - α_t b` and `x₇ = R/2`. -/
theorem silver7_lower_instance_of_sq_two {r R : ℝ} (hr : 0 < r) (hr2 : r ^ 2 = 2) (hR : 0 < R) :
    ∃ (f h f' : ℝ → ℝ) (x0 x1 x2 x3 x4 x5 x6 x7 xs : ℝ),
      ConvexOn ℝ univ f ∧ (∀ x, HasGradAt f (f' x) x) ∧ GradLipschitz f' 1 ∧
      ConvexOn ℝ univ h ∧ IsMinimizerWithin f h univ xs ∧
      IsProxWithin h univ r (x0 - r • f' x0) x1 ∧
      IsProxWithin h univ 2 (x1 - (2 : ℝ) • f' x1) x2 ∧
      IsProxWithin h univ r (x2 - r • f' x2) x3 ∧
      IsProxWithin h univ (2 + r) (x3 - (2 + r) • f' x3) x4 ∧
      IsProxWithin h univ r (x4 - r • f' x4) x5 ∧
      IsProxWithin h univ 2 (x5 - (2 : ℝ) • f' x5) x6 ∧
      IsProxWithin h univ r (x6 - r • f' x6) x7 ∧
      ‖x0 - xs‖ = R ∧
      (x1 = R - r * ((5 * r - 6) / 28 * R) ∧
        x2 = x1 - 2 * ((5 * r - 6) / 28 * R) ∧
        x3 = x2 - r * ((5 * r - 6) / 28 * R) ∧
        x4 = x3 - (2 + r) * ((5 * r - 6) / 28 * R) ∧
        x5 = x4 - r * ((5 * r - 6) / 28 * R) ∧
        x6 = x5 - 2 * ((5 * r - 6) / 28 * R) ∧
        x7 = x6 - r * ((5 * r - 6) / 28 * R)) ∧
      x7 = R / 2 ∧
      f x7 + h x7 - (f xs + h xs) = (5 * r - 6) / 56 * ‖x0 - xs‖ ^ 2 := by
  obtain ⟨hlo, -⟩ := sq_two_bounds hr hr2
  set b : ℝ := (5 * r - 6) / 28 * R with hbdef
  have hb : 0 ≤ b := by
    have : 0 ≤ (5 * r - 6) / 28 := by linarith
    exact mul_nonneg this hR.le
  have hrb : 0 ≤ r * b := mul_nonneg hr.le hb
  have h2r : (0 : ℝ) < 2 + r := by linarith
  -- total displacement: `(6 + 5r) b = R/2`
  have hsum : 6 * b + 5 * (r * b) = R / 2 := by
    have e : 6 * b + 5 * (r * b) = (25 * r ^ 2 - 36) / 28 * R := by rw [hbdef]; ring
    rw [e, hr2]; ring
  have e4 : (2 + r) * b = 2 * b + r * b := by ring
  refine ⟨fun _ => 0, fun x => b * |x|, fun _ => 0,
    R,
    R - r * b,
    R - r * b - 2 * b,
    R - r * b - 2 * b - r * b,
    R - r * b - 2 * b - r * b - (2 + r) * b,
    R - r * b - 2 * b - r * b - (2 + r) * b - r * b,
    R - r * b - 2 * b - r * b - (2 + r) * b - r * b - 2 * b,
    R - r * b - 2 * b - r * b - (2 + r) * b - r * b - 2 * b - r * b,
    0, convexOn_const 0 convex_univ, Silver3.hasGradAt_zero, ?_,
    Silver3.convexOn_mul_abs hb, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_,
    ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩, ?_, ?_⟩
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
  · have h := Silver3.isProx_mul_abs (z := R - r * b - 2 * b - r * b) hb h2r (by linarith)
    simpa using h
  · have h := Silver3.isProx_mul_abs (z := R - r * b - 2 * b - r * b - (2 + r) * b) hb hr
      (by linarith)
    simpa using h
  · have h := Silver3.isProx_mul_abs (z := R - r * b - 2 * b - r * b - (2 + r) * b - r * b)
      hb two_pos (by linarith)
    simpa using h
  · have h := Silver3.isProx_mul_abs
      (z := R - r * b - 2 * b - r * b - (2 + r) * b - r * b - 2 * b) hb hr (by linarith)
    simpa using h
  · simp [abs_of_pos hR]
  · linarith
  · have hx7 : R - r * b - 2 * b - r * b - (2 + r) * b - r * b - 2 * b - r * b = R / 2 := by
      linarith
    have hR2 : |R / 2| = R / 2 := abs_of_pos (by linarith)
    simp only [hx7, hR2, sub_zero, abs_zero, mul_zero, zero_add, Real.norm_eq_abs, sq_abs]
    rw [hbdef]
    ring

/-- **Lower-bound instance for the 7-step silver schedule.**  For every `R > 0` there is a
one-dimensional instance with `h` finite everywhere, satisfying every hypothesis of
`silver7_rate_prox` (with `xs` a minimiser), with `‖x₀ - x_*‖ = R` and
`F(x₇) - F(x_*) = (5√2 - 6)/56 · R²`. -/
theorem silver7_lower_instance {R : ℝ} (hR : 0 < R) :
    ∃ (f h f' : ℝ → ℝ) (x0 x1 x2 x3 x4 x5 x6 x7 xs : ℝ),
      ConvexOn ℝ univ f ∧ (∀ x, HasGradAt f (f' x) x) ∧ GradLipschitz f' 1 ∧
      ConvexOn ℝ univ h ∧ IsMinimizerWithin f h univ xs ∧
      IsProxWithin h univ (Real.sqrt 2) (x0 - Real.sqrt 2 • f' x0) x1 ∧
      IsProxWithin h univ 2 (x1 - (2 : ℝ) • f' x1) x2 ∧
      IsProxWithin h univ (Real.sqrt 2) (x2 - Real.sqrt 2 • f' x2) x3 ∧
      IsProxWithin h univ (2 + Real.sqrt 2) (x3 - (2 + Real.sqrt 2) • f' x3) x4 ∧
      IsProxWithin h univ (Real.sqrt 2) (x4 - Real.sqrt 2 • f' x4) x5 ∧
      IsProxWithin h univ 2 (x5 - (2 : ℝ) • f' x5) x6 ∧
      IsProxWithin h univ (Real.sqrt 2) (x6 - Real.sqrt 2 • f' x6) x7 ∧
      ‖x0 - xs‖ = R ∧
      f x7 + h x7 - (f xs + h xs) = (5 * Real.sqrt 2 - 6) / 56 * R ^ 2 := by
  obtain ⟨f, h, f', x0, x1, x2, x3, x4, x5, x6, x7, xs, h1, h2, h3, h4, h5, p1, p2, p3, p4,
      p5, p6, p7, hn, -, -, hg⟩ :=
    silver7_lower_instance_of_sq_two (Real.sqrt_pos.mpr two_pos) (Real.sq_sqrt two_pos.le) hR
  exact ⟨f, h, f', x0, x1, x2, x3, x4, x5, x6, x7, xs, h1, h2, h3, h4, h5, p1, p2, p3, p4,
    p5, p6, p7, hn, by rw [hg, hn]⟩

/-- **The explicit instance with its seven iterates** (`E = ℝ`, `f = 0`,
`h = a|·|`, `a = R / (2 (6 + 5√2))`, `x₀ = R`, `x_* = 0`): each step subtracts `α_t a`, the last
iterate is `R/2`, and `F(x₇) - F(x_*) = (5√2 - 6)/56 · R²`. -/
theorem silver7_lower_explicit {R : ℝ} (hR : 0 < R) :
    let a : ℝ := R / (2 * (6 + 5 * Real.sqrt 2))
    let h : ℝ → ℝ := fun x => a * |x|
    let f' : ℝ → ℝ := fun _ => 0
    let x1 : ℝ := R - Real.sqrt 2 * a
    let x2 : ℝ := x1 - 2 * a
    let x3 : ℝ := x2 - Real.sqrt 2 * a
    let x4 : ℝ := x3 - (2 + Real.sqrt 2) * a
    let x5 : ℝ := x4 - Real.sqrt 2 * a
    let x6 : ℝ := x5 - 2 * a
    let x7 : ℝ := x6 - Real.sqrt 2 * a
    IsMinimizerWithin (fun _ : ℝ => (0 : ℝ)) h univ 0 ∧
      IsProxWithin h univ (Real.sqrt 2) (R - Real.sqrt 2 • f' R) x1 ∧
      IsProxWithin h univ 2 (x1 - (2 : ℝ) • f' x1) x2 ∧
      IsProxWithin h univ (Real.sqrt 2) (x2 - Real.sqrt 2 • f' x2) x3 ∧
      IsProxWithin h univ (2 + Real.sqrt 2) (x3 - (2 + Real.sqrt 2) • f' x3) x4 ∧
      IsProxWithin h univ (Real.sqrt 2) (x4 - Real.sqrt 2 • f' x4) x5 ∧
      IsProxWithin h univ 2 (x5 - (2 : ℝ) • f' x5) x6 ∧
      IsProxWithin h univ (Real.sqrt 2) (x6 - Real.sqrt 2 • f' x6) x7 ∧
      x7 = R / 2 ∧
      (0 + h x7) - (0 + h 0) = (5 * Real.sqrt 2 - 6) / 56 * R ^ 2 := by
  intro a h f' x1 x2 x3 x4 x5 x6 x7
  have hr : 0 < Real.sqrt 2 := Real.sqrt_pos.mpr two_pos
  have hr2 : Real.sqrt 2 ^ 2 = 2 := Real.sq_sqrt two_pos.le
  have hlo : 4 / 3 < Real.sqrt 2 := (sq_two_bounds hr hr2).1
  have ha : a = (5 * Real.sqrt 2 - 6) / 28 * R := (silver7_slope_eq hr hr2).symm
  have hb : 0 ≤ a := by
    rw [ha]
    exact mul_nonneg (by linarith) hR.le
  have hrb : 0 ≤ Real.sqrt 2 * a := mul_nonneg hr.le hb
  have h2r : (0 : ℝ) < 2 + Real.sqrt 2 := by linarith
  have hsum : 6 * a + 5 * (Real.sqrt 2 * a) = R / 2 := by
    have e : 6 * a + 5 * (Real.sqrt 2 * a) = (25 * Real.sqrt 2 ^ 2 - 36) / 28 * R := by
      rw [ha]; ring
    rw [e, hr2]; ring
  have e4 : (2 + Real.sqrt 2) * a = 2 * a + Real.sqrt 2 * a := by ring
  have hx7 : x7 = R / 2 := by
    simp only [x7, x6, x5, x4, x3, x2, x1]
    linarith
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, hx7, ?_⟩
  · refine ⟨mem_univ _, fun y _ => ?_⟩
    have : 0 ≤ a * |y| := mul_nonneg hb (abs_nonneg y)
    simpa [h] using this
  · have key := Silver3.isProx_mul_abs (z := R) hb hr (by linarith)
    simpa [h, f', x1] using key
  · have key := Silver3.isProx_mul_abs (z := x1) hb two_pos
      (by simp only [x1]; linarith)
    simpa [h, f', x2] using key
  · have key := Silver3.isProx_mul_abs (z := x2) hb hr
      (by simp only [x2, x1]; linarith)
    simpa [h, f', x3] using key
  · have key := Silver3.isProx_mul_abs (z := x3) hb h2r
      (by simp only [x3, x2, x1]; linarith)
    simpa [h, f', x4] using key
  · have key := Silver3.isProx_mul_abs (z := x4) hb hr
      (by simp only [x4, x3, x2, x1]; linarith)
    simpa [h, f', x5] using key
  · have key := Silver3.isProx_mul_abs (z := x5) hb two_pos
      (by simp only [x5, x4, x3, x2, x1]; linarith)
    simpa [h, f', x6] using key
  · have key := Silver3.isProx_mul_abs (z := x6) hb hr
      (by simp only [x6, x5, x4, x3, x2, x1]; linarith)
    simpa [h, f', x7] using key
  · have hR2 : |R / 2| = R / 2 := abs_of_pos (by linarith)
    simp only [h, hx7, hR2, abs_zero, mul_zero, zero_add, sub_zero]
    rw [ha]
    ring

/-- **The constant of the 7-step silver bound cannot be improved.**  If `c` is such that
`F(x₇) - F(x_*) ≤ c · ‖x₀ - x_*‖²` holds for every one-dimensional instance (`E = ℝ`,
`h` finite everywhere), then `(5√2 - 6)/56 ≤ c`. -/
theorem silver7_constant_optimal (c : ℝ)
    (hc : ∀ (f h f' : ℝ → ℝ) (x0 x1 x2 x3 x4 x5 x6 x7 xs : ℝ),
      ConvexOn ℝ univ f → (∀ x, HasGradAt f (f' x) x) → GradLipschitz f' 1 →
      ConvexOn ℝ univ h → IsMinimizerWithin f h univ xs →
      IsProxWithin h univ (Real.sqrt 2) (x0 - Real.sqrt 2 • f' x0) x1 →
      IsProxWithin h univ 2 (x1 - (2 : ℝ) • f' x1) x2 →
      IsProxWithin h univ (Real.sqrt 2) (x2 - Real.sqrt 2 • f' x2) x3 →
      IsProxWithin h univ (2 + Real.sqrt 2) (x3 - (2 + Real.sqrt 2) • f' x3) x4 →
      IsProxWithin h univ (Real.sqrt 2) (x4 - Real.sqrt 2 • f' x4) x5 →
      IsProxWithin h univ 2 (x5 - (2 : ℝ) • f' x5) x6 →
      IsProxWithin h univ (Real.sqrt 2) (x6 - Real.sqrt 2 • f' x6) x7 →
      f x7 + h x7 - (f xs + h xs) ≤ c * ‖x0 - xs‖ ^ 2) :
    (5 * Real.sqrt 2 - 6) / 56 ≤ c := by
  obtain ⟨f, h, f', x0, x1, x2, x3, x4, x5, x6, x7, xs, h1, h2, h3, h4, h5, p1, p2, p3, p4,
      p5, p6, p7, hn, hg⟩ := silver7_lower_instance one_pos
  have := hc f h f' x0 x1 x2 x3 x4 x5 x6 x7 xs h1 h2 h3 h4 h5 p1 p2 p3 p4 p5 p6 p7
  rw [hg, hn] at this
  linarith

/-- **Exact worst-case constant of the seven-step silver schedule, `L = 1`.**

1. *Upper bound.*  In every real inner product space `E`: if `f` is convex with 1-Lipschitz
   gradient, `h` is convex on a convex domain `D`, `xs` minimises `f + h` over `D` and
   `x₁, …, x₇` are the proximal gradient iterates with stepsizes
   `(√2, 2, √2, 2 + √2, √2, 2, √2)`, then `F(x₇) - F(x_*) ≤ (5√2 - 6)/56 · ‖x₀ - x_*‖²`.
2. *Tightness.*  For every `R > 0` there is such an instance on `E = ℝ` with `D = univ`,
   `‖x₀ - x_*‖ = R` and `F(x₇) - F(x_*) = (5√2 - 6)/56 · R²`. -/
theorem silver7_exact :
    (∀ (E : Type) [NormedAddCommGroup E] [InnerProductSpace ℝ E]
      (f h : E → ℝ) (f' : E → E) (D : Set E) (x0 x1 x2 x3 x4 x5 x6 x7 xs : E),
      ConvexOn ℝ univ f → (∀ x, HasGradAt f (f' x) x) → GradLipschitz f' 1 →
      ConvexOn ℝ D h → IsMinimizerWithin f h D xs →
      IsProxWithin h D (Real.sqrt 2) (x0 - Real.sqrt 2 • f' x0) x1 →
      IsProxWithin h D 2 (x1 - (2 : ℝ) • f' x1) x2 →
      IsProxWithin h D (Real.sqrt 2) (x2 - Real.sqrt 2 • f' x2) x3 →
      IsProxWithin h D (2 + Real.sqrt 2) (x3 - (2 + Real.sqrt 2) • f' x3) x4 →
      IsProxWithin h D (Real.sqrt 2) (x4 - Real.sqrt 2 • f' x4) x5 →
      IsProxWithin h D 2 (x5 - (2 : ℝ) • f' x5) x6 →
      IsProxWithin h D (Real.sqrt 2) (x6 - Real.sqrt 2 • f' x6) x7 →
      f x7 + h x7 - (f xs + h xs) ≤ (5 * Real.sqrt 2 - 6) / 56 * ‖x0 - xs‖ ^ 2) ∧
    (∀ R : ℝ, 0 < R →
      ∃ (f h f' : ℝ → ℝ) (x0 x1 x2 x3 x4 x5 x6 x7 xs : ℝ),
        ConvexOn ℝ univ f ∧ (∀ x, HasGradAt f (f' x) x) ∧ GradLipschitz f' 1 ∧
        ConvexOn ℝ univ h ∧ IsMinimizerWithin f h univ xs ∧
        IsProxWithin h univ (Real.sqrt 2) (x0 - Real.sqrt 2 • f' x0) x1 ∧
        IsProxWithin h univ 2 (x1 - (2 : ℝ) • f' x1) x2 ∧
        IsProxWithin h univ (Real.sqrt 2) (x2 - Real.sqrt 2 • f' x2) x3 ∧
        IsProxWithin h univ (2 + Real.sqrt 2) (x3 - (2 + Real.sqrt 2) • f' x3) x4 ∧
        IsProxWithin h univ (Real.sqrt 2) (x4 - Real.sqrt 2 • f' x4) x5 ∧
        IsProxWithin h univ 2 (x5 - (2 : ℝ) • f' x5) x6 ∧
        IsProxWithin h univ (Real.sqrt 2) (x6 - Real.sqrt 2 • f' x6) x7 ∧
        ‖x0 - xs‖ = R ∧
        f x7 + h x7 - (f xs + h xs) = (5 * Real.sqrt 2 - 6) / 56 * R ^ 2) :=
  ⟨fun _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ hconv hf hL hh hmin hp1 hp2 hp3 hp4 hp5 hp6 hp7 =>
      silver7_rate_prox hconv hf hL hh hmin.1 hp1 hp2 hp3 hp4 hp5 hp6 hp7,
    fun _ hR => silver7_lower_instance hR⟩

/-! ### General smoothness constant `L > 0` -/

section GeneralL

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
variable {f h : E → ℝ} {f' : E → E} {D : Set E} {L : ℝ} {x0 x1 x2 x3 x4 x5 x6 x7 xs : E}

/-- **7-step silver, upper bound for general `L > 0`, arbitrary comparison point `xs ∈ D`.**
Stepsizes `(√2, 2, √2, 2 + √2, √2, 2, √2) / L`. -/
theorem silver7_rate_prox_general_L (hLpos : 0 < L)
    (hconv : ConvexOn ℝ univ f) (hf : ∀ x, HasGradAt f (f' x) x) (hL : GradLipschitz f' L)
    (hh : ConvexOn ℝ D h) (hxs : xs ∈ D)
    (hp1 : IsProxWithin h D (Real.sqrt 2 / L) (x0 - (Real.sqrt 2 / L) • f' x0) x1)
    (hp2 : IsProxWithin h D (2 / L) (x1 - (2 / L) • f' x1) x2)
    (hp3 : IsProxWithin h D (Real.sqrt 2 / L) (x2 - (Real.sqrt 2 / L) • f' x2) x3)
    (hp4 : IsProxWithin h D ((2 + Real.sqrt 2) / L) (x3 - ((2 + Real.sqrt 2) / L) • f' x3) x4)
    (hp5 : IsProxWithin h D (Real.sqrt 2 / L) (x4 - (Real.sqrt 2 / L) • f' x4) x5)
    (hp6 : IsProxWithin h D (2 / L) (x5 - (2 / L) • f' x5) x6)
    (hp7 : IsProxWithin h D (Real.sqrt 2 / L) (x6 - (Real.sqrt 2 / L) • f' x6) x7) :
    f x7 + h x7 - (f xs + h xs) ≤ L * ((5 * Real.sqrt 2 - 6) / 56) * ‖x0 - xs‖ ^ 2 := by
  have hLi : 0 < L⁻¹ := inv_pos.mpr hLpos
  have hr : 0 < Real.sqrt 2 := Real.sqrt_pos.mpr two_pos
  have h2r : (0 : ℝ) < 2 + Real.sqrt 2 := add_pos two_pos hr
  have hlip : GradLipschitz (fun z => L⁻¹ • f' z) 1 := by
    have := scale_gradLipschitz hLi hL
    rwa [inv_mul_cancel₀ hLpos.ne'] at this
  have key := silver7_rate_prox (scale_convexOn hLi hconv)
    (fun z => scale_hasGradAt L⁻¹ (hf z)) hlip (scale_convexOn hLi hh) hxs
    (scale_isProxWithin hLi hr (div_eq_mul_inv _ _).symm hp1)
    (scale_isProxWithin hLi two_pos (div_eq_mul_inv _ _).symm hp2)
    (scale_isProxWithin hLi hr (div_eq_mul_inv _ _).symm hp3)
    (scale_isProxWithin hLi h2r (div_eq_mul_inv _ _).symm hp4)
    (scale_isProxWithin hLi hr (div_eq_mul_inv _ _).symm hp5)
    (scale_isProxWithin hLi two_pos (div_eq_mul_inv _ _).symm hp6)
    (scale_isProxWithin hLi hr (div_eq_mul_inv _ _).symm hp7)
  have e : L⁻¹ * f x7 + L⁻¹ * h x7 - (L⁻¹ * f xs + L⁻¹ * h xs)
      = L⁻¹ * (f x7 + h x7 - (f xs + h xs)) := by ring
  rw [e, inv_mul_le_iff₀ hLpos] at key
  linarith

/-- **7-step silver, upper bound for general `L > 0`** (genuine prox, genuine minimiser). -/
theorem silver7_upper_bound_general_L (hLpos : 0 < L)
    (hconv : ConvexOn ℝ univ f) (hf : ∀ x, HasGradAt f (f' x) x) (hL : GradLipschitz f' L)
    (hh : ConvexOn ℝ D h) (hmin : IsMinimizerWithin f h D xs)
    (hp1 : IsProxWithin h D (Real.sqrt 2 / L) (x0 - (Real.sqrt 2 / L) • f' x0) x1)
    (hp2 : IsProxWithin h D (2 / L) (x1 - (2 / L) • f' x1) x2)
    (hp3 : IsProxWithin h D (Real.sqrt 2 / L) (x2 - (Real.sqrt 2 / L) • f' x2) x3)
    (hp4 : IsProxWithin h D ((2 + Real.sqrt 2) / L) (x3 - ((2 + Real.sqrt 2) / L) • f' x3) x4)
    (hp5 : IsProxWithin h D (Real.sqrt 2 / L) (x4 - (Real.sqrt 2 / L) • f' x4) x5)
    (hp6 : IsProxWithin h D (2 / L) (x5 - (2 / L) • f' x5) x6)
    (hp7 : IsProxWithin h D (Real.sqrt 2 / L) (x6 - (Real.sqrt 2 / L) • f' x6) x7) :
    f x7 + h x7 - (f xs + h xs) ≤ L * ((5 * Real.sqrt 2 - 6) / 56) * ‖x0 - xs‖ ^ 2 :=
  silver7_rate_prox_general_L hLpos hconv hf hL hh hmin.1 hp1 hp2 hp3 hp4 hp5 hp6 hp7

end GeneralL

/-- The hypotheses of the 7-step silver theorem on the real line for a general `L`
(finite-valued `h`), bundled: seven proximal gradient steps with stepsizes
`(√2, 2, √2, 2 + √2, √2, 2, √2) / L`. -/
structure Silver7InstanceL (L : ℝ) (f h f' : ℝ → ℝ) (x0 x1 x2 x3 x4 x5 x6 x7 xs : ℝ) :
    Prop where
  f_convex : ConvexOn ℝ univ f
  f_grad : ∀ x, HasGradAt f (f' x) x
  f_lip : GradLipschitz f' L
  h_convex : ConvexOn ℝ univ h
  minimizer : IsMinimizerWithin f h univ xs
  prox1 : IsProxWithin h univ (Real.sqrt 2 / L) (x0 - (Real.sqrt 2 / L) • f' x0) x1
  prox2 : IsProxWithin h univ (2 / L) (x1 - (2 / L) • f' x1) x2
  prox3 : IsProxWithin h univ (Real.sqrt 2 / L) (x2 - (Real.sqrt 2 / L) • f' x2) x3
  prox4 : IsProxWithin h univ ((2 + Real.sqrt 2) / L) (x3 - ((2 + Real.sqrt 2) / L) • f' x3) x4
  prox5 : IsProxWithin h univ (Real.sqrt 2 / L) (x4 - (Real.sqrt 2 / L) • f' x4) x5
  prox6 : IsProxWithin h univ (2 / L) (x5 - (2 / L) • f' x5) x6
  prox7 : IsProxWithin h univ (Real.sqrt 2 / L) (x6 - (Real.sqrt 2 / L) • f' x6) x7

/-- **7-step silver, attainment for general `L > 0`**: for every `R > 0` there is a
one-dimensional `L`-instance with `‖x₀ - x_*‖ = R` and
`F(x₇) - F(x_*) = L (5√2 - 6)/56 · R²`. -/
theorem silver7_lower_instance_general_L {L R : ℝ} (hL : 0 < L) (hR : 0 < R) :
    ∃ (f h f' : ℝ → ℝ) (x0 x1 x2 x3 x4 x5 x6 x7 xs : ℝ),
      Silver7InstanceL L f h f' x0 x1 x2 x3 x4 x5 x6 x7 xs ∧
      ‖x0 - xs‖ = R ∧
      f x7 + h x7 - (f xs + h xs) = L * ((5 * Real.sqrt 2 - 6) / 56) * R ^ 2 := by
  obtain ⟨f, h, f', x0, x1, x2, x3, x4, x5, x6, x7, xs, c1, c2, c3, c4, c5, p1, p2, p3, p4,
      p5, p6, p7, hn, hg⟩ := silver7_lower_instance hR
  have hr : 0 < Real.sqrt 2 := Real.sqrt_pos.mpr two_pos
  have h2r : (0 : ℝ) < 2 + Real.sqrt 2 := add_pos two_pos hr
  refine ⟨fun z => L * f z, fun z => L * h z, fun z => L • f' z, x0, x1, x2, x3, x4, x5, x6,
    x7, xs,
    ⟨scale_convexOn hL c1, fun x => scale_hasGradAt L (c2 x), ?_, scale_convexOn hL c4,
      scale_isMinimizerWithin hL c5,
      scale_isProxWithin hL (div_pos hr hL) (div_mul_cancel₀ _ hL.ne') p1,
      scale_isProxWithin hL (div_pos two_pos hL) (div_mul_cancel₀ _ hL.ne') p2,
      scale_isProxWithin hL (div_pos hr hL) (div_mul_cancel₀ _ hL.ne') p3,
      scale_isProxWithin hL (div_pos h2r hL) (div_mul_cancel₀ _ hL.ne') p4,
      scale_isProxWithin hL (div_pos hr hL) (div_mul_cancel₀ _ hL.ne') p5,
      scale_isProxWithin hL (div_pos two_pos hL) (div_mul_cancel₀ _ hL.ne') p6,
      scale_isProxWithin hL (div_pos hr hL) (div_mul_cancel₀ _ hL.ne') p7⟩, hn, ?_⟩
  · have := scale_gradLipschitz hL c3
    rwa [mul_one] at this
  · show L * f x7 + L * h x7 - (L * f xs + L * h xs)
      = L * ((5 * Real.sqrt 2 - 6) / 56) * R ^ 2
    rw [mul_assoc, ← hg]
    ring

/-- The set of seven-step silver gaps over all one-dimensional finite-valued `L`-instances
with `‖x₀ - x_*‖ = R`. -/
def silver7GapSetL (L R : ℝ) : Set ℝ :=
  {v | ∃ (f h f' : ℝ → ℝ) (x0 x1 x2 x3 x4 x5 x6 x7 xs : ℝ),
    Silver7InstanceL L f h f' x0 x1 x2 x3 x4 x5 x6 x7 xs ∧
    ‖x0 - xs‖ = R ∧ f x7 + h x7 - (f xs + h xs) = v}

/-- **7-step silver, exact value for general `L > 0` (real line).**  Over one-dimensional
instances the worst-case gap after the seven silver steps is exactly
`L (5√2 - 6)/56 · R²`.  (The upper bound holds in every real inner product space:
`silver7_upper_bound_general_L`.) -/
theorem silver7_exact_general_L {L R : ℝ} (hL : 0 < L) (hR : 0 < R) :
    IsGreatest (silver7GapSetL L R) (L * ((5 * Real.sqrt 2 - 6) / 56) * R ^ 2) := by
  refine ⟨silver7_lower_instance_general_L hL hR, ?_⟩
  rintro v ⟨f, h, f', x0, x1, x2, x3, x4, x5, x6, x7, xs, I, hn, rfl⟩
  have := silver7_upper_bound_general_L hL I.f_convex I.f_grad I.f_lip I.h_convex
    I.minimizer I.prox1 I.prox2 I.prox3 I.prox4 I.prox5 I.prox6 I.prox7
  rwa [hn] at this

/-- The constant of the 7-step silver bound cannot be improved, general `L`: any `c` valid
for all one-dimensional `L`-instances satisfies `L (5√2 - 6)/56 ≤ c`. -/
theorem silver7_constant_optimal_general_L {L : ℝ} (hL : 0 < L) (c : ℝ)
    (hc : ∀ (f h f' : ℝ → ℝ) (x0 x1 x2 x3 x4 x5 x6 x7 xs : ℝ),
      Silver7InstanceL L f h f' x0 x1 x2 x3 x4 x5 x6 x7 xs →
      f x7 + h x7 - (f xs + h xs) ≤ c * ‖x0 - xs‖ ^ 2) :
    L * ((5 * Real.sqrt 2 - 6) / 56) ≤ c := by
  obtain ⟨f, h, f', x0, x1, x2, x3, x4, x5, x6, x7, xs, I, hn, hg⟩ :=
    silver7_lower_instance_general_L hL one_pos
  have := hc f h f' x0 x1 x2 x3 x4 x5 x6 x7 xs I
  rw [hg, hn] at this
  linarith

end ProxExactRates
