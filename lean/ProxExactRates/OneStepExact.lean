import ProxExactRates.OneStepLower

/-!
# The one-step theorem: the exact worst case of one proximal gradient step (`L = 1`)

`W α` is the three-piece function

* `1 / (4α)`            for `α ≤ 3/2`,
* `1 / (8α(2-α))`       for `3/2 ≤ α ≤ 1 + 1/√2`,
* `(α-1)² / 2`          for `1 + 1/√2 ≤ α`.

Main results ((i) and (ii) are the two parts of the theorem as stated in the paper):

* `one_step_le_W`            : (i) upper bound `F x₁ - F x_* ≤ W α * ‖x₀ - x_*‖²` (any domain `D`).
* `W_attained`, `W_attained_real`, `W_attained_euclid` : (ii) equality is attained.
* `one_step_exact`           : (i)+(ii) as `IsGreatest` over all finite-valued instances with
                               `‖x₀ - x_*‖ = R`, in any space containing an orthonormal pair.
* `W_continuousOn`, `W_continuousAt_three_halves`, `W_branches_agree` : continuity of `W`.
* `W_three_halves`, `W_min`, `W_lt_of_ne` : best stepsize, `α = 3/2` is the unique minimiser of `W`.
* `one_step_le_W_general_L`  : upper bound for general `L > 0`: `L * W (α L) * ‖x₀ - x_*‖²`.
-/

open InnerProductSpace Set
open scoped RealInnerProductSpace

namespace ProxExactRates

/-- The exact one-step worst-case constant of the one-step theorem (for `L = 1`). -/
noncomputable def W (α : ℝ) : ℝ :=
  if α ≤ 3 / 2 then 1 / (4 * α)
  else if α ≤ 1 + 1 / Real.sqrt 2 then 1 / (8 * α * (2 - α))
  else (α - 1) ^ 2 / 2

/-! ### Elementary facts about the breakpoint `1 + 1/√2` and about `W` -/

private theorem inv_sqrt_two_sq : (1 / Real.sqrt 2) ^ 2 = 1 / 2 := by
  rw [div_pow, Real.sq_sqrt two_pos.le]; norm_num

private theorem inv_sqrt_two_pos : 0 < 1 / Real.sqrt 2 := by
  have : (0 : ℝ) < Real.sqrt 2 := Real.sqrt_pos.mpr two_pos
  positivity

theorem three_halves_lt_break : (3 / 2 : ℝ) < 1 + 1 / Real.sqrt 2 := by
  have h1 := inv_sqrt_two_sq
  have h2 := inv_sqrt_two_pos
  nlinarith

theorem break_lt_two : 1 + 1 / Real.sqrt 2 < 2 := by
  have h1 := inv_sqrt_two_sq
  have h2 := inv_sqrt_two_pos
  nlinarith

/-- The second and third pieces agree at `1 + 1/√2` (common value `1/4`). -/
theorem W_branches_agree :
    1 / (8 * (1 + 1 / Real.sqrt 2) * (2 - (1 + 1 / Real.sqrt 2))) = (1 : ℝ) / 4 ∧
    ((1 + 1 / Real.sqrt 2) - 1) ^ 2 / 2 = (1 : ℝ) / 4 := by
  have h1 := inv_sqrt_two_sq
  constructor
  · have : 8 * (1 + 1 / Real.sqrt 2) * (2 - (1 + 1 / Real.sqrt 2)) = 4 := by nlinarith
    rw [this]
  · rw [add_sub_cancel_left, h1]; norm_num

theorem W_short {α : ℝ} (h : α ≤ 3 / 2) : W α = 1 / (4 * α) := ite_eq_left h

theorem W_mid {α : ℝ} (h1 : 3 / 2 ≤ α) (h2 : α ≤ 1 + 1 / Real.sqrt 2) :
    W α = 1 / (8 * α * (2 - α)) := by
  rcases h1.eq_or_lt with h | h
  · rw [W_short h.ge, ← h]; norm_num
  · unfold W
    rw [ite_eq_right (not_le.mpr h), ite_eq_left h2]

theorem W_long {α : ℝ} (h : 1 + 1 / Real.sqrt 2 ≤ α) : W α = (α - 1) ^ 2 / 2 := by
  rcases h.eq_or_lt with h' | h'
  · rw [W_mid (h'.symm ▸ three_halves_lt_break.le) h'.ge, ← h', W_branches_agree.1,
      W_branches_agree.2]
  · unfold W
    rw [ite_eq_right (not_le.mpr (three_halves_lt_break.trans h')), ite_eq_right (not_le.mpr h')]

/-- `W (3/2) = 1/6`. -/
theorem W_three_halves : W (3 / 2) = 1 / 6 := by
  rw [W_short le_rfl]; norm_num

/-- `W (1 + 1/√2) = 1/4`. -/
theorem W_break : W (1 + 1 / Real.sqrt 2) = 1 / 4 := by
  rw [W_long le_rfl, W_branches_agree.2]

theorem W_pos {α : ℝ} (hα : 0 < α) : 0 < W α := by
  rcases le_total α (3 / 2) with h | h
  · rw [W_short h]; positivity
  · rcases le_total α (1 + 1 / Real.sqrt 2) with h' | h'
    · rw [W_mid h h']
      have : 0 < 2 - α := by linarith [break_lt_two]
      positivity
    · rw [W_long h']
      have : 0 < α - 1 := by linarith
      positivity

/-- Best stepsize: `α = 3/2` strictly minimises `W` on `(0, ∞)`. -/
theorem W_lt_of_ne {α : ℝ} (hα : 0 < α) (hne : α ≠ 3 / 2) : W (3 / 2) < W α := by
  rw [W_three_halves]
  rcases lt_or_gt_of_ne hne with h | h
  · rw [W_short h.le, lt_div_iff₀ (by positivity)]
    linarith
  · rcases le_total α (1 + 1 / Real.sqrt 2) with h' | h'
    · rw [W_mid h.le h']
      have h2 : 0 < 2 - α := by linarith [break_lt_two]
      rw [lt_div_iff₀ (by positivity)]
      nlinarith
    · rw [W_long h']
      have h1 := inv_sqrt_two_sq
      have h2 := inv_sqrt_two_pos
      have h3 : (1 / Real.sqrt 2) ^ 2 ≤ (α - 1) ^ 2 :=
        pow_le_pow_left₀ h2.le (by linarith) 2
      linarith

/-- Best stepsize: `W (3/2) ≤ W α` for every `α > 0` (in particular on `(0,2)`). -/
theorem W_min {α : ℝ} (hα : 0 < α) : W (3 / 2) ≤ W α := by
  rcases eq_or_ne α (3 / 2) with h | h
  · rw [h]
  · exact (W_lt_of_ne hα h).le

/-- Best stepsize, restricted to `(0, 2)`, together with the value `W (3/2) = 1/6`. -/
theorem W_min_on_Ioo : ∀ α ∈ Ioo (0 : ℝ) 2, W (3 / 2) ≤ W α ∧ W (3 / 2) = 1 / 6 :=
  fun _ hα => ⟨W_min hα.1, W_three_halves⟩

/-- `W` is continuous on `(0, 2)`. -/
theorem W_continuousOn : ContinuousOn W (Ioo 0 2) := by
  rw [continuousOn_iff_continuous_domRestrict]
  have hW : (Ioo (0 : ℝ) 2).domRestrict W = fun x : Ioo (0 : ℝ) 2 =>
      if (x : ℝ) ≤ 3 / 2 then 1 / (4 * (x : ℝ))
      else if (x : ℝ) ≤ 1 + 1 / Real.sqrt 2 then 1 / (8 * (x : ℝ) * (2 - (x : ℝ)))
      else ((x : ℝ) - 1) ^ 2 / 2 := rfl
  rw [hW]
  have d1 : Continuous fun x : Ioo (0 : ℝ) 2 => 4 * (x : ℝ) := by fun_prop
  have d2 : Continuous fun x : Ioo (0 : ℝ) 2 => 8 * (x : ℝ) * (2 - (x : ℝ)) := by fun_prop
  have n1 : ∀ x : Ioo (0 : ℝ) 2, 4 * (x : ℝ) ≠ 0 := fun x => by
    have := x.2.1
    positivity
  have n2 : ∀ x : Ioo (0 : ℝ) 2, 8 * (x : ℝ) * (2 - (x : ℝ)) ≠ 0 := fun x => by
    have h1 := x.2.1
    have h2 : 0 < 2 - (x : ℝ) := by linarith [x.2.2]
    positivity
  have c1 : Continuous fun x : Ioo (0 : ℝ) 2 => 1 / (4 * (x : ℝ)) :=
    continuous_const.div d1 n1
  have c2 : Continuous fun x : Ioo (0 : ℝ) 2 => 1 / (8 * (x : ℝ) * (2 - (x : ℝ))) :=
    continuous_const.div d2 n2
  have c3 : Continuous fun x : Ioo (0 : ℝ) 2 => ((x : ℝ) - 1) ^ 2 / 2 := by fun_prop
  refine Continuous.if_le c1 (Continuous.if_le c2 c3 (by fun_prop) continuous_const ?_)
    (by fun_prop) continuous_const ?_
  · intro x hx
    rw [hx, W_branches_agree.1, W_branches_agree.2]
  · intro x hx
    rw [ite_eq_left (hx ▸ three_halves_lt_break.le), hx]
    norm_num

/-- `W` is continuous at `3/2`. -/
theorem W_continuousAt_three_halves : ContinuousAt W (3 / 2) :=
  W_continuousOn.continuousAt (Ioo_mem_nhds (by norm_num) (by norm_num))

/-- `W` is continuous at `1 + 1/√2`. -/
theorem W_continuousAt_break : ContinuousAt W (1 + 1 / Real.sqrt 2) :=
  W_continuousOn.continuousAt
    (Ioo_mem_nhds (by linarith [three_halves_lt_break]) break_lt_two)

section Upper

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
variable {f h : E → ℝ} {f' : E → E} {D : Set E} {α : ℝ} {x p xs : E}

/-- **One-step theorem (i), upper bound** (`L = 1`).  `f` convex with 1-Lipschitz gradient `f'`,
`h` convex on the convex domain `D`, `xs` a minimiser of `f + h` over `D`,
`p = prox_{αh}(x - α ∇f(x))`.  Then `F(p) - F(xs) ≤ W α * ‖x - xs‖²`.

Stated for every `α > 0`; for `α ≥ 2` the constant `W α = (α-1)²/2` is at least `1/2`. -/
theorem one_step_le_W (hα : 0 < α)
    (hconv : ConvexOn ℝ univ f) (hf : ∀ x, HasGradAt f (f' x) x) (hL : GradLipschitz f' 1)
    (hh : ConvexOn ℝ D h) (hmin : IsMinimizerWithin f h D xs)
    (hp : IsProxWithin h D α (x - α • f' x) p) :
    f p + h p - (f xs + h xs) ≤ W α * ‖x - xs‖ ^ 2 := by
  obtain ⟨b1, b2, b3⟩ := one_step_upper_bounds hα hconv hf hL hh hmin hp
  rcases le_total α (3 / 2) with h1 | h1
  · rw [W_short h1]
    calc f p + h p - (f xs + h xs) ≤ ‖x - xs‖ ^ 2 / (4 * α) := b1 h1
      _ = 1 / (4 * α) * ‖x - xs‖ ^ 2 := by ring
  · rcases le_total α (1 + 1 / Real.sqrt 2) with h2 | h2
    · rw [W_mid h1 h2]
      calc f p + h p - (f xs + h xs) ≤ ‖x - xs‖ ^ 2 / (8 * α * (2 - α)) :=
            b2 h1 (lt_of_le_of_lt h2 break_lt_two)
        _ = 1 / (8 * α * (2 - α)) * ‖x - xs‖ ^ 2 := by ring
    · rw [W_long h2]
      exact b3 h2

/-- The upper bound for a bundled finite-valued instance. -/
theorem OneStepInstance.gap_le {x0 x1 : E} (hα : 0 < α)
    (I : OneStepInstance α f h f' x0 x1 xs) :
    f x1 + h x1 - (f xs + h xs) ≤ W α * ‖x0 - xs‖ ^ 2 :=
  one_step_le_W hα I.f_convex I.f_grad I.f_lip I.h_convex I.minimizer I.prox

/-- **Upper bound for a general smoothness constant `L > 0`** (by rescaling `f, h` by `1/L`):
`F(p) - F(xs) ≤ L * W (α L) * ‖x - xs‖²`. -/
theorem one_step_le_W_general_L {L : ℝ} (hLpos : 0 < L) (hα : 0 < α)
    (hconv : ConvexOn ℝ univ f) (hf : ∀ x, HasGradAt f (f' x) x) (hL : GradLipschitz f' L)
    (hh : ConvexOn ℝ D h) (hmin : IsMinimizerWithin f h D xs)
    (hp : IsProxWithin h D α (x - α • f' x) p) :
    f p + h p - (f xs + h xs) ≤ L * W (α * L) * ‖x - xs‖ ^ 2 := by
  have hLi : 0 < L⁻¹ := inv_pos.mpr hLpos
  have hLne : L ≠ 0 := hLpos.ne'
  have key := one_step_le_W (f := fun z => L⁻¹ * f z) (h := fun z => L⁻¹ * h z)
    (f' := fun z => L⁻¹ • f' z) (D := D) (α := α * L) (x := x) (p := p) (xs := xs)
    (mul_pos hα hLpos) ?_ ?_ ?_ ?_ ?_ ?_
  · have e : L⁻¹ * f p + L⁻¹ * h p - (L⁻¹ * f xs + L⁻¹ * h xs)
        = L⁻¹ * (f p + h p - (f xs + h xs)) := by ring
    rw [e, inv_mul_le_iff₀ hLpos] at key
    linarith
  · simpa [smul_eq_mul] using hconv.smul hLi.le
  · intro z
    unfold HasGradAt
    convert (hf z).const_mul L⁻¹ using 1
    ext v
    simp
  · intro a b
    show ‖L⁻¹ • f' a - L⁻¹ • f' b‖ ≤ 1 * ‖a - b‖
    rw [← smul_sub, norm_smul, Real.norm_eq_abs, abs_of_pos hLi, one_mul,
      inv_mul_le_iff₀ hLpos]
    exact hL a b
  · simpa [smul_eq_mul] using hh.smul hLi.le
  · refine ⟨hmin.1, fun y hy => ?_⟩
    have := mul_le_mul_of_nonneg_left (hmin.2 y hy) hLi.le
    show L⁻¹ * f xs + L⁻¹ * h xs ≤ L⁻¹ * f y + L⁻¹ * h y
    linarith
  · have ez : x - (α * L) • L⁻¹ • f' x = x - α • f' x := by
      rw [smul_smul, mul_assoc, mul_inv_cancel₀ hLne, mul_one]
    refine ⟨hp.1, fun y hy => ?_⟩
    show L⁻¹ * h p + 1 / (2 * (α * L)) * ‖p - (x - (α * L) • L⁻¹ • f' x)‖ ^ 2
      ≤ L⁻¹ * h y + 1 / (2 * (α * L)) * ‖y - (x - (α * L) • L⁻¹ • f' x)‖ ^ 2
    rw [ez]
    have := mul_le_mul_of_nonneg_left (hp.2 y hy) hLi.le
    have e1 : ∀ t : ℝ, 1 / (2 * (α * L)) * t = L⁻¹ * (1 / (2 * α) * t) := by
      intro t; field_simp
    rw [e1, e1]
    linarith

end Upper

/-! ### (ii) Attainment -/

/-- **One-step theorem (ii) on the real line**: for `α ≤ 3/2` or `α ≥ 1 + 1/√2` the value
`W α * R²` is attained by a one-dimensional instance. -/
theorem W_attained_real {α R : ℝ} (hα : 0 < α) (hR : 0 < R)
    (hreg : α ≤ 3 / 2 ∨ 1 + 1 / Real.sqrt 2 ≤ α) :
    ∃ (f h f' : ℝ → ℝ) (x0 x1 xs : ℝ), OneStepInstance α f h f' x0 x1 xs ∧
      ‖x0 - xs‖ = R ∧ f x1 + h x1 - (f xs + h xs) = W α * R ^ 2 := by
  rcases hreg with h1 | h1
  · obtain ⟨I, hn, hg⟩ := lower_short_real hα hR
    exact ⟨_, _, _, _, _, _, I, hn, by rw [W_short h1]; exact hg⟩
  · obtain ⟨I, hn, hg⟩ := lower_long_real hα hR
    exact ⟨_, _, _, _, _, _, I, hn, by rw [W_long h1]; exact hg⟩

/-- **One-step theorem (ii)**: in any real inner product space containing an orthonormal pair
`e1, e2`, for every `α > 0` and `R > 0` the value `W α * R²` is attained by an instance with
finite-valued continuous `h` and `‖x₀ - x_*‖ = R`. -/
theorem W_attained {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {e1 e2 : E} (he1 : ‖e1‖ = 1) (he2 : ‖e2‖ = 1) (h12 : ⟪e1, e2⟫ = 0)
    {α R : ℝ} (hα : 0 < α) (hR : 0 < R) :
    ∃ (f h : E → ℝ) (f' : E → E) (x0 x1 xs : E), OneStepInstance α f h f' x0 x1 xs ∧
      ‖x0 - xs‖ = R ∧ f x1 + h x1 - (f xs + h xs) = W α * R ^ 2 := by
  rcases le_total α (3 / 2) with h1 | h1
  · obtain ⟨I, hn, hg⟩ := lower_short he1 hα hR
    exact ⟨_, _, _, _, _, _, I, hn, by rw [W_short h1]; exact hg⟩
  · rcases le_total α (1 + 1 / Real.sqrt 2) with h2 | h2
    · obtain ⟨s, x0, y, I, hn, hg⟩ := lower_mid he1 he2 h12 hα (mid_regime_poly h1 h2) hR
      exact ⟨_, _, _, _, _, _, I, hn, by rw [W_mid h1 h2]; exact hg⟩
    · obtain ⟨I, hn, hg⟩ := lower_long he1 hα hR
      exact ⟨_, _, _, _, _, _, I, hn, by rw [W_long h2]; exact hg⟩

/-- **One-step theorem (ii) on `ℝ²`** (`EuclideanSpace ℝ (Fin 2)`). -/
theorem W_attained_euclid {α R : ℝ} (hα : 0 < α) (hR : 0 < R) :
    ∃ (f h : EuclideanSpace ℝ (Fin 2) → ℝ)
      (f' : EuclideanSpace ℝ (Fin 2) → EuclideanSpace ℝ (Fin 2))
      (x0 x1 xs : EuclideanSpace ℝ (Fin 2)), OneStepInstance α f h f' x0 x1 xs ∧
      ‖x0 - xs‖ = R ∧ f x1 + h x1 - (f xs + h xs) = W α * R ^ 2 :=
  W_attained (e1 := EuclideanSpace.single 0 1) (e2 := EuclideanSpace.single 1 1)
    (by simp) (by simp) (by simp [EuclideanSpace.inner_single_left]) hα hR

/-! ### The exact value -/

/-- The set of one-step gaps `F(x₁) - F(x_*)` over all finite-valued instances on `E`
(with `L = 1`, stepsize `α`) with `‖x₀ - x_*‖ = R`. -/
def gapSet (E : Type*) [NormedAddCommGroup E] [InnerProductSpace ℝ E] (α R : ℝ) : Set ℝ :=
  {v | ∃ (f h : E → ℝ) (f' : E → E) (x0 x1 xs : E), OneStepInstance α f h f' x0 x1 xs ∧
    ‖x0 - xs‖ = R ∧ f x1 + h x1 - (f xs + h xs) = v}

/-- **One-step theorem, exact value.**  In any real inner product space containing an orthonormal
pair, for every `α > 0` and `R > 0`, the worst-case gap after one proximal gradient step is
exactly `W α * R²`, and it is attained. -/
theorem one_step_exact {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {e1 e2 : E} (he1 : ‖e1‖ = 1) (he2 : ‖e2‖ = 1) (h12 : ⟪e1, e2⟫ = 0)
    {α R : ℝ} (hα : 0 < α) (hR : 0 < R) :
    IsGreatest (gapSet E α R) (W α * R ^ 2) := by
  refine ⟨W_attained he1 he2 h12 hα hR, ?_⟩
  rintro v ⟨f, h, f', x0, x1, xs, I, hn, rfl⟩
  have := I.gap_le hα
  rwa [hn] at this

/-- One-step theorem, exact value on `ℝ²`. -/
theorem one_step_exact_euclid {α R : ℝ} (hα : 0 < α) (hR : 0 < R) :
    IsGreatest (gapSet (EuclideanSpace ℝ (Fin 2)) α R) (W α * R ^ 2) :=
  one_step_exact (e1 := EuclideanSpace.single 0 1) (e2 := EuclideanSpace.single 1 1)
    (by simp) (by simp) (by simp [EuclideanSpace.inner_single_left]) hα hR

/-- One-step theorem, exact value on the real line, outside the open middle regime. -/
theorem one_step_exact_real {α R : ℝ} (hα : 0 < α) (hR : 0 < R)
    (hreg : α ≤ 3 / 2 ∨ 1 + 1 / Real.sqrt 2 ≤ α) :
    IsGreatest (gapSet ℝ α R) (W α * R ^ 2) := by
  refine ⟨W_attained_real hα hR hreg, ?_⟩
  rintro v ⟨f, h, f', x0, x1, xs, I, hn, rfl⟩
  have := I.gap_le hα
  rwa [hn] at this

end ProxExactRates
