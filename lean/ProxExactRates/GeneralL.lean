import ProxExactRates.OneDim
import ProxExactRates.Silver3Lower

/-!
# General smoothness constant `L > 0`

Everything in the other files is stated for `L = 1`.  Here the rescaling to a general
smoothness constant is formalised: `(f, h) ↦ (c f, c h)` with `c > 0` turns an
instance with constant `L` and stepsize `α` into one with constant `c L` and stepsize `α / c`,
with the same iterates and the gap multiplied by `c`.

Main results:

* scaling lemmas `scale_convexOn`, `scale_hasGradAt`, `scale_gradLipschitz`,
  `scale_isMinimizerWithin`, `scale_isProxWithin`;
* `OneStepInstanceL`, `gapSetL`           : instances and gap set for a general `L`;
* `W_attained_general_L`, `one_step_exact_general_L` :
  the one-step worst case is exactly `L * W (α L) * R²` (orthonormal pair available);
* `one_step_le_W₁_general_L`, `one_step_exact_real_general_L` :
  on the real line it is exactly `L * W₁ (α L) * R²`;
* `silver3_rate_prox_general_L`, `silver3_upper_bound_general_L` :
  three silver steps `(√2/L, 2/L, √2/L)`: `F x₃ - F x_* ≤ L (√2-1)/8 ‖x₀ - x_*‖²`;
* `silver3_lower_instance_general_L`, `silver3_exact_general_L` : attainment and `IsGreatest`.
-/

open InnerProductSpace Set
open scoped RealInnerProductSpace

namespace ProxExactRates

section Scaling

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

theorem scale_convexOn {D : Set E} {h : E → ℝ} {c : ℝ} (hc : 0 < c) (hh : ConvexOn ℝ D h) :
    ConvexOn ℝ D (fun z => c * h z) := by
  simpa [smul_eq_mul] using hh.smul hc.le

theorem scale_hasGradAt {f : E → ℝ} {g x : E} (c : ℝ) (hf : HasGradAt f g x) :
    HasGradAt (fun z => c * f z) (c • g) x := by
  unfold HasGradAt at hf ⊢
  convert hf.const_mul c using 1
  ext v
  simp

theorem scale_gradLipschitz {f' : E → E} {L c : ℝ} (hc : 0 < c) (hL : GradLipschitz f' L) :
    GradLipschitz (fun z => c • f' z) (c * L) := by
  intro a b
  change ‖c • f' a - c • f' b‖ ≤ c * L * ‖a - b‖
  rw [← smul_sub, norm_smul, Real.norm_eq_abs, abs_of_pos hc, mul_assoc]
  exact mul_le_mul_of_nonneg_left (hL a b) hc.le

omit [NormedAddCommGroup E] [InnerProductSpace ℝ E] in
theorem scale_isMinimizerWithin {f h : E → ℝ} {D : Set E} {xs : E} {c : ℝ} (hc : 0 < c)
    (hmin : IsMinimizerWithin f h D xs) :
    IsMinimizerWithin (fun z => c * f z) (fun z => c * h z) D xs := by
  refine ⟨hmin.1, fun y hy => ?_⟩
  have := mul_le_mul_of_nonneg_left (hmin.2 y hy) hc.le
  change c * f xs + c * h xs ≤ c * f y + c * h y
  linarith

/-- The prox step is invariant under the rescaling: if `β c = α`, then
`prox_{α h}(x - α ∇f(x)) = prox_{β (c h)}(x - β ∇(c f)(x))`. -/
theorem scale_isProxWithin {h : E → ℝ} {f' : E → E} {D : Set E} {α β c : ℝ} {x p : E}
    (hc : 0 < c) (hβ : 0 < β) (hβc : β * c = α)
    (hp : IsProxWithin h D α (x - α • f' x) p) :
    IsProxWithin (fun z => c * h z) D β (x - β • (c • f' x)) p := by
  subst hβc
  have ez : x - β • (c • f' x) = x - (β * c) • f' x := by rw [smul_smul]
  refine ⟨hp.1, fun y hy => ?_⟩
  change c * h p + 1 / (2 * β) * ‖p - (x - β • (c • f' x))‖ ^ 2
    ≤ c * h y + 1 / (2 * β) * ‖y - (x - β • (c • f' x))‖ ^ 2
  rw [ez]
  have := mul_le_mul_of_nonneg_left (hp.2 y hy) hc.le
  have e1 : ∀ t : ℝ, 1 / (2 * β) * t = c * (1 / (2 * (β * c)) * t) := by
    intro t
    field_simp
  rw [e1, e1]
  linarith

/-! ### One step, general `L` -/

/-- The hypotheses of the one-step theorem for a general smoothness constant `L` and a
finite-valued `h` (`D = univ`), bundled.  `OneStepInstanceL 1` is `OneStepInstance`. -/
structure OneStepInstanceL (L α : ℝ) (f h : E → ℝ) (f' : E → E) (x0 x1 xs : E) : Prop where
  f_convex : ConvexOn ℝ univ f
  f_grad : ∀ x, HasGradAt f (f' x) x
  f_lip : GradLipschitz f' L
  h_convex : ConvexOn ℝ univ h
  h_cont : Continuous h
  minimizer : IsMinimizerWithin f h univ xs
  prox : IsProxWithin h univ α (x0 - α • f' x0) x1

theorem oneStepInstanceL_one_iff {α : ℝ} {f h : E → ℝ} {f' : E → E} {x0 x1 xs : E} :
    OneStepInstanceL 1 α f h f' x0 x1 xs ↔ OneStepInstance α f h f' x0 x1 xs :=
  ⟨fun I => ⟨I.f_convex, I.f_grad, I.f_lip, I.h_convex, I.h_cont, I.minimizer, I.prox⟩,
   fun I => ⟨I.f_convex, I.f_grad, I.f_lip, I.h_convex, I.h_cont, I.minimizer, I.prox⟩⟩

/-- From `L = 1` to general `L` (second direction of the rescaling): an `L = 1`
instance with stepsize `α L` gives, after multiplying `f, h` by `L`, an `L`-instance with
stepsize `α` and the same points. -/
theorem OneStepInstance.scaleL {L α : ℝ} {f h : E → ℝ} {f' : E → E} {x0 x1 xs : E}
    (hL : 0 < L) (hα : 0 < α) (I : OneStepInstance (α * L) f h f' x0 x1 xs) :
    OneStepInstanceL L α (fun z => L * f z) (fun z => L * h z) (fun z => L • f' z) x0 x1 xs where
  f_convex := scale_convexOn hL I.f_convex
  f_grad := fun x => scale_hasGradAt L (I.f_grad x)
  f_lip := by
    have := scale_gradLipschitz hL I.f_lip
    rwa [mul_one] at this
  h_convex := scale_convexOn hL I.h_convex
  h_cont := continuous_const.mul I.h_cont
  minimizer := scale_isMinimizerWithin hL I.minimizer
  prox := scale_isProxWithin hL hα rfl I.prox

/-- Upper bound for a bundled `L`-instance: `F x₁ - F x_* ≤ L W(α L) ‖x₀ - x_*‖²`. -/
theorem OneStepInstanceL.gap_le {L α : ℝ} {f h : E → ℝ} {f' : E → E} {x0 x1 xs : E}
    (hL : 0 < L) (hα : 0 < α) (I : OneStepInstanceL L α f h f' x0 x1 xs) :
    f x1 + h x1 - (f xs + h xs) ≤ L * W (α * L) * ‖x0 - xs‖ ^ 2 :=
  one_step_le_W_general_L hL hα I.f_convex I.f_grad I.f_lip I.h_convex I.minimizer I.prox

/-- The set of one-step gaps over all finite-valued instances on `E` with smoothness constant
`L`, stepsize `α` and `‖x₀ - x_*‖ = R`. -/
def gapSetL (E : Type*) [NormedAddCommGroup E] [InnerProductSpace ℝ E] (L α R : ℝ) : Set ℝ :=
  {v | ∃ (f h : E → ℝ) (f' : E → E) (x0 x1 xs : E), OneStepInstanceL L α f h f' x0 x1 xs ∧
    ‖x0 - xs‖ = R ∧ f x1 + h x1 - (f xs + h xs) = v}

theorem gapSetL_one (α R : ℝ) : gapSetL E 1 α R = gapSet E α R := by
  ext v
  simp only [gapSetL, gapSet, mem_ofPred_eq, oneStepInstanceL_one_iff]

/-- **One-step theorem (ii), general `L`**: the value `L * W (α L) * R²` is attained. -/
theorem W_attained_general_L {e1 e2 : E} (he1 : ‖e1‖ = 1) (he2 : ‖e2‖ = 1)
    (h12 : ⟪e1, e2⟫ = 0) {L α R : ℝ} (hL : 0 < L) (hα : 0 < α) (hR : 0 < R) :
    L * W (α * L) * R ^ 2 ∈ gapSetL E L α R := by
  obtain ⟨f, h, f', x0, x1, xs, I, hn, hg⟩ := W_attained he1 he2 h12 (mul_pos hα hL) hR
  refine ⟨_, _, _, x0, x1, xs, I.scaleL hL hα, hn, ?_⟩
  change L * f x1 + L * h x1 - (L * f xs + L * h xs) = L * W (α * L) * R ^ 2
  rw [mul_assoc, ← hg]
  ring

/-- **One-step theorem, exact value for a general smoothness constant `L > 0`.**  In any real
inner product space containing an orthonormal pair, for every stepsize `α > 0` and `R > 0`, the
worst-case gap after one proximal gradient step is exactly `L * W (α L) * R²`. -/
theorem one_step_exact_general_L {e1 e2 : E} (he1 : ‖e1‖ = 1) (he2 : ‖e2‖ = 1)
    (h12 : ⟪e1, e2⟫ = 0) {L α R : ℝ} (hL : 0 < L) (hα : 0 < α) (hR : 0 < R) :
    IsGreatest (gapSetL E L α R) (L * W (α * L) * R ^ 2) := by
  refine ⟨W_attained_general_L he1 he2 h12 hL hα hR, ?_⟩
  rintro v ⟨f, h, f', x0, x1, xs, I, hn, rfl⟩
  have := I.gap_le hL hα
  rwa [hn] at this

end Scaling

/-- One-step theorem, exact value for general `L` on `ℝ²`. -/
theorem one_step_exact_general_L_euclid {L α R : ℝ} (hL : 0 < L) (hα : 0 < α) (hR : 0 < R) :
    IsGreatest (gapSetL (EuclideanSpace ℝ (Fin 2)) L α R) (L * W (α * L) * R ^ 2) :=
  one_step_exact_general_L (e1 := EuclideanSpace.single 0 1) (e2 := EuclideanSpace.single 1 1)
    (by simp) (by simp) (by simp [EuclideanSpace.inner_single_left]) hL hα hR

/-! ### One step on the real line, general `L` -/

/-- **Dimension-one proposition (a) for general `L > 0`**: on the real line
`F(p) - F(xs) ≤ L * W₁ (α L) * (x - xs)²`. -/
theorem one_step_le_W₁_general_L {f h f' : ℝ → ℝ} {D : Set ℝ} {L α x p xs : ℝ}
    (hLpos : 0 < L) (hα : 0 < α)
    (hconv : ConvexOn ℝ univ f) (hf : ∀ x, HasGradAt f (f' x) x) (hL : GradLipschitz f' L)
    (hh : ConvexOn ℝ D h) (hmin : IsMinimizerWithin f h D xs)
    (hp : IsProxWithin h D α (x - α • f' x) p) :
    f p + h p - (f xs + h xs) ≤ L * W₁ (α * L) * (x - xs) ^ 2 := by
  have hLi : 0 < L⁻¹ := inv_pos.mpr hLpos
  have hlip : GradLipschitz (fun z => L⁻¹ • f' z) 1 := by
    have := scale_gradLipschitz hLi hL
    rwa [inv_mul_cancel₀ hLpos.ne'] at this
  have key := one_step_le_W₁ (mul_pos hα hLpos) (scale_convexOn hLi hconv)
    (fun z => scale_hasGradAt L⁻¹ (hf z)) hlip (scale_convexOn hLi hh)
    (scale_isMinimizerWithin hLi hmin)
    (scale_isProxWithin hLi (mul_pos hα hLpos)
      (by rw [mul_assoc, mul_inv_cancel₀ hLpos.ne', mul_one]) hp)
  have e : L⁻¹ * f p + L⁻¹ * h p - (L⁻¹ * f xs + L⁻¹ * h xs)
      = L⁻¹ * (f p + h p - (f xs + h xs)) := by ring
  rw [e, inv_mul_le_iff₀ hLpos] at key
  linarith

/-- **Dimension-one proposition, exact value for general `L > 0`**: on the real line the
one-step worst case is exactly `L * W₁ (α L) * R²`. -/
theorem one_step_exact_real_general_L {L α R : ℝ} (hL : 0 < L) (hα : 0 < α) (hR : 0 < R) :
    IsGreatest (gapSetL ℝ L α R) (L * W₁ (α * L) * R ^ 2) := by
  constructor
  · obtain ⟨f, h, f', x0, x1, xs, I, hn, hg⟩ := W₁_attained_real (mul_pos hα hL) hR
    refine ⟨_, _, _, x0, x1, xs, I.scaleL hL hα, hn, ?_⟩
    change L * f x1 + L * h x1 - (L * f xs + L * h xs) = L * W₁ (α * L) * R ^ 2
    rw [mul_assoc, ← hg]
    ring
  · rintro v ⟨f, h, f', x0, x1, xs, I, hn, rfl⟩
    have := one_step_le_W₁_general_L hL hα I.f_convex I.f_grad I.f_lip I.h_convex
      I.minimizer I.prox
    rwa [← sq_abs (x0 - xs), ← Real.norm_eq_abs, hn] at this

/-! ### Three silver steps, general `L` -/

section Silver

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
variable {f h : E → ℝ} {f' : E → E} {D : Set E} {L : ℝ} {x0 x1 x2 x3 xs : E}

/-- **Three-step silver bound for general `L > 0`, arbitrary comparison point `xs ∈ D`.**
Stepsizes `(√2/L, 2/L, √2/L)`. -/
theorem silver3_rate_prox_general_L (hLpos : 0 < L)
    (hconv : ConvexOn ℝ univ f) (hf : ∀ x, HasGradAt f (f' x) x) (hL : GradLipschitz f' L)
    (hh : ConvexOn ℝ D h) (hxs : xs ∈ D)
    (hp1 : IsProxWithin h D (Real.sqrt 2 / L) (x0 - (Real.sqrt 2 / L) • f' x0) x1)
    (hp2 : IsProxWithin h D (2 / L) (x1 - (2 / L) • f' x1) x2)
    (hp3 : IsProxWithin h D (Real.sqrt 2 / L) (x2 - (Real.sqrt 2 / L) • f' x2) x3) :
    f x3 + h x3 - (f xs + h xs) ≤ L * ((Real.sqrt 2 - 1) / 8) * ‖x0 - xs‖ ^ 2 := by
  have hLi : 0 < L⁻¹ := inv_pos.mpr hLpos
  have hr : 0 < Real.sqrt 2 := Real.sqrt_pos.mpr two_pos
  have hlip : GradLipschitz (fun z => L⁻¹ • f' z) 1 := by
    have := scale_gradLipschitz hLi hL
    rwa [inv_mul_cancel₀ hLpos.ne'] at this
  have key := silver3_rate_prox (scale_convexOn hLi hconv)
    (fun z => scale_hasGradAt L⁻¹ (hf z)) hlip (scale_convexOn hLi hh) hxs
    (scale_isProxWithin hLi hr (div_eq_mul_inv _ _).symm hp1)
    (scale_isProxWithin hLi two_pos (div_eq_mul_inv _ _).symm hp2)
    (scale_isProxWithin hLi hr (div_eq_mul_inv _ _).symm hp3)
  have e : L⁻¹ * f x3 + L⁻¹ * h x3 - (L⁻¹ * f xs + L⁻¹ * h xs)
      = L⁻¹ * (f x3 + h x3 - (f xs + h xs)) := by ring
  rw [e, inv_mul_le_iff₀ hLpos] at key
  linarith

/-- **Three-step silver bound for general `L > 0`** (genuine prox, genuine minimiser):
with stepsizes `(√2/L, 2/L, √2/L)`, `F(x₃) - F(x_*) ≤ L (√2 - 1)/8 · ‖x₀ - x_*‖²`. -/
theorem silver3_upper_bound_general_L (hLpos : 0 < L)
    (hconv : ConvexOn ℝ univ f) (hf : ∀ x, HasGradAt f (f' x) x) (hL : GradLipschitz f' L)
    (hh : ConvexOn ℝ D h) (hmin : IsMinimizerWithin f h D xs)
    (hp1 : IsProxWithin h D (Real.sqrt 2 / L) (x0 - (Real.sqrt 2 / L) • f' x0) x1)
    (hp2 : IsProxWithin h D (2 / L) (x1 - (2 / L) • f' x1) x2)
    (hp3 : IsProxWithin h D (Real.sqrt 2 / L) (x2 - (Real.sqrt 2 / L) • f' x2) x3) :
    f x3 + h x3 - (f xs + h xs) ≤ L * ((Real.sqrt 2 - 1) / 8) * ‖x0 - xs‖ ^ 2 :=
  silver3_rate_prox_general_L hLpos hconv hf hL hh hmin.1 hp1 hp2 hp3

end Silver

/-- The hypotheses of the three-step silver bound on the real line for a general `L`
(finite-valued `h`), bundled: three proximal gradient steps with stepsizes `(√2/L, 2/L, √2/L)`. -/
structure Silver3InstanceL (L : ℝ) (f h f' : ℝ → ℝ) (x0 x1 x2 x3 xs : ℝ) : Prop where
  f_convex : ConvexOn ℝ univ f
  f_grad : ∀ x, HasGradAt f (f' x) x
  f_lip : GradLipschitz f' L
  h_convex : ConvexOn ℝ univ h
  minimizer : IsMinimizerWithin f h univ xs
  prox1 : IsProxWithin h univ (Real.sqrt 2 / L) (x0 - (Real.sqrt 2 / L) • f' x0) x1
  prox2 : IsProxWithin h univ (2 / L) (x1 - (2 / L) • f' x1) x2
  prox3 : IsProxWithin h univ (Real.sqrt 2 / L) (x2 - (Real.sqrt 2 / L) • f' x2) x3

/-- **Three-step silver schedule, attainment for general `L > 0`**: for every `R > 0` there is a
one-dimensional `L`-instance with `‖x₀ - x_*‖ = R` and
`F(x₃) - F(x_*) = L (√2 - 1)/8 · R²`. -/
theorem silver3_lower_instance_general_L {L R : ℝ} (hL : 0 < L) (hR : 0 < R) :
    ∃ (f h f' : ℝ → ℝ) (x0 x1 x2 x3 xs : ℝ), Silver3InstanceL L f h f' x0 x1 x2 x3 xs ∧
      ‖x0 - xs‖ = R ∧
      f x3 + h x3 - (f xs + h xs) = L * ((Real.sqrt 2 - 1) / 8) * R ^ 2 := by
  obtain ⟨f, h, f', x0, x1, x2, x3, xs, c1, c2, c3, c4, c5, p1, p2, p3, hn, hg⟩ :=
    silver3_lower_instance hR
  have hr : 0 < Real.sqrt 2 := Real.sqrt_pos.mpr two_pos
  refine ⟨fun z => L * f z, fun z => L * h z, fun z => L • f' z, x0, x1, x2, x3, xs,
    ⟨scale_convexOn hL c1, fun x => scale_hasGradAt L (c2 x), ?_, scale_convexOn hL c4,
      scale_isMinimizerWithin hL c5,
      scale_isProxWithin hL (div_pos hr hL) (div_mul_cancel₀ _ hL.ne') p1,
      scale_isProxWithin hL (div_pos two_pos hL) (div_mul_cancel₀ _ hL.ne') p2,
      scale_isProxWithin hL (div_pos hr hL) (div_mul_cancel₀ _ hL.ne') p3⟩, hn, ?_⟩
  · have := scale_gradLipschitz hL c3
    rwa [mul_one] at this
  · show L * f x3 + L * h x3 - (L * f xs + L * h xs) = L * ((Real.sqrt 2 - 1) / 8) * R ^ 2
    rw [mul_assoc, ← hg]
    ring

/-- The set of three-step silver gaps over all one-dimensional finite-valued `L`-instances
with `‖x₀ - x_*‖ = R`. -/
def silver3GapSetL (L R : ℝ) : Set ℝ :=
  {v | ∃ (f h f' : ℝ → ℝ) (x0 x1 x2 x3 xs : ℝ), Silver3InstanceL L f h f' x0 x1 x2 x3 xs ∧
    ‖x0 - xs‖ = R ∧ f x3 + h x3 - (f xs + h xs) = v}

/-- **Three-step silver schedule, exact value for general `L > 0` (real line).**  Over
one-dimensional instances the worst-case gap after the three silver steps
`(√2/L, 2/L, √2/L)` is exactly `L (√2 - 1)/8 · R²`.  (The upper bound holds in every real inner
product space: `silver3_upper_bound_general_L`.) -/
theorem silver3_exact_general_L {L R : ℝ} (hL : 0 < L) (hR : 0 < R) :
    IsGreatest (silver3GapSetL L R) (L * ((Real.sqrt 2 - 1) / 8) * R ^ 2) := by
  refine ⟨silver3_lower_instance_general_L hL hR, ?_⟩
  rintro v ⟨f, h, f', x0, x1, x2, x3, xs, I, hn, rfl⟩
  have := silver3_upper_bound_general_L hL I.f_convex I.f_grad I.f_lip I.h_convex
    I.minimizer I.prox1 I.prox2 I.prox3
  rwa [hn] at this

/-- The constant of the three-step silver bound cannot be improved, general `L`: any `c` valid
for all one-dimensional `L`-instances satisfies `L (√2 - 1)/8 ≤ c`. -/
theorem silver3_constant_optimal_general_L {L : ℝ} (hL : 0 < L) (c : ℝ)
    (hc : ∀ (f h f' : ℝ → ℝ) (x0 x1 x2 x3 xs : ℝ), Silver3InstanceL L f h f' x0 x1 x2 x3 xs →
      f x3 + h x3 - (f xs + h xs) ≤ c * ‖x0 - xs‖ ^ 2) :
    L * ((Real.sqrt 2 - 1) / 8) ≤ c := by
  obtain ⟨f, h, f', x0, x1, x2, x3, xs, I, hn, hg⟩ := silver3_lower_instance_general_L hL one_pos
  have := hc f h f' x0 x1 x2 x3 xs I
  rw [hg, hn] at this
  linarith

end ProxExactRates
