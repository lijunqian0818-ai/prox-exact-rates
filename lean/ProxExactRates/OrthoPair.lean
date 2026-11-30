import ProxExactRates.GeneralL

/-!
# The one-step theorem under a dimension hypothesis

`one_step_exact` assumes an orthonormal pair `e1, e2`.  Here such a pair is produced from two
linearly independent vectors (one Gram–Schmidt step), hence from `1 < Module.rank ℝ E`
(which covers infinite-dimensional spaces) or from `2 ≤ Module.finrank ℝ E`.

* `exists_orthonormal_pair_of_linearIndependent`, `exists_orthonormal_pair_of_one_lt_rank`,
  `exists_orthonormal_pair_of_two_le_finrank`;
* `one_step_exact_of_one_lt_rank`, `one_step_exact_of_two_le_finrank` (`L = 1`);
* `one_step_exact_general_L_of_one_lt_rank`, `one_step_exact_general_L_of_two_le_finrank`.
-/

open InnerProductSpace Set
open scoped RealInnerProductSpace

namespace ProxExactRates

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- One Gram–Schmidt step: two linearly independent vectors give an orthonormal pair. -/
theorem exists_orthonormal_pair_of_linearIndependent {v w : E}
    (h : LinearIndependent ℝ ![v, w]) :
    ∃ e1 e2 : E, ‖e1‖ = 1 ∧ ‖e2‖ = 1 ∧ ⟪e1, e2⟫ = 0 := by
  have hv : v ≠ 0 := by simpa using h.ne_zero 0
  have hne := (LinearIndependent.pair_iff' hv).mp h
  have hvn : ‖v‖ ≠ 0 := norm_ne_zero_iff.mpr hv
  have unit : ∀ z : E, z ≠ 0 → ‖‖z‖⁻¹ • z‖ = 1 := by
    intro z hz
    rw [norm_smul, norm_inv, norm_norm, inv_mul_cancel₀ (norm_ne_zero_iff.mpr hz)]
  set e1 : E := ‖v‖⁻¹ • v with he1
  have h1 : ‖e1‖ = 1 := unit v hv
  have h11 : ⟪e1, e1⟫ = 1 := by rw [real_inner_self_eq_norm_sq, h1]; norm_num
  set w' : E := w - ⟪e1, w⟫ • e1 with hw'
  have hw0 : w' ≠ 0 := by
    intro h0
    apply hne (⟪e1, w⟫ * ‖v‖⁻¹)
    rw [mul_smul, ← he1]
    exact (sub_eq_zero.mp h0).symm
  have horth : ⟪e1, w'⟫ = 0 := by
    rw [hw', inner_sub_right, real_inner_smul_right, h11, mul_one, sub_self]
  refine ⟨e1, ‖w'‖⁻¹ • w', h1, unit w' hw0, ?_⟩
  rw [real_inner_smul_right, horth, mul_zero]

/-- A real inner product space of rank `> 1` (possibly infinite-dimensional) contains an
orthonormal pair. -/
theorem exists_orthonormal_pair_of_one_lt_rank (h : 1 < Module.rank ℝ E) :
    ∃ e1 e2 : E, ‖e1‖ = 1 ∧ ‖e2‖ = 1 ∧ ⟪e1, e2⟫ = 0 := by
  have hpos : 0 < Module.rank ℝ E := lt_trans zero_lt_one h
  have : Nontrivial E := rank_pos_iff_nontrivial.mp hpos
  obtain ⟨x, hx⟩ := exists_ne (0 : E)
  obtain ⟨y, hy⟩ := exists_linearIndependent_pair_of_one_lt_rank h hx
  exact exists_orthonormal_pair_of_linearIndependent hy

/-- A real inner product space with `finrank ≥ 2` contains an orthonormal pair. -/
theorem exists_orthonormal_pair_of_two_le_finrank (h : 2 ≤ Module.finrank ℝ E) :
    ∃ e1 e2 : E, ‖e1‖ = 1 ∧ ‖e2‖ = 1 ∧ ⟪e1, e2⟫ = 0 :=
  exists_orthonormal_pair_of_one_lt_rank (Module.one_lt_rank_of_one_lt_finrank h)

/-- **One-step theorem, exact value, `rank E > 1`** (`L = 1`; `E` may be infinite-dimensional). -/
theorem one_step_exact_of_one_lt_rank (h : 1 < Module.rank ℝ E) {α R : ℝ}
    (hα : 0 < α) (hR : 0 < R) : IsGreatest (gapSet E α R) (W α * R ^ 2) := by
  obtain ⟨e1, e2, h1, h2, h12⟩ := exists_orthonormal_pair_of_one_lt_rank h
  exact one_step_exact h1 h2 h12 hα hR

/-- **One-step theorem, exact value, `dim E ≥ 2`** (`L = 1`). -/
theorem one_step_exact_of_two_le_finrank (h : 2 ≤ Module.finrank ℝ E) {α R : ℝ}
    (hα : 0 < α) (hR : 0 < R) : IsGreatest (gapSet E α R) (W α * R ^ 2) :=
  one_step_exact_of_one_lt_rank (Module.one_lt_rank_of_one_lt_finrank h) hα hR

/-- **One-step theorem, exact value, general `L > 0`, `rank E > 1`.** -/
theorem one_step_exact_general_L_of_one_lt_rank (h : 1 < Module.rank ℝ E) {L α R : ℝ}
    (hL : 0 < L) (hα : 0 < α) (hR : 0 < R) :
    IsGreatest (gapSetL E L α R) (L * W (α * L) * R ^ 2) := by
  obtain ⟨e1, e2, h1, h2, h12⟩ := exists_orthonormal_pair_of_one_lt_rank h
  exact one_step_exact_general_L h1 h2 h12 hL hα hR

/-- **One-step theorem, exact value, general `L > 0`, `dim E ≥ 2`.** -/
theorem one_step_exact_general_L_of_two_le_finrank (h : 2 ≤ Module.finrank ℝ E) {L α R : ℝ}
    (hL : 0 < L) (hα : 0 < α) (hR : 0 < R) :
    IsGreatest (gapSetL E L α R) (L * W (α * L) * R ^ 2) :=
  one_step_exact_general_L_of_one_lt_rank (Module.one_lt_rank_of_one_lt_finrank h) hL hα hR

end ProxExactRates
