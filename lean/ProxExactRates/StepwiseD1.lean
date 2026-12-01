import ProxExactRates.CertPilot

/-!
# The stepwise composition rule for proximal gradient descent (`L = 1`)

Reference: the paper, Theorem "stepwise composition rule" (Section "A stepwise sufficient
condition for the sum rule") and its complete proof in the appendix ("The stepwise composition
rule: complete proof"); the identities and the rational examples are also checked by
`verify/thmD1_verify.py`.  (`D1` in the names of this file is a historical working label for
this rule.)

Potential (comparison point `u`, `g = ∇f(x)`, `s ∈ ∂h(x)`, `F = f + h`):
`V(S,A)(x) = ‖x - u‖² + S²‖g + s‖² + A‖g - ∇f(u)‖² + 2S(F(x) - F(u))`.

One step `x⁺ = prox_{αh}(x - α∇f(x))` maps `(S, A) ↦ (S + α, A')` with
`C = (S+α)((2-α)S + α(1-α))/α`, `A' = C(A+α)/(C+A+α)` if `C + A + α > 0`,
`A' = 0` in the degenerate case `C = A + α = 0`; then `V(S+α, A')(x⁺) ≤ V(S, A)(x)`.

Contents.
* `coefC`, `StepOK`, `nextA`        : the update rule.
* `quadD1_nonneg`                    : the `2×2` block of the one-step identity is PSD.
* `stepD1_alg`, `stepD1`             : one-step lemma (algebraic / function level).
  For `S = 0` no subgradient at `x` and no `x ∈ D` is used.
* `convD1_alg`                       : terminal conversion.
* `chainSA`, `ChainOK`, `iterSub`    : recursive definition of `(Sᵢ, Aᵢ)` for a schedule.
* `chainD1`, `chainD1_rate`, `chainD1_rate_prox` : the `n`-step corollary (sum rule).
* Instances: `[1, 8/5]`, `[3/2, 3/2]`, `[1, 1]`, `[8/5, 1, 31/20]`, `[√2]`; the silver prefix
  `[√2, 2]` breaks the chain.
-/

open InnerProductSpace Set Finset
open scoped RealInnerProductSpace

namespace ProxExactRates

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-! ### The update rule -/

private theorem if_pos' {c : Prop} [Decidable c] (hc : c) {α : Sort*} {t e : α} :
    (if c then t else e) = t := by simp [hc]

/-- `C(S, α) = (S+α)((2-α)S + α(1-α))/α`. -/
noncomputable def coefC (S α : ℝ) : ℝ := (S + α) * ((2 - α) * S + α * (1 - α)) / α

/-- The step `α` is allowed at state `(S, A)`: `C + A + α > 0`, or the degenerate case
`C = A + α = 0`. -/
def StepOK (S A α : ℝ) : Prop :=
  0 < coefC S α + A + α ∨ (coefC S α = 0 ∧ A + α = 0)

/-- The updated coefficient `A' = C(A+α)/(C+A+α)` (and `0` otherwise; in the degenerate case
`C = A + α = 0` this is the paper's `A' = 0`). -/
noncomputable def nextA (S A α : ℝ) : ℝ :=
  if 0 < coefC S α + A + α then coefC S α * (A + α) / (coefC S α + A + α) else 0

/-- **The `2×2` block is PSD**: for an allowed step,
`(C - A')‖δ‖² + (A + α - A')‖b‖² + 2A'⟪δ, b⟫ ≥ 0`. -/
theorem quadD1_nonneg {S A α : ℝ} (hok : StepOK S A α) (δ b : E) :
    0 ≤ (coefC S α - nextA S A α) * ‖δ‖ ^ 2 + (A + α - nextA S A α) * ‖b‖ ^ 2
      + 2 * nextA S A α * ⟪δ, b⟫ := by
  rcases hok with hT | ⟨hC, hAa⟩
  · set C := coefC S α with hCdef
    set T := C + A + α with hTdef
    have hA' : nextA S A α = C * (A + α) / T := by
      simp only [nextA, ← hCdef, ← hTdef, hT, ↓reduceIte]
    set A' := nextA S A α with hA'def
    have hmul : A' * T = C * (A + α) := by rw [hA']; field_simp
    have e : ‖C • δ + (A + α) • b‖ ^ 2
        = C ^ 2 * ‖δ‖ ^ 2 + 2 * C * (A + α) * ⟪δ, b⟫ + (A + α) ^ 2 * ‖b‖ ^ 2 := by
      gram_expand
      ring
    have key : T * ((C - A') * ‖δ‖ ^ 2 + (A + α - A') * ‖b‖ ^ 2 + 2 * A' * ⟪δ, b⟫)
        = ‖C • δ + (A + α) • b‖ ^ 2 := by
      rw [e]
      linear_combination (2 * ⟪δ, b⟫ - ‖δ‖ ^ 2 - ‖b‖ ^ 2) * hmul
    have h0 : 0 ≤ T * ((C - A') * ‖δ‖ ^ 2 + (A + α - A') * ‖b‖ ^ 2 + 2 * A' * ⟪δ, b⟫) := by
      rw [key]; exact sq_nonneg _
    exact (mul_nonneg_iff_of_pos_left hT).mp h0
  · have hT : ¬ (0 < coefC S α + A + α) := by rw [hC, add_assoc, hAa]; simp
    have hA' : nextA S A α = 0 := by simp only [nextA, hT, ↓reduceIte]
    rw [hA', hC, hAa]
    simp

/-! ### One-step lemma -/

/-- **Stepwise composition rule, one step, algebraic form.** `x⁺ = p`, `g = ∇f(x)`, `gp = ∇f(p)`,
`gu = ∇f(u)`, `s ∈ ∂h(x)`, `sp ∈ ∂h(p)`, `x - p = α(g + sp)`.  The two inequalities involving
`h` at `x` enter only multiplied by `S`-dependent factors (they are vacuous for `S = 0`). -/
theorem stepD1_alg {x p u g gp gu s sp : E} {f fp fu h hp hu S A α : ℝ}
    (hα : 0 < α) (hS : 0 ≤ S) (hok : StepOK S A α)
    (hstep : x - p = α • (g + sp))
    (Hux : f + ⟪g, u - x⟫ + 1 / 2 * ‖g - gu‖ ^ 2 ≤ fu)
    (Hxp : fp + ⟪gp, x - p⟫ + 1 / 2 * ‖gp - g‖ ^ 2 ≤ f)
    (Hpx : f + ⟪g, p - x⟫ + 1 / 2 * ‖g - gp‖ ^ 2 ≤ fp)
    (Mup : hp + ⟪sp, u - p⟫ ≤ hu)
    (Mxp : 0 ≤ (2 * S * α + 2 * S ^ 2) * (h - (hp + ⟪sp, x - p⟫)))
    (Mpx : 0 ≤ 2 * S ^ 2 * (hp - (h + ⟪s, p - x⟫))) :
    ‖p - u‖ ^ 2 + (S + α) ^ 2 * ‖gp + sp‖ ^ 2 + nextA S A α * ‖gp - gu‖ ^ 2
        + 2 * (S + α) * (fp + hp - (fu + hu))
      ≤ ‖x - u‖ ^ 2 + S ^ 2 * ‖g + s‖ ^ 2 + A * ‖g - gu‖ ^ 2
        + 2 * S * (f + h - (fu + hu)) := by
  have hp' : p = x - α • (g + sp) := by rw [← hstep]; abel
  subst hp'
  have hQ := quadD1_nonneg (E := E) hok (g - gp) (g - gu)
  set A' := nextA S A α with hA'def
  set C := coefC S α with hCdef
  have hC : α * C = (S + α) * ((2 - α) * S + α * (1 - α)) := by
    rw [hCdef, coefC]; field_simp
  -- the one-step identity, multiplied by `α`
  have key : α * ((‖x - u‖ ^ 2 + S ^ 2 * ‖g + s‖ ^ 2 + A * ‖g - gu‖ ^ 2
        + 2 * S * (f + h - (fu + hu)))
      - (‖(x - α • (g + sp)) - u‖ ^ 2 + (S + α) ^ 2 * ‖gp + sp‖ ^ 2 + A' * ‖gp - gu‖ ^ 2
        + 2 * (S + α) * (fp + hp - (fu + hu))))
      = 2 * α ^ 2 * (fu - (f + ⟪g, u - x⟫ + 1 / 2 * ‖g - gu‖ ^ 2))
      + 2 * α ^ 2 * (hu - (hp + ⟪sp, u - (x - α • (g + sp))⟫))
      + (2 * S * α + 2 * α ^ 2 + 2 * S * (S + α))
          * (f - (fp + ⟪gp, x - (x - α • (g + sp))⟫ + 1 / 2 * ‖gp - g‖ ^ 2))
      + 2 * S * (S + α) * (fp - (f + ⟪g, (x - α • (g + sp)) - x⟫ + 1 / 2 * ‖g - gp‖ ^ 2))
      + (2 * S * α + 2 * S ^ 2) * (h - (hp + ⟪sp, x - (x - α • (g + sp))⟫))
      + 2 * S ^ 2 * (hp - (h + ⟪s, (x - α • (g + sp)) - x⟫))
      + α * S ^ 2 * ‖s - sp‖ ^ 2
      + (((S + α) * ((2 - α) * S + α * (1 - α)) - α * A') * ‖g - gp‖ ^ 2
          + α * (A + α - A') * ‖g - gu‖ ^ 2 + 2 * α * A' * ⟪g - gp, g - gu⟫) := by
    gram_expand
    ring
  have hquad : ((S + α) * ((2 - α) * S + α * (1 - α)) - α * A') * ‖g - gp‖ ^ 2
          + α * (A + α - A') * ‖g - gu‖ ^ 2 + 2 * α * A' * ⟪g - gp, g - gu⟫
        = α * ((C - A') * ‖g - gp‖ ^ 2 + (A + α - A') * ‖g - gu‖ ^ 2
          + 2 * A' * ⟪g - gp, g - gu⟫) := by
    linear_combination (-‖g - gp‖ ^ 2) * hC
  have q0 : 0 ≤ ((S + α) * ((2 - α) * S + α * (1 - α)) - α * A') * ‖g - gp‖ ^ 2
          + α * (A + α - A') * ‖g - gu‖ ^ 2 + 2 * α * A' * ⟪g - gp, g - gu⟫ := by
    rw [hquad]; exact mul_nonneg hα.le hQ
  have p1 := mul_nonneg (by positivity : (0 : ℝ) ≤ 2 * α ^ 2) (sub_nonneg.mpr Hux)
  have p2 := mul_nonneg (by positivity : (0 : ℝ) ≤ 2 * α ^ 2) (sub_nonneg.mpr Mup)
  have p3 := mul_nonneg (by positivity : (0 : ℝ) ≤ 2 * S * α + 2 * α ^ 2 + 2 * S * (S + α))
    (sub_nonneg.mpr Hxp)
  have p4 := mul_nonneg (by positivity : (0 : ℝ) ≤ 2 * S * (S + α)) (sub_nonneg.mpr Hpx)
  have n1 := mul_nonneg (by positivity : (0 : ℝ) ≤ α * S ^ 2) (sq_nonneg ‖s - sp‖)
  have hpos : 0 ≤ α * ((‖x - u‖ ^ 2 + S ^ 2 * ‖g + s‖ ^ 2 + A * ‖g - gu‖ ^ 2
        + 2 * S * (f + h - (fu + hu)))
      - (‖(x - α • (g + sp)) - u‖ ^ 2 + (S + α) ^ 2 * ‖gp + sp‖ ^ 2 + A' * ‖gp - gu‖ ^ 2
        + 2 * (S + α) * (fp + hp - (fu + hu)))) := by
    rw [key]; linarith
  have := (mul_nonneg_iff_of_pos_left hα).mp hpos
  linarith

/-- The potential `V(S,A)(x) = ‖x-u‖² + S²‖∇f(x) + s‖² + A‖∇f(x) - ∇f(u)‖² + 2S(F(x) - F(u))`. -/
noncomputable def potV (f h : E → ℝ) (f' : E → E) (S A : ℝ) (x s u : E) : ℝ :=
  ‖x - u‖ ^ 2 + S ^ 2 * ‖f' x + s‖ ^ 2 + A * ‖f' x - f' u‖ ^ 2
    + 2 * S * (f x + h x - (f u + h u))

section FunctionLevel

variable {f h : E → ℝ} {f' : E → E} {D : Set E}

/-- **Stepwise composition rule, one step, function level** (`L = 1`, `S ≥ 0`, `α > 0`,
allowed step).
`s` is a subgradient of `h` at `x` (relative to `D`) and `x ∈ D`; both are only required when
`S ≠ 0` (for `S = 0`, `x` may be any starting point).  The new subgradient at `p` is the one
produced by the prox step, `α⁻¹(x - p) - ∇f(x)`.  `u` is any point of `D`. -/
theorem stepD1 {S A α : ℝ} {x s p u : E}
    (hα : 0 < α) (hS : 0 ≤ S) (hok : StepOK S A α)
    (hconv : ConvexOn ℝ univ f) (hf : ∀ x, HasGradAt f (f' x) x) (hL : GradLipschitz f' 1)
    (hu : u ∈ D) (hx : S ≠ 0 → x ∈ D ∧ IsSubgradWithinAt h D s x)
    (hp : IsProxGradStep f' h D α x p) :
    potV f h f' (S + α) (nextA S A α) p (α⁻¹ • (x - p) - f' x) u ≤ potV f h f' S A x s u := by
  have I : ∀ x y : E, f x + ⟪f' x, y - x⟫ + 1 / 2 * ‖f' x - f' y‖ ^ 2 ≤ f y := by
    intro x y
    have := smooth_convex_interp one_pos hconv hf hL x y
    rw [mul_one] at this
    exact this
  have hstep : x - p = α • (f' x + (α⁻¹ • (x - p) - f' x)) := by
    rw [add_sub_cancel, smul_smul, mul_inv_cancel₀ hα.ne', one_smul]
  have Mxp : 0 ≤ (2 * S * α + 2 * S ^ 2)
      * (h x - (h p + ⟪α⁻¹ • (x - p) - f' x, x - p⟫)) := by
    by_cases hS0 : S = 0
    · simp [hS0]
    · exact mul_nonneg (by positivity) (sub_nonneg.mpr (hp.2 x (hx hS0).1))
  have Mpx : 0 ≤ 2 * S ^ 2 * (h p - (h x + ⟪s, p - x⟫)) := by
    by_cases hS0 : S = 0
    · simp [hS0]
    · exact mul_nonneg (by positivity) (sub_nonneg.mpr ((hx hS0).2 p hp.1))
  exact stepD1_alg hα hS hok hstep (I x u) (I p x) (I x p) (hp.2 u hu) Mxp Mpx

/-! ### Terminal conversion -/

/-- **Conversion**: `V(S,A)(x) - 4S(F(x) - F(u)) = 2S(Qf_{u,x} + Qh_{u,x}) + ‖d - Sq‖²
+ (A+S)‖b‖²`, hence `4S(F(x) - F(u)) ≤ V(S,A)(x)` when `S ≥ 0` and `A ≥ -S`. -/
theorem convD1_alg {x u g gu s : E} {f fu h hu S A : ℝ} (hS : 0 ≤ S) (hA : -S ≤ A)
    (Hux : f + ⟪g, u - x⟫ + 1 / 2 * ‖g - gu‖ ^ 2 ≤ fu)
    (Mux : h + ⟪s, u - x⟫ ≤ hu) :
    4 * S * (f + h - (fu + hu))
      ≤ ‖x - u‖ ^ 2 + S ^ 2 * ‖g + s‖ ^ 2 + A * ‖g - gu‖ ^ 2 + 2 * S * (f + h - (fu + hu)) := by
  have key : ‖x - u‖ ^ 2 + S ^ 2 * ‖g + s‖ ^ 2 + A * ‖g - gu‖ ^ 2
        + 2 * S * (f + h - (fu + hu)) - 4 * S * (f + h - (fu + hu))
      = 2 * S * (fu - (f + ⟪g, u - x⟫ + 1 / 2 * ‖g - gu‖ ^ 2))
      + 2 * S * (hu - (h + ⟪s, u - x⟫))
      + ‖(x - u) - S • (g + s)‖ ^ 2 + (A + S) * ‖g - gu‖ ^ 2 := by
    gram_expand
    ring
  have p1 := mul_nonneg (by positivity : (0 : ℝ) ≤ 2 * S) (sub_nonneg.mpr Hux)
  have p2 := mul_nonneg (by positivity : (0 : ℝ) ≤ 2 * S) (sub_nonneg.mpr Mux)
  have n1 := sq_nonneg ‖(x - u) - S • (g + s)‖
  have n2 := mul_nonneg (by linarith : (0 : ℝ) ≤ A + S) (sq_nonneg ‖g - gu‖)
  linarith

/-! ### Chains: the `n`-step corollary -/

/-- The states `(Sᵢ, Aᵢ)` of the schedule `a 0, a 1, …`: `(S₀, A₀) = (0, 0)`,
`(S_{i+1}, A_{i+1}) = (Sᵢ + aᵢ, nextA Sᵢ Aᵢ aᵢ)`. -/
noncomputable def chainSA (a : ℕ → ℝ) : ℕ → ℝ × ℝ
  | 0 => (0, 0)
  | n + 1 => ((chainSA a n).1 + a n, nextA (chainSA a n).1 (chainSA a n).2 (a n))

/-- The chain is defined for the first `n` steps. -/
def ChainOK (a : ℕ → ℝ) (n : ℕ) : Prop :=
  ∀ i < n, StepOK (chainSA a i).1 (chainSA a i).2 (a i)

/-- The subgradients produced by the iteration: `s₀ = 0` (unused), and
`s_{i+1} = a_i⁻¹(x_i - x_{i+1}) - ∇f(x_i) ∈ ∂h(x_{i+1})`. -/
noncomputable def iterSub (f' : E → E) (a : ℕ → ℝ) (x : ℕ → E) : ℕ → E
  | 0 => 0
  | n + 1 => (a n)⁻¹ • (x n - x (n + 1)) - f' (x n)

theorem chainSA_fst (a : ℕ → ℝ) (n : ℕ) : (chainSA a n).1 = ∑ i ∈ range n, a i := by
  induction n with
  | zero => simp [chainSA]
  | succ k ih => simp [chainSA, ih, sum_range_succ]

theorem chainSA_fst_nonneg {a : ℕ → ℝ} {n : ℕ} (ha : ∀ i < n, 0 < a i) :
    0 ≤ (chainSA a n).1 := by
  rw [chainSA_fst]
  exact sum_nonneg fun i hi => (ha i (mem_range.mp hi)).le

/-- **Stepwise composition rule, `n` steps**: if every step of the chain is allowed, then
`V(Sₙ, Aₙ)(xₙ) ≤ ‖x₀ - u‖²` for every `u ∈ D`. -/
theorem chainD1 {a : ℕ → ℝ} {x : ℕ → E} {u : E} (n : ℕ)
    (ha : ∀ i < n, 0 < a i) (hok : ChainOK a n)
    (hconv : ConvexOn ℝ univ f) (hf : ∀ x, HasGradAt f (f' x) x) (hL : GradLipschitz f' 1)
    (hu : u ∈ D) (hp : ∀ i < n, IsProxGradStep f' h D (a i) (x i) (x (i + 1))) :
    potV f h f' (chainSA a n).1 (chainSA a n).2 (x n) (iterSub f' a x n) u ≤ ‖x 0 - u‖ ^ 2 := by
  induction n with
  | zero => simp [potV, chainSA]
  | succ k ih =>
    have ih' := ih (fun i hi => ha i (by omega)) (fun i hi => hok i (by omega))
      (fun i hi => hp i (by omega))
    have hx : (chainSA a k).1 ≠ 0 → x k ∈ D ∧ IsSubgradWithinAt h D (iterSub f' a x k) (x k) := by
      intro hS
      cases k with
      | zero => exact absurd rfl hS
      | succ j => exact hp j (by omega)
    have hstep := stepD1 (ha k (by omega))
      (chainSA_fst_nonneg (fun i hi => ha i (by omega))) (hok k (by omega))
      hconv hf hL hu hx (hp k (by omega))
    exact le_trans hstep ih'

/-- **Stepwise composition rule, sum rule**: if the chain of the schedule `a` is defined for `n ≥ 1` steps and
`Aₙ ≥ -Sₙ`, then `F(xₙ) - F(u) ≤ ‖x₀ - u‖² / (4 Σ_{i<n} aᵢ)` for every `u ∈ D`. -/
theorem chainD1_rate {a : ℕ → ℝ} {x : ℕ → E} {u : E} {n : ℕ} (hn : 0 < n)
    (ha : ∀ i < n, 0 < a i) (hok : ChainOK a n) (hA : -(chainSA a n).1 ≤ (chainSA a n).2)
    (hconv : ConvexOn ℝ univ f) (hf : ∀ x, HasGradAt f (f' x) x) (hL : GradLipschitz f' 1)
    (hu : u ∈ D) (hp : ∀ i < n, IsProxGradStep f' h D (a i) (x i) (x (i + 1))) :
    f (x n) + h (x n) - (f u + h u) ≤ ‖x 0 - u‖ ^ 2 / (4 * ∑ i ∈ range n, a i) := by
  have hV := chainD1 n ha hok hconv hf hL hu hp
  obtain ⟨m, rfl⟩ : ∃ m, n = m + 1 := ⟨n - 1, by omega⟩
  have hpos : 0 < ∑ i ∈ range (m + 1), a i :=
    sum_pos (fun i hi => ha i (mem_range.mp hi)) nonempty_range_add_one
  have hS := chainSA_fst a (m + 1)
  have I := smooth_convex_interp one_pos hconv hf hL (x (m + 1)) u
  rw [mul_one] at I
  have Mux := (hp m (by omega)).2 u hu
  have hc := convD1_alg (s := iterSub f' a x (m + 1)) (hS ▸ hpos.le) hA I Mux
  unfold potV at hV
  rw [le_div_iff₀ (by positivity)]
  rw [hS] at hc hV
  simp only [iterSub] at hV hc
  nlinarith

/-- Same, with genuine proximal steps `x_{i+1} = prox_{aᵢ h}(xᵢ - aᵢ ∇f(xᵢ))`. -/
theorem chainD1_rate_prox {a : ℕ → ℝ} {x : ℕ → E} {u : E} {n : ℕ} (hn : 0 < n)
    (ha : ∀ i < n, 0 < a i) (hok : ChainOK a n) (hA : -(chainSA a n).1 ≤ (chainSA a n).2)
    (hconv : ConvexOn ℝ univ f) (hf : ∀ x, HasGradAt f (f' x) x) (hL : GradLipschitz f' 1)
    (hh : ConvexOn ℝ D h) (hu : u ∈ D)
    (hp : ∀ i < n, IsProxWithin h D (a i) (x i - a i • f' (x i)) (x (i + 1))) :
    f (x n) + h (x n) - (f u + h u) ≤ ‖x 0 - u‖ ^ 2 / (4 * ∑ i ∈ range n, a i) :=
  chainD1_rate hn ha hok hA hconv hf hL hu
    (fun i hi => isProxGradStep_of_prox (ha i hi).ne' hh (hp i hi))

end FunctionLevel

/-! ### Exact instances -/

/-- Schedule `[1, 8/5]`. -/
noncomputable def schedV5c : ℕ → ℝ := fun i => if i = 0 then 1 else 8 / 5

/-- The chain of `[1, 8/5]` is defined, `S₂ = 13/5`, `A₂ = -728/345 ≥ -13/5`. -/
theorem chainV5c : ChainOK schedV5c 2 ∧ chainSA schedV5c 2 = (13 / 5, -728 / 345) := by
  refine ⟨?_, ?_⟩
  · intro i hi
    interval_cases i <;> norm_num [StepOK, chainSA, nextA, coefC, schedV5c]
  · simp [chainSA, nextA, coefC, schedV5c]
    norm_num

/-- Schedule `[3/2, 3/2]` (second step degenerate: `C = A + α = 0`). -/
noncomputable def schedV5g : ℕ → ℝ := fun _ => 3 / 2

/-- Schedule `[3/2, 3/2]`: `A₁ = -3/2`, the second step is the degenerate case, `(S₂, A₂) = (3, 0)`. -/
theorem chainV5g : ChainOK schedV5g 2 ∧ chainSA schedV5g 2 = (3, 0) := by
  refine ⟨?_, ?_⟩
  · intro i hi
    interval_cases i <;> simp [StepOK, chainSA, nextA, coefC, schedV5g] <;> norm_num
  · simp [chainSA, nextA, coefC, schedV5g]
    norm_num

/-- `[1, 1]` gives `(S₂, A₂) = (2, 2/3)`. -/
theorem chainV5b : ChainOK (fun _ => 1) 2 ∧ chainSA (fun _ => 1) 2 = (2, 2 / 3) := by
  refine ⟨?_, ?_⟩
  · intro i hi
    interval_cases i <;> norm_num [StepOK, chainSA, nextA, coefC]
  · simp [chainSA, nextA, coefC]
    norm_num

section Instances

variable {f h : E → ℝ} {f' : E → E} {D : Set E}

/-- **Sum rule for `[1, 8/5]`** (last step `8/5 > 3/2`):
`F(x₂) - F(u) ≤ ‖x₀ - u‖² / (4 · 13/5)` for every `u ∈ D`. -/
theorem rate_V5c {x : ℕ → E} {u : E}
    (hconv : ConvexOn ℝ univ f) (hf : ∀ x, HasGradAt f (f' x) x) (hL : GradLipschitz f' 1)
    (hu : u ∈ D)
    (hp0 : IsProxGradStep f' h D 1 (x 0) (x 1))
    (hp1 : IsProxGradStep f' h D (8 / 5) (x 1) (x 2)) :
    f (x 2) + h (x 2) - (f u + h u) ≤ ‖x 0 - u‖ ^ 2 / (4 * (13 / 5)) := by
  obtain ⟨hok, hSA⟩ := chainV5c
  have hsum : ∑ i ∈ range 2, schedV5c i = 13 / 5 := by
    simp [sum_range_succ, schedV5c]; norm_num
  have := chainD1_rate (a := schedV5c) (n := 2) (by norm_num)
    (fun i hi => by interval_cases i <;> simp [schedV5c]) hok
    (by rw [hSA]; norm_num) hconv hf hL hu
    (fun i hi => by interval_cases i <;> simpa [schedV5c] using ‹_›)
  rwa [hsum] at this

/-- **Sum rule for `[3/2, 3/2]`**: `F(x₂) - F(u) ≤ ‖x₀ - u‖² / 12` for every `u ∈ D`. -/
theorem rate_V5g {x : ℕ → E} {u : E}
    (hconv : ConvexOn ℝ univ f) (hf : ∀ x, HasGradAt f (f' x) x) (hL : GradLipschitz f' 1)
    (hu : u ∈ D)
    (hp0 : IsProxGradStep f' h D (3 / 2) (x 0) (x 1))
    (hp1 : IsProxGradStep f' h D (3 / 2) (x 1) (x 2)) :
    f (x 2) + h (x 2) - (f u + h u) ≤ ‖x 0 - u‖ ^ 2 / 12 := by
  obtain ⟨hok, hSA⟩ := chainV5g
  have hsum : 4 * ∑ i ∈ range 2, schedV5g i = 12 := by
    norm_num [sum_range_succ, schedV5g]
  have := chainD1_rate (a := schedV5g) (n := 2) (by norm_num)
    (fun i hi => by simp [schedV5g]) hok
    (by rw [hSA]; norm_num) hconv hf hL hu
    (fun i hi => by interval_cases i <;> simpa [schedV5g] using ‹_›)
  rwa [hsum] at this

end Instances

/-- Schedule `[8/5, 1, 31/20]` (an example where the stepwise composition rule applies while the
conditions of Condat–Richtárik and of Drori do not; see the paper, Section "A stepwise sufficient
condition for the sum rule"). -/
noncomputable def schedNov : ℕ → ℝ := fun i => if i = 0 then 8 / 5 else if i = 1 then 1 else 31 / 20

/-- `[8/5, 1, 31/20]`: chain defined, `(S₃, A₃) = (83/20, -8148193/4961380)`, and `A₃ ≥ -S₃`. -/
theorem chainNov : ChainOK schedNov 3 ∧ chainSA schedNov 3 = (83 / 20, -8148193 / 4961380) ∧
    -(83 / 20 : ℝ) ≤ -8148193 / 4961380 := by
  refine ⟨?_, ?_, by norm_num⟩
  · intro i hi
    interval_cases i <;> norm_num [StepOK, chainSA, nextA, coefC, schedNov]
  · norm_num [chainSA, nextA, coefC, schedNov]

section InstancesNov

variable {f h : E → ℝ} {f' : E → E} {D : Set E}

/-- **Sum rule for `[8/5, 1, 31/20]`**: `F(x₃) - F(u) ≤ ‖x₀ - u‖² / (4 · 83/20)`, any `u ∈ D`. -/
theorem rate_Nov {x : ℕ → E} {u : E}
    (hconv : ConvexOn ℝ univ f) (hf : ∀ x, HasGradAt f (f' x) x) (hL : GradLipschitz f' 1)
    (hu : u ∈ D)
    (hp0 : IsProxGradStep f' h D (8 / 5) (x 0) (x 1))
    (hp1 : IsProxGradStep f' h D 1 (x 1) (x 2))
    (hp2 : IsProxGradStep f' h D (31 / 20) (x 2) (x 3)) :
    f (x 3) + h (x 3) - (f u + h u) ≤ ‖x 0 - u‖ ^ 2 / (4 * (83 / 20)) := by
  obtain ⟨hok, hSA, hA⟩ := chainNov
  have hsum : ∑ i ∈ range 3, schedNov i = 83 / 20 := by
    norm_num [sum_range_succ, schedNov]
  have := chainD1_rate (a := schedNov) (n := 3) (by norm_num)
    (fun i hi => by interval_cases i <;> norm_num [schedNov]) hok
    (by rw [hSA]; exact hA) hconv hf hL hu
    (fun i hi => by interval_cases i <;> simpa [schedNov] using ‹_›)
  rwa [hsum] at this

end InstancesNov

/-- The single silver step `[√2]` gives `(S₁, A₁) = (√2, -1)`, and `-1 ≥ -√2`. -/
theorem chainV5a :
    ChainOK (fun _ => Real.sqrt 2) 1 ∧ chainSA (fun _ => Real.sqrt 2) 1 = (Real.sqrt 2, -1) ∧
      -Real.sqrt 2 ≤ -1 := by
  have h2 : Real.sqrt 2 ^ 2 = 2 := Real.sq_sqrt two_pos.le
  have hr : 0 < Real.sqrt 2 := Real.sqrt_pos.mpr two_pos
  have hr1 : 1 < Real.sqrt 2 := by nlinarith
  have hC : coefC 0 (Real.sqrt 2) = Real.sqrt 2 - 2 := by
    rw [coefC]; field_simp; nlinarith
  have hT : 0 < coefC 0 (Real.sqrt 2) + 0 + Real.sqrt 2 := by rw [hC]; linarith
  refine ⟨?_, ?_, by linarith⟩
  · intro i hi
    interval_cases i
    exact Or.inl (by simpa [chainSA] using hT)
  · have hn : nextA 0 0 (Real.sqrt 2) = -1 := by
      rw [nextA, if_pos' hT, hC, div_eq_iff (by linarith)]
      nlinarith
    simp [chainSA, hn]

/-- On the silver prefix `[√2, 2]` the chain breaks at the second step (stepsize `2`):
`C + A + α < 0` and `C ≠ 0`, so the stepwise composition rule does not apply to the silver
schedules. -/
theorem chainV5e_breaks :
    ¬ StepOK (chainSA (fun i => if i = 0 then Real.sqrt 2 else 2) 1).1
      (chainSA (fun i => if i = 0 then Real.sqrt 2 else 2) 1).2 2 := by
  have h2 : Real.sqrt 2 ^ 2 = 2 := Real.sq_sqrt two_pos.le
  have hr : 0 < Real.sqrt 2 := Real.sqrt_pos.mpr two_pos
  have hr1 : 1 < Real.sqrt 2 := by nlinarith
  have hC0 : coefC 0 (Real.sqrt 2) = Real.sqrt 2 - 2 := by
    rw [coefC]; field_simp; nlinarith
  have hT : 0 < coefC 0 (Real.sqrt 2) + 0 + Real.sqrt 2 := by rw [hC0]; linarith
  have hn : nextA 0 0 (Real.sqrt 2) = -1 := by
    rw [nextA, if_pos' hT, hC0, div_eq_iff (by linarith)]
    nlinarith
  have hC : coefC (Real.sqrt 2) 2 = -(Real.sqrt 2 + 2) := by
    rw [coefC]; ring
  simp only [chainSA, ↓reduceIte, zero_add, hn]
  rw [StepOK, hC]
  rintro (h | ⟨h, _⟩) <;> linarith

end ProxExactRates
