import Mathlib

/-!
# Basic definitions for exact rates of proximal gradient descent

Design decisions (see `theory/lean_pilot_report.md` for the discussion):

* **Gradient.** We carry an explicit gradient map `f' : E → E` and the hypothesis
  `∀ x, HasGradAt f (f' x) x`, where `HasGradAt f g x := HasFDerivAt f (innerSL ℝ g) x`.
  Mathlib's `HasGradientAt` needs `[CompleteSpace E]` (it goes through the Riesz
  isomorphism `toDual`); our version works in every real inner product space and
  coincides with `HasGradientAt` when `E` is complete (`hasGradAt_iff_hasGradientAt`).
* **Nonsmooth term.** `h : E → ℝ` together with a domain `D : Set E`
  ("real-valued on a domain").  Values of `h` outside `D` are never used.
  `D = Set.univ` gives the finite-everywhere case, `h = 0` on a convex set `D`
  gives projected gradient.  An `EReal`-valued version is given at the end together
  with the bridge lemma to the domain version.
* **Proximal step.** The core theorems are stated with the *subgradient relation*
  `IsSubgradWithinAt`; the link with the genuine `prox` (a minimiser) is
  proved in `Prox.lean`.
-/

open InnerProductSpace
open scoped RealInnerProductSpace

namespace ProxExactRates

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- `g` is the gradient of `f` at `x` (no completeness assumption on `E`). -/
def HasGradAt (f : E → ℝ) (g x : E) : Prop :=
  HasFDerivAt f (innerSL ℝ g) x

/-- For complete `E`, `HasGradAt` is Mathlib's `HasGradientAt`. -/
theorem hasGradAt_iff_hasGradientAt [CompleteSpace E] {f : E → ℝ} {g x : E} :
    HasGradAt f g x ↔ HasGradientAt f g x := by
  rw [hasGradientAt_iff_hasFDerivAt]
  rfl

/-- `f'` is `L`-Lipschitz, stated with a real constant (convenient for algebra). -/
def GradLipschitz (f' : E → E) (L : ℝ) : Prop :=
  ∀ a b, ‖f' a - f' b‖ ≤ L * ‖a - b‖

theorem GradLipschitz.of_lipschitzWith {f' : E → E} {K : NNReal}
    (h : LipschitzWith K f') : GradLipschitz f' K := by
  intro a b
  simpa [dist_eq_norm] using h.dist_le_mul a b

/-- `s` is a subgradient of `h` at `u`, relative to the domain `D`:
`h y ≥ h u + ⟪s, y - u⟫` for all `y ∈ D`. -/
def IsSubgradWithinAt (h : E → ℝ) (D : Set E) (s u : E) : Prop :=
  ∀ y ∈ D, h u + ⟪s, y - u⟫ ≤ h y

/-- `s` is a subgradient of the everywhere finite function `h` at `u`. -/
def IsSubgradAt (h : E → ℝ) (s u : E) : Prop :=
  ∀ y, h u + ⟪s, y - u⟫ ≤ h y

theorem isSubgradWithinAt_univ {h : E → ℝ} {s u : E} :
    IsSubgradWithinAt h Set.univ s u ↔ IsSubgradAt h s u := by
  simp [IsSubgradWithinAt, IsSubgradAt]

/-- `p` is a proximal point: `p ∈ D` minimises `y ↦ h y + ‖y - z‖² / (2α)` over `D`,
i.e. `p = prox_{α h}(z)` where `h` is `+∞` outside `D`. -/
def IsProxWithin (h : E → ℝ) (D : Set E) (α : ℝ) (z p : E) : Prop :=
  p ∈ D ∧ ∀ y ∈ D, h p + (1 / (2 * α)) * ‖p - z‖ ^ 2 ≤ h y + (1 / (2 * α)) * ‖y - z‖ ^ 2

/-- `xs` minimises `f + h` over `D`. -/
def IsMinimizerWithin (f h : E → ℝ) (D : Set E) (xs : E) : Prop :=
  xs ∈ D ∧ ∀ y ∈ D, f xs + h xs ≤ f y + h y

/-- `p` is the proximal gradient step from `x` with stepsize `α`, in "certificate form":
`p ∈ D` and `(x - p)/α - f' x` is a subgradient of `h` at `p`. -/
def IsProxGradStep (f' : E → E) (h : E → ℝ) (D : Set E) (α : ℝ) (x p : E) : Prop :=
  p ∈ D ∧ IsSubgradWithinAt h D (α⁻¹ • (x - p) - f' x) p

/-! ### Extended-real-valued version -/

/-- Subgradient relation for `h : E → EReal`. -/
def IsSubgradAtE (h : E → EReal) (s u : E) : Prop :=
  ∀ y, h u + ((⟪s, y - u⟫ : ℝ) : EReal) ≤ h y

/-- Bridge: for a proper `h : E → EReal` (never `⊥`), the `EReal` subgradient relation at a
point of the effective domain is the domain version for `fun y => (h y).toReal`. -/
theorem isSubgradAtE_iff {h : E → EReal} (hbot : ∀ y, h y ≠ ⊥) {s u : E} (hu : h u ≠ ⊤) :
    IsSubgradAtE h s u ↔
      IsSubgradWithinAt (fun y => (h y).toReal) {y | h y ≠ ⊤} s u := by
  constructor
  · intro H y hy
    have h1 := H y
    rw [← EReal.coe_toReal hu (hbot u), ← EReal.coe_toReal hy (hbot y), ← EReal.coe_add] at h1
    exact_mod_cast h1
  · intro H y
    by_cases hy : h y = ⊤
    · rw [hy]; exact le_top
    · have h1 := H y hy
      rw [← EReal.coe_toReal hu (hbot u), ← EReal.coe_toReal hy (hbot y), ← EReal.coe_add]
      exact_mod_cast h1

end ProxExactRates
