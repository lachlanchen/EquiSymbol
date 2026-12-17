import Mathlib.Tactic.FieldSimp
import Mathlib.Algebra.BigOperators.Ring
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
# Distinguishing the right hidden word from a cyclic readdressing

Fix one request, one mask and one frozen predictor. I indexes *active*
covered intervals. D indexes the projected channels. x and y are the arrays
after the normalizations, including the possibility of a zero row.
-/

namespace EquiSymbol.MaskedWords
open Finset
noncomputable section

variable {I D : Type*} [Fintype I] [Fintype D]

def cost (x y : I → D → ℝ) : ℝ :=
  ∑ i, (1 - ∑ d, x i d * y i d)

def variance (x : I → D → ℝ) (z : D → ℝ) : ℝ :=
  ∑ i, ∑ d, (x i d - z d)^2

def change (y : I → D → ℝ) (p : Equiv.Perm I) : ℝ :=
  ∑ i, ∑ d, (y i d - y (p i) d)^2

variable (x y : I → D → ℝ) (p : Equiv.Perm I)

/-- The comparison with permuted targets cannot reward a page-only predictor. -/
theorem blind (z : D → ℝ) :
    cost (fun _ => z) (y ∘ p) = cost (fun _ => z) y := by
  exact Equiv.sum_comp p (fun i => 1 - ∑ d, z d * y i d)

/-- Even when the mean target direction is nonzero after normalization,
the gap arises entirely from the variation of the predictions across slots. -/
theorem centered (z : D → ℝ) :
    cost x (y ∘ p) - cost x y =
      ∑ i, ∑ d, (x i d - z d) * (y i d - y (p i) d) := by
  have h := blind y p z
  calc
    _ = (cost x (y ∘ p) - cost x y) -
        (cost (fun _ => z) (y ∘ p) - cost (fun _ => z) y) := by
      rw [h, sub_self, sub_zero]
    _ = _ := by
      unfold cost
      simp only [← sum_sub_distrib, Function.comp_apply, sub_sub_sub_cancel_left]
      apply sum_congr rfl
      intro i _
      apply sum_congr rfl
      intro d _
      ring

/-- An observable alignment advantage implies variation across predicted
sites, with an explicit bound depending on the variation in the targets. -/
theorem bound (z : D → ℝ) (a : ℝ) :
    2 * a * (cost x (y ∘ p) - cost x y) ≤
    a^2 * variance x z + change y p := by
  rw [centered x y p z]
  simp only [variance, change, mul_sum, ← sum_add_distrib]
  refine sum_le_sum (fun i _ => sum_le_sum (fun d _ => ?_))
  nlinarith [sq_nonneg (a * (x i d - z d) - (y i d - y (p i) d))]

/-- A bound on the squared gap without a division by a potentially zero
dispersion. For the zero case the direct invariance above suffices. -/
theorem required_variation (z : D → ℝ) (h : 0 < variance x z) :
    (cost x (y ∘ p) - cost x y)^2 ≤ variance x z * change y p := by
  let g := cost x (y ∘ p) - cost x y
  have e := bound x y p z (g / variance x z)
  change 2 * (g / variance x z) * g ≤ _ at e
  have eq : 2 * (g / variance x z) * g - (g / variance x z)^2 * variance x z =
      g^2 / variance x z := by
    field_simp [h.ne']
    ring
  rw [mul_comm]
  apply (div_le_iff₀ h).mp
  change g^2 / variance x z ≤ _
  rw [← eq]
  linarith

end
end EquiSymbol.MaskedWords
