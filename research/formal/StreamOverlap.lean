import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.BigOperators.Ring
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith

/-!
Project positive local distributions onto conditionals of one distribution.
The log score for a global logit u(x) on window i is u(x) - v(i),
where v is the log partition function. Rectangular arrays are extended by
zero outside each window. The certificate also works for other cover graphs.
-/
noncomputable section
namespace EquiSymbol.Overlap
open Finset

variable {I X : Type*} [Fintype I] [Fintype X]

def score (p : I → X → ℝ) (u : X → ℝ) (v : I → ℝ) : ℝ :=
  ∑ i, ∑ x, p i x * (u x - v i)

/-- Sufficient statistics consist of the row and column sums. -/
theorem margins (p : I → X → ℝ) (u : X → ℝ) (v : I → ℝ) :
    score p u v =
      (∑ x, (∑ i, p i x) * u x) - ∑ i, (∑ x, p i x) * v i := by
  unfold score
  simp_rw [mul_sub, sum_sub_distrib]
  rw [sum_comm]
  simp_rw [sum_mul]

theorem replace (p r : I → X → ℝ)
    (rows : ∀ i, ∑ x, p i x = ∑ x, r i x)
    (cols : ∀ x, ∑ i, p i x = ∑ i, r i x)
    (u : X → ℝ) (v : I → ℝ) :
    score p u v = score r u v := by
  rw [margins, margins]
  simp_rw [rows, cols]

theorem cell {a b y z : ℝ}
    (legal : (a = 0 ∧ b = 0) ∨
      (0 < a ∧ 0 < b ∧ y = Real.log a ∧ z = Real.log b)) :
    a * z ≤ a * y + (b - a) := by
  rcases legal with ⟨rfl,rfl⟩ | ⟨h,k,rfl,rfl⟩
  · simp
  have d := mul_le_mul_of_nonneg_left
    (Real.log_le_sub_one_of_pos (div_pos k h)) h.le
  rw [Real.log_div k.ne' h.ne', mul_sub, mul_sub, mul_div_cancel₀ _ h.ne'] at d
  linarith

/-- A feasible conditional law with both fitted margins is a global maximizer.
    This is an inequality for the total log score, in the forward KL direction. -/
theorem project (p r q : I → X → ℝ) (u w : X → ℝ) (v t : I → ℝ)
    (rows : ∀ i, ∑ x, p i x = ∑ x, r i x)
    (norm : ∀ i, ∑ x, q i x = ∑ x, r i x)
    (cols : ∀ x, ∑ i, p i x = ∑ i, r i x)
    (support : ∀ i x, (r i x = 0 ∧ q i x = 0) ∨
      (0 < r i x ∧ 0 < q i x ∧ u x - v i = Real.log (r i x) ∧
        w x - t i = Real.log (q i x))) :
    score p w t ≤ score p u v := by
  rw [replace p r rows cols, replace p r rows cols]
  unfold score
  apply sum_le_sum
  intro i _
  have h := sum_le_sum (s := univ) (fun x _ => cell (support i x))
  rwa [sum_add_distrib, sum_sub_distrib, norm i, sub_self, add_zero] at h

/-- Two adjacent window scales describe the same mass on their common strip. -/
theorem common_mass (scale a b : ℝ) (hb : 0 < b) :
    scale * a / b * b = scale * a := by
  exact div_mul_cancel₀ _ hb.ne'

/-- The conditional law inside a seam sums to one. -/
theorem unit_pool (p q : X → ℝ)
    {a b : ℝ} (pa : ∑ x, p x = a) (pb : ∑ x, q x = b)
    (pos : 0 < a + b) :
    ∑ x, (p x + q x) / (a + b) = 1 := by
  rw [← sum_div, sum_add_distrib, pa, pb, div_self pos.ne']

/-- This particular pooling preserves each shared column total,
    including when the windows disagree about the conditional mode. -/
theorem pool_column (a b p q : ℝ) (pos : 0 < a + b) :
    a * ((p+q)/(a+b)) + b * ((p+q)/(a+b)) = p+q := by
  rw [← add_mul, mul_div_cancel₀ _ pos.ne']

end EquiSymbol.Overlap
