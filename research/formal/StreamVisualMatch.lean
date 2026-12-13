import Mathlib.Data.Fintype.BigOperators
import Mathlib.Data.Real.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.Order.Field.Basic
import Mathlib.Tactic.Linarith

/-!
A visual slot has a physical identity. Labels may be absent, may be
many-to-one, and may collide. A content comparison can be invariant
to local slot names without being invariant to order.
-/

namespace EquiSymbol.VisualMatch
noncomputable section
open scoped BigOperators

variable {O X R L : Type}

/-- Object renumbering preserves the content and physical equality flag
    at every pair of occurrence positions. There is no reading in the score. -/
theorem rename [DecidableEq O] (score : X → X → Bool → ℝ)
    (table : O → X) (p : Equiv.Perm O) (i j : O) :
    score ((table ∘ p.symm) (p i)) ((table ∘ p.symm) (p j)) (decide (p i = p j)) =
      score (table i) (table j) (decide (i = j)) := by
  simp

/-- Equality of the key cannot depend on a missing or colliding label
    alone if the supplied values differ. -/
theorem collision (read : X → Option L) (reply : Option L → R)
    (x y : X) (a b : R) (same : read x = read y) (apart : a ≠ b)
    (correct : reply (read x) = a) : reply (read y) ≠ b := by
  rw [← same, correct]
  exact apart

/-- If two different pictures are intended to be the same key, then
    returning the exact same target after changing the writing requires
    agreement on the value, not equality of the query and key pixels. -/
theorem equivariant (resolve : X → O) (drawing : O → R) (q k : X)
    (p : Equiv.Perm O) (same : resolve q = resolve k) :
    (drawing ∘ p.symm) (p (resolve q)) = drawing (resolve k) := by
  simp [same]

/-- Softmax against an explicit unit null mass. A strict posterior
    majority is equivalent to beating the sum, not just each rival. -/
theorem majority (w s : ℝ) (hw : 0 ≤ w) (hs : 0 ≤ s) :
    1/2 < w/(1+w+s) ↔ 1+s < w := by
  have h : 0 < 1+w+s := by linarith
  rw [lt_div_iff h]
  constructor <;> intro hi <;> linarith

/-- Summed-rival certificate for nonnegative, unnormalized scores.
    It also covers a set of earlier repeated matches pooled together. -/
theorem dominate [Fintype O] (w b : ℝ) (r : O → ℝ)
    (hw : 0 ≤ w) (hr : ∀ i, 0 ≤ r i) (bound : ∀ i, r i ≤ b)
    (gap : 1 + Fintype.card O * b < w) :
    1/2 < w/(1+w+∑ i, r i) := by
  apply (majority w _ hw (Finset.sum_nonneg (fun i _ => hr i))).2
  have less : (∑ i, r i) ≤ Fintype.card O * b := by
    calc
      (∑ i, r i) ≤ ∑ _ : O, b := Finset.sum_le_sum (fun i _ => bound i)
      _ = _ := by simp
  exact lt_of_le_of_lt (add_le_add_left less 1) gap

/-- The residual is invariant to all changes outside the causal mask.
    This includes taps which shift a node forward beyond the query. -/
theorem masked [Fintype O] (visible : O → Bool) (w z : O → ℝ)
    (earlier : ∀ i, visible i = true → w i = z i) :
    (∑ i, if visible i then w i else 0) =
    (∑ i, if visible i then z i else 0) := by
  apply Finset.sum_congr rfl
  intro i _
  by_cases hi : visible i = true
  · simp [hi, earlier i hi]
  · simp [hi]

end
end EquiSymbol.VisualMatch
