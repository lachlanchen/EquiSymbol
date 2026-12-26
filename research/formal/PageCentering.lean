import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! What background information is lost by averaging printed patches?
    Work in sums, so a reference cluster of size n contributes n times
    its centroid score. The winner certificate is independent of how
    these scores were generated. -/

namespace EquiSymbol.PageCentering
noncomputable section

variable {I D J : Type*}

/-- Linear soft lookup at a fixed page address commutes with summation. -/
theorem fixed_address (s : Finset I) (g : Finset J) (u : I → J → D → ℝ) (a : J → D) :
    (∑ j ∈ g, ∑ i ∈ s, u i j (a j)) =
      ∑ i ∈ s, ∑ j ∈ g, u i j (a j) := by
  exact Finset.sum_comm

/-- At a common address c the difference is the sum of individual regrets. -/
theorem lost_mass (s : Finset I) (u : I → D → ℝ) (a : I → D) (c : D) :
    (∑ i ∈ s, u i (a i)) - (∑ i ∈ s, u i c) =
      ∑ i ∈ s, (u i (a i) - u i c) := by
  rw [Finset.sum_sub_distrib]

theorem downward (s : Finset I) (u : I → D → ℝ) (a : I → D) (c : D)
    (h : ∀ i ∈ s, ∀ d, u i d ≤ u i (a i)) :
    (∑ i ∈ s, u i c) ≤ ∑ i ∈ s, u i (a i) := by
  exact Finset.sum_le_sum fun i hi => h i hi c

/-- Tight for a maximizing common patch exactly when that patch is
    also a maximizer for every constituent. Covers ties. -/
theorem equality_iff_shared (s : Finset I) (u : I → D → ℝ) (a : I → D) (c : D)
    (h : ∀ i ∈ s, ∀ d, u i d ≤ u i (a i)) :
    (∑ i ∈ s, u i c) = (∑ i ∈ s, u i (a i)) ↔
    ∀ i ∈ s, ∀ d, u i d ≤ u i c := by
  constructor
  · intro he i hi d
    have hz : ∑ j ∈ s, (u j (a j) - u j c) = 0 := by
      rw [Finset.sum_sub_distrib, he, sub_self]
    have p : ∀ j ∈ s, 0 ≤ u j (a j) - u j c := fun j hj => sub_nonneg.mpr (h j hj c)
    have eq := (Finset.sum_eq_zero_iff_of_nonneg p).mp hz i hi
    exact (h i hi d).trans (sub_nonpos.mp eq.le)
  · intro h'
    exact le_antisymm (downward s u a c h) (Finset.sum_le_sum fun i hi => h' i hi (a i))

/-- An additive query effect cancels across pages. Unit subtraction
    removes an arbitrary additive page effect as well. -/
theorem nuisance_iff_unit (k : ℝ) :
    (∀ x y b c h l r : ℝ, ((x+h+l) - k*(b+l)) - ((y+h+r) - k*(c+r)) =
       (x - k*b) - (y - k*c)) ↔ k = 1 := by
  constructor
  · intro h
    linarith [h 0 0 0 0 0 1 0]
  · rintro rfl x y b c h l r
    ring

/-- The raw path on each page is valid after any question-specific charge. -/
theorem witness (x : D → ℝ) (j : D) (b : ℝ) :
    (∀ i, x i - b ≤ x j - b) ↔ ∀ i, x i ≤ x j := by
  simp only [sub_le_sub_iff_right]

/-- Margin need dominate only error differences, even with rounding. -/
theorem preserve (compressed reference : J → ℝ) (i : J) (gap spread : ℝ)
    (margin : ∀ j, j ≠ i → gap ≤ compressed i - compressed j)
    (bound : ∀ j, j ≠ i →
      (compressed i - reference i) - (compressed j - reference j) ≤ spread)
    (strict : spread < gap) :
    ∀ j, j ≠ i → reference j < reference i := by
  intro j hj
  linarith [margin j hj, bound j hj]

/-- At equality, even one-sided nonnegative errors can hide a tie. -/
theorem sharp (g : ℝ) (hg : 0 < g) :
    ∃ x y a b : ℝ, y < x ∧ x - y = g ∧ 0 ≤ a ∧ 0 ≤ b ∧ a-b=g ∧ x-a=y-b := by
  exact ⟨g, 0, g, 0, hg, sub_zero _, hg.le, le_rfl, sub_zero _, by ring⟩

end
end EquiSymbol.PageCentering
