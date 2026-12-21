import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith

/-! Certifying a whole crop with one adverse field. The same vector
minimises the winning margin over *every* competitor, even with overlap.
The allowance need not be uniform across pixels. -/

noncomputable section
namespace EquiSymbol.InkMargin

variable {I : Type} [Fintype I] [DecidableEq I]

def weight (S : Finset I) (x : I → ℝ) : ℝ :=
  ∑ i : I, if i ∈ S then Real.exp (x i) else 0

def adverse (S : Finset I) (x e : I → ℝ) (i : I) : ℝ :=
  if i ∈ S then x i - e i else x i + e i

def nearer (x e y : I → ℝ) : Prop :=
  ∀ i, |x i - y i| ≤ e i

omit [Fintype I] in
theorem witness_inside (S : Finset I) (x e : I → ℝ) (h : ∀ i, 0 ≤ e i) :
    nearer x e (adverse S x e) := by
  intro i
  by_cases m : i ∈ S
  · simp [adverse, m, abs_of_nonneg (h i)]
  · simp [adverse, m, abs_of_nonneg (h i)]

theorem adverse_smallest (S T : Finset I) (x e y : I → ℝ) (h : nearer x e y) :
    weight S (adverse S x e) - weight T (adverse S x e) ≤
      weight S y - weight T y := by
  unfold weight
  rw [← Finset.sum_sub_distrib, ← Finset.sum_sub_distrib]
  apply Finset.sum_le_sum
  intro i _
  have left : x i - e i ≤ y i := by linarith [(abs_le.mp (h i)).2]
  have right : y i ≤ x i + e i := by linarith [(abs_le.mp (h i)).1]
  by_cases a : i ∈ S
  · by_cases b : i ∈ T
    · simp [a,b]
    · simpa [adverse,a,b] using Real.exp_le_exp.mpr left
  · by_cases b : i ∈ T
    · simpa [adverse,a,b] using Real.exp_le_exp.mpr right
    · simp [a,b]

variable {C : Type}
def wins (R : C → Finset I) (c : C) (x : I → ℝ) :=
  ∀ k, k ≠ c → weight (R k) x < weight (R c) x

/-- Necessary and sufficient for strict superiority throughout a rectangular
uncertainty set. A mere tie does not suffice. -/
theorem one_check (R : C → Finset I) (c : C) (x e : I → ℝ) (nonneg : ∀ i, 0 ≤ e i) :
    (∀ y, nearer x e y → wins R c y) ↔ wins R c (adverse (R c) x e) := by
  constructor
  · exact fun h => h _ (witness_inside _ x e nonneg)
  · intro ok y hy k hk
    exact sub_pos.mp (lt_of_lt_of_le (sub_pos.mpr (ok k hk))
      (adverse_smallest (R c) (R k) x e y hy))

/-- If the check fails, one explicit perturbation suffices. -/
theorem refute (R : C → Finset I) (c k : C) (x e : I → ℝ)
    (h : ∀ i, 0 ≤ e i) (different : k ≠ c)
    (le : weight (R c) (adverse (R c) x e) ≤ weight (R k) (adverse (R c) x e)) :
    ∃ y, nearer x e y ∧ ¬ wins R c y :=
  ⟨_, witness_inside (R c) x e h, fun g => (not_lt.mpr le) (g k different)⟩

end EquiSymbol.InkMargin
