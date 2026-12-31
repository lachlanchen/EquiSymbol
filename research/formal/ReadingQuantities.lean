import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Positivity

/-!
For a single number returned by a reader, call the compatible calculation
addresses A and the other addresses with this result B. All scores include
the branch probability. The displayed explanation maximizes address mass.
-/

noncomputable section
namespace EquiSymbol.ReadingQuantities
open Finset

variable {ι : Type} [DecidableEq ι] (A B : Finset ι) (p : ι → ℝ)

theorem refine (h : Disjoint A B) :
    ∑ i ∈ A ∪ B, p i = ∑ i ∈ A, p i + ∑ i ∈ B, p i := by
  exact sum_union h

theorem loss_gap {a b : ℝ} (ha : 0 < a) (hb : 0 ≤ b) :
    -Real.log a - -Real.log (a+b) = -Real.log (a / (a+b)) := by
  rw [Real.log_div ha.ne' (by linarith)]
  ring

theorem cost_nonnegative {a b : ℝ} (ha : 0 < a) (hb : 0 ≤ b) :
    0 ≤ -Real.log a - -Real.log (a+b) := by
  have h := Real.log_le_log ha (show a ≤ a+b by linarith)
  linarith

theorem cost_zero {a b : ℝ} (ha : 0 < a) (hb : 0 ≤ b) :
    -Real.log a - -Real.log (a+b) = 0 ↔ b = 0 := by
  constructor
  · intro hz
    by_contra hn
    have hb' : 0 < b := lt_of_le_of_ne hb (Ne.symm hn)
    have h := Real.log_lt_log ha (show a < a+b by linarith)
    linarith
  · intro h
    rw [h,add_zero]
    ring

theorem faithful (hp : ∀ i ∈ B, 0 ≤ p i)
    (margin : (A.card : ℝ) * (∑ i ∈ B, p i) < ∑ i ∈ A, p i)
    {w : ι} (inClass : w ∈ A ∪ B)
    (best : ∀ i ∈ A ∪ B, p i ≤ p w) : w ∈ A := by
  rcases mem_union.mp inClass with yes | no
  · exact yes
  · have one : p w ≤ ∑ i ∈ B, p i := single_le_sum hp no
    have many : ∑ i ∈ A, p i ≤ ∑ _i ∈ A, (∑ j ∈ B, p j) := by
      exact sum_le_sum fun i hi => (best i (mem_union_left _ hi)).trans one
    rw [sum_const, nsmul_eq_mul] at many
    exact (not_le.mpr margin many).elim

theorem threshold (k : ℕ) {a b : ℝ} (h : 0 < a+b) :
    (k : ℝ) / (k + 1 : ℝ) < a / (a + b) ↔ k*b < a := by
  rw [div_lt_div_iff (by positivity) h]
  constructor <;> intro hh <;> nlinarith

theorem sharp (k : ℕ) (c : ℝ) :
    (k : ℝ) * c = ∑ _i ∈ range k, c := by
  rw [sum_const, card_range, nsmul_eq_mul]

theorem reversal : (1 : ℝ) / 4 + 1 / 4 > 3 / 8 ∧
    (1 : ℝ) / 4 < 3 / 8 ∧ (1 : ℝ) / 4 + 1 / 4 + 3 / 8 > 1 / 8 := by
  norm_num

end EquiSymbol.ReadingQuantities
