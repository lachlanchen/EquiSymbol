import Mathlib.Data.Real.Basic
import Mathlib.Algebra.BigOperators.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Fintype.BigOperators

/-! Ink fields have one real coordinate for each observed area.
The two endpoints have equal weight even if one occurs many more times.
These are properties of the measurement plane before nonlinear processing. -/
namespace EquiSymbol.PairedInk
open Finset
variable {n : ℕ}

def cost (a b : Fin n → ℝ) := ∑ i, (a i - b i)^2
noncomputable def mid (a b : Fin n → ℝ) := fun i => (a i + b i)/2

theorem positive (a b : Fin n → ℝ) : 0 ≤ cost a b :=
  sum_nonneg fun _ _ => sq_nonneg _

theorem zero (a b : Fin n → ℝ) : cost a b = 0 ↔ a = b := by
  constructor
  · intro h
    funext i
    have q := single_le_sum (f := fun j => (a j - b j)^2)
      (fun j _ => sq_nonneg _) (mem_univ i)
    change (a i - b i)^2 ≤ cost a b at q
    rw [h] at q
    exact sub_eq_zero.mp (sq_eq_zero_iff.mp (le_antisymm q (sq_nonneg _)))
  · rintro rfl
    simp [cost]

theorem endpoints (a b : Fin n → ℝ) :
    cost a (mid a b) = cost a b / 4 ∧ cost b (mid a b) = cost a b / 4 := by
  constructor <;> unfold cost mid <;> rw [Finset.sum_div] <;> apply sum_congr rfl <;>
    intro i _ <;> ring

theorem average (a b z : Fin n → ℝ) :
    (cost a z + cost b z)/2 = cost a b / 4 + cost z (mid a b) := by
  unfold cost mid
  rw [← sum_add_distrib, Finset.sum_div, Finset.sum_div, ← sum_add_distrib]
  apply sum_congr rfl
  intro i _
  ring

theorem best_mean (a b z : Fin n → ℝ)
    (h : (cost a z + cost b z)/2 ≤ cost a b / 4) : z = mid a b := by
  apply (zero z (mid a b)).mp
  linarith [average a b z, positive z (mid a b)]

theorem minimax (a b z : Fin n → ℝ)
    (h : max (cost a z) (cost b z) ≤ max (cost a (mid a b)) (cost b (mid a b))) :
    z = mid a b := by
  rw [(endpoints a b).1, (endpoints a b).2, max_self, max_le_iff] at h
  apply best_mean
  linarith [h.1,h.2]

end EquiSymbol.PairedInk

#print axioms EquiSymbol.PairedInk.positive
#print axioms EquiSymbol.PairedInk.zero
#print axioms EquiSymbol.PairedInk.endpoints
#print axioms EquiSymbol.PairedInk.average
#print axioms EquiSymbol.PairedInk.best_mean
#print axioms EquiSymbol.PairedInk.minimax
