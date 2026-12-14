import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.BigOperators.Ring
import Mathlib.Tactic.Linarith

/-! Ordered pairs of ink pixels, sampled with replacement. Components
can have arbitrary integral areas and arbitrary enumeration order. -/
namespace EquiSymbol.InkMass

open Finset

variable {ι : Type} (s : Finset ι) (a : ι → ℕ)

def total := ∑ i ∈ s, a i
def together := ∑ i ∈ s, a i * a i

theorem pairs :
    together s a + (∑ i ∈ s, a i * (total s a - a i)) =
      total s a * total s a := by
  unfold together
  rw [← sum_add_distrib]
  conv => rhs; arg 1; unfold total
  rw [sum_mul]
  refine sum_congr rfl ?_
  intro i hi
  rw [← Nat.mul_add, Nat.add_sub_of_le]
  exact single_le_sum (fun _ _ => Nat.zero_le _) hi

theorem same_majority :
    2 * together s a ≥ total s a * total s a ↔
      together s a ≥ ∑ i ∈ s, a i * (total s a - a i) := by
  rw [← pairs]
  omega

theorem large_component (h : 0 < total s a)
    (accept : 2 * together s a ≥ total s a * total s a) :
    ∃ i ∈ s, total s a ≤ 2 * a i := by
  by_contra! none
  have all : 2 * together s a ≤ (total s a - 1) * total s a := by
    unfold together
    rw [mul_sum]
    conv => rhs; arg 2; unfold total
    rw [mul_sum]
    refine sum_le_sum ?_
    intro j hj
    rw [← Nat.mul_assoc]
    exact Nat.mul_le_mul_right _ (Nat.le_sub_one_of_lt (none j hj))
  exact (Nat.not_le_of_lt (Nat.mul_lt_mul_of_pos_right
    (Nat.sub_lt h Nat.one_pos) h)) (le_trans accept all)

theorem enough (i : ι) (hi : i ∈ s)
    (h : total s a * total s a ≤ 2 * (a i * a i)) :
    2 * together s a ≥ total s a * total s a := by
  exact le_trans h (Nat.mul_le_mul_left 2
    (single_le_sum (f := fun j => a j * a j) (fun _ _ => Nat.zero_le _) hi))

theorem majority_alone_insufficient :
    2 * 6 > (6 + 2 + 2 : ℕ) ∧
      2 * (6*6 + 2*2 + 2*2) < (6+2+2)*(6+2+2) := by decide

end EquiSymbol.InkMass
