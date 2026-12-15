import Mathlib.Data.Real.Basic
import Mathlib.Data.Finset.Card
import Mathlib.Data.Finset.Lattice
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Fintype.BigOperators

/-! A withheld mark has to compete with actual addresses. The scores can be
arbitrary and may tie. The bound applies when the calibration rank is strict. -/
namespace EquiSymbol.ImpressionRank
open Finset

variable {X S : Type*} [LinearOrder S] [Fintype X]

/-- Count *all* accepted choices of the held-out observation. A second
condition on the margin of the best address may shrink the accepted set.
Whenever the strict rank rule accepts i, at least k of the remaining
observations are below it. No convention for breaking ties is required. -/
theorem tail (score : X → S) (k : ℕ) (A : Finset X)
    (pass : ∀ i ∈ A, k ≤ (univ.filter fun j => score j < score i).card) :
    A.card ≤ Fintype.card X - k := by
  classical
  by_cases h : A.Nonempty
  · obtain ⟨i, hi, hlow⟩ := A.exists_min_image score h
    let B := univ.filter fun j => score j < score i
    have d : Disjoint A B := by
      apply disjoint_left.mpr
      intro j hj hb
      exact not_lt_of_ge (hlow j hj) (mem_filter.mp hb).2
    have m := card_le_univ (A ∪ B)
    rw [card_union_of_disjoint d] at m
    exact Nat.le_sub_of_add_le (le_trans (Nat.add_le_add_left (pass i hi) _) m)
  · rw [not_nonempty_iff_eq_empty.mp h, card_empty]
    exact Nat.zero_le _

/-- A uniform omitted position in a pooled batch is accepted at most 5% of
the time when k is at least 95% of the *pooled* sample size. -/
theorem twentieth (score : X → S) (k : ℕ) (A : Finset X)
    (pass : ∀ i ∈ A, k ≤ (univ.filter fun j => score j < score i).card)
    (level : 19 * Fintype.card X ≤ 20 * k) :
    20 * A.card ≤ Fintype.card X := by
  have h := tail score k A pass
  omega

omit [Fintype X] in
/-- If a quantized score beats every other address by the sum of
the two approximation bounds, refinement cannot change its winner. -/
theorem safe (q r e : X → ℝ) (i : X)
    (lo : q i - e i ≤ r i)
    (hi : ∀ j, r j ≤ q j + e j)
    (gap : ∀ j, j ≠ i → e i + e j < q i - q j) :
    ∀ j, j ≠ i → r j < r i := by
  intro j h
  linarith [gap j h, hi j]

/-- Even partial sums of signed-byte products fit inside the exact
integer range of binary32. The claim concerns integer arithmetic. -/
theorem byte_dot (x y : Fin 128 → ℤ)
    (hx : ∀ i, |x i| ≤ 127) (hy : ∀ i, |y i| ≤ 127)
    (J : Finset (Fin 128)) : |∑ i ∈ J, x i * y i| < (2:ℤ)^24 := by
  calc
    _ ≤ ∑ i ∈ J, |x i * y i| := abs_sum_le_sum_abs _ _
    _ ≤ ∑ _i ∈ J, (127:ℤ) * 127 := by
        apply Finset.sum_le_sum
        intro i _
        rw [abs_mul]
        exact mul_le_mul (hx i) (hy i) (abs_nonneg _) (by decide)
    _ < _ := by
        have b : J.card ≤ 128 := by simpa using card_le_univ J
        rw [Finset.sum_const, nsmul_eq_mul]
        norm_num
        omega

end EquiSymbol.ImpressionRank

#print axioms EquiSymbol.ImpressionRank.tail
#print axioms EquiSymbol.ImpressionRank.twentieth
#print axioms EquiSymbol.ImpressionRank.safe
#print axioms EquiSymbol.ImpressionRank.byte_dot
