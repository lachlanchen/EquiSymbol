import Mathlib.Algebra.BigOperators.Ring
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Data.Fintype.BigOperators

/-! Balanced label assignments. A strict comparison of sums is also a comparison
of means for every nonempty rotation set. This does not constrain a model's
nonadditive content-by-position interactions. -/

noncomputable section
namespace EquiSymbol.Cycles
open scoped BigOperators
variable {C O L : Type} [Fintype O] [Fintype L]

/-- The column for a fixed original answer visits every presented label once. -/
def score (view : C → O ≃ L) (table : O → L → ℝ) (c : C) : ℝ :=
  ∑ o, table o (view c o)

theorem separable (view : C → O ≃ L) (table : O → L → ℝ)
    (row : O → ℝ) (letter : L → ℝ) (a : C) :
    score view (fun o l => table o l + row o + letter l) a =
      score view table a + (∑ o, row o) + ∑ l, letter l := by
  simp only [score, Finset.sum_add_distrib, Equiv.sum_comp (view a) letter]

theorem margin (view : C → O ≃ L) (table : O → L → ℝ)
    (row : O → ℝ) (letter : L → ℝ) (a b : C) :
    let noisy := fun o l => table o l + row o + letter l
    score view noisy b - score view noisy a = score view table b - score view table a := by
  dsimp only
  rw [separable, separable]
  linarith

/-- A uniform per-entry bound also covers nonseparable errors. -/
theorem robust (view : C → O ≃ L) (table observed : O → L → ℝ)
    (row : O → ℝ) (letter : L → ℝ) (a b : C) (ε : ℝ)
    (lo : ∀ o l, table o l + row o + letter l - ε ≤ observed o l)
    (hi : ∀ o l, observed o l ≤ table o l + row o + letter l + ε)
    (gap : score view table a + 2 * Fintype.card O * ε < score view table b) :
    score view observed a < score view observed b := by
  have ha : score view observed a ≤
      score view (fun o l => table o l + row o + letter l) a + Fintype.card O * ε := by
    have h := Finset.sum_le_sum (s := Finset.univ) (fun o _ => hi o (view a o))
    simpa only [score, Finset.sum_add_distrib, Finset.sum_const, nsmul_eq_mul,
      Finset.card_univ] using h
  have hb : score view (fun o l => table o l + row o + letter l) b -
      Fintype.card O * ε ≤ score view observed b := by
    have h := Finset.sum_le_sum (s := Finset.univ) (fun o _ => lo o (view b o))
    simpa only [score, Finset.sum_sub_distrib, Finset.sum_add_distrib,
      Finset.sum_const, nsmul_eq_mul, Finset.card_univ] using h
  rw [separable] at ha hb
  linarith

omit [Fintype L] in
/-- Permuting the traversal has no effect on any real score. -/
theorem traverse (view : C → O ≃ L) (table : O → L → ℝ) (p : O ≃ O) (a : C) :
    score (fun c => p.trans (view c)) (fun o => table (p o)) a =
      score view table a :=
  Equiv.sum_comp p (fun o => table o (view a o))

variable {G : Type} [AddCommGroup G] [Fintype G]

/-- In a cyclic group of orders the new column of i under shift o is i - o. -/
def cycle (i : G) : G ≃ G where
  toFun o := i - o
  invFun l := i - l
  left_inv o := sub_sub_cancel i o
  right_inv l := sub_sub_cancel i l

theorem relabel (table : G → G → ℝ) (k a : G) :
    score cycle (fun o => table (o + k)) (a - k) = score cycle table a := by
  let p : G ≃ G := ⟨fun i => i + k, fun i => i - k,
    fun i => add_sub_cancel_right i k, fun i => sub_add_cancel i k⟩
  have h : ∀ o, cycle (a-k) o = cycle a (p o) := by
    intro o
    change a - k - o = a - (o + k)
    rw [sub_sub,add_comm k o]
  simp only [score, h]
  exact Equiv.sum_comp p (fun o => table o (cycle a o))

end EquiSymbol.Cycles
