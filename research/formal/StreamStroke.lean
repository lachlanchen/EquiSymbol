import Mathlib.Algebra.BigOperators.Ring
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Data.Fintype.BigOperators

/-!
The action is a finite set of fired pixels. The reference image is a
nonempty, uncertain foreground. For a fixed output area the correct
ranking weights a hit by the inverse sum of the two areas. Joint pixel
independence is unnecessary. This is a decision-theoretic result, not
an assertion that the trained logits realize the required probabilities.
-/

noncomputable section
namespace EquiSymbol.Stroke

variable {X Ω : Type} [DecidableEq X] [Fintype Ω]
open scoped BigOperators

def dice (A B : Finset X) : ℝ :=
  2 * ((A ∩ B).card : ℝ) / (A.card + (B.card : ℝ))

def utility (p : Ω → ℝ) (Y : Ω → Finset X) (k : ℕ) (i : X) : ℝ :=
  ∑ w, if i ∈ Y w then 2 * p w / (k + ((Y w).card : ℝ)) else 0

theorem one_reference (A B : Finset X) (v : ℝ) :
    v * dice A B =
      ∑ i ∈ A, if i ∈ B then 2 * v / (A.card + (B.card : ℝ)) else 0 := by
  rw [← Finset.sum_filter, Finset.sum_const, nsmul_eq_mul]
  have h : A.filter (· ∈ B) = A ∩ B := by ext i; simp
  rw [h, dice]
  ring

theorem decompose (A : Finset X) (p : Ω → ℝ) (Y : Ω → Finset X) :
    (∑ w, p w * dice A (Y w)) =
    ∑ i ∈ A, utility p Y A.card i := by
  simp only [one_reference, utility]
  rw [Finset.sum_comm]

/-- A score cut which selects exactly k pixels maximizes expected Dice
at that size. Equal scores on the boundary may be decided arbitrarily. -/
theorem fixed_area (A B : Finset X) (p : Ω → ℝ) (Y : Ω → Finset X)
    (same : A.card = B.card) (t : ℝ)
    (inside : ∀ i ∈ A, t ≤ utility p Y A.card i)
    (outside : ∀ i ∉ A, utility p Y A.card i ≤ t) :
    (∑ w, p w * dice B (Y w)) ≤ ∑ w, p w * dice A (Y w) := by
  rw [decompose, decompose, ← same]
  let f := utility p Y A.card
  have hb : (∑ i ∈ B, (f i - t)) ≤ ∑ i ∈ A ∪ B, max (f i - t) 0 := by
    calc
      _ ≤ ∑ i ∈ B, max (f i - t) 0 :=
        Finset.sum_le_sum fun _ _ => le_max_left _ _
      _ ≤ _ := Finset.sum_le_sum_of_subset_of_nonneg Finset.subset_union_right
        (fun _ _ _ => le_max_right _ _)
  have ha : (∑ i ∈ A ∪ B, max (f i - t) 0) = (∑ i ∈ A, (f i - t)) := by
    rw [← Finset.sum_filter_of_ne (s := A ∪ B) (p := fun i => i ∈ A)]
    · have hh : (A ∪ B).filter (· ∈ A) = A := by ext i; simp; exact Or.inl
      rw [hh]
      exact Finset.sum_congr rfl (fun i hi => max_eq_left (sub_nonneg.mpr (inside i hi)))
    · intro i _ hn
      by_contra hi
      exact hn (max_eq_right (sub_nonpos.mpr (outside i hi)))
  rw [ha, Finset.sum_sub_distrib, Finset.sum_sub_distrib,
      Finset.sum_const, Finset.sum_const, same] at hb
  exact (sub_le_sub_iff_right _).mp hb

theorem empty_output (B : Finset X) : dice ∅ B = 0 := by simp [dice]

theorem exact_output (B : Finset X) (h : B.Nonempty) : dice B B = 1 := by
  have k : (0:ℝ) < B.card := by exact_mod_cast Finset.card_pos.mpr h
  rw [dice, Finset.inter_self]
  apply (div_eq_one_iff_eq (by linarith : (B.card:ℝ) + B.card ≠ 0)).mpr
  ring

end EquiSymbol.Stroke
