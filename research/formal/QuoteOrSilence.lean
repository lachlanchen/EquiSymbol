import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Data.Finset.Lattice
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
A frozen reader and an optional quotation. Two distinct limitations matter.
The proposed crop may be wrong. The question may be unsupported.

The first results use true outcome masses on a finite observation space.
The second group concerns ranks among hits alone, including arbitrary ties.
-/
noncomputable section
namespace EquiSymbol.QuoteOrSilence
open Finset
variable {I : Type}

/-- Chance of publishing each proposed glyph stream. -/
def selected (s : Finset I) (p x : I → ℝ) := ∑ i ∈ s, p i * x i
def ready (s : Finset I) (p : I → ℝ) : Prop := ∀ i ∈ s, 0 ≤ p i ∧ p i ≤ 1
def gate (h a : I → ℝ) (t : ℝ) (i : I) : ℝ := if t * a i ≤ h i then 1 else 0

/-- A mistaken crop on an answerable page earns zero with either action. -/
def utility (s : Finset I) (p h m a : I → ℝ) :=
  ∑ i ∈ s, (p i * (h i * 1 + m i * 0 + a i * 0) +
    (1 - p i) * (h i * 0 + m i * 0 + a i * 1))

theorem split (s : Finset I) (p h m a : I → ℝ) :
    utility s p h m a = (∑ i ∈ s, a i) + selected s p h - selected s p a := by
  unfold utility selected
  rw [← sum_add_distrib, ← sum_sub_distrib]
  apply sum_congr rfl
  intro i _
  ring

theorem logits (u v w b : ℝ) :
    let z := Real.exp u + Real.exp v + Real.exp w
    Real.exp b * (Real.exp w / z) ≤ Real.exp u / z ↔ b ≤ u - w := by
  intro z
  have hz : 0 < z := add_pos (add_pos (Real.exp_pos _) (Real.exp_pos _)) (Real.exp_pos _)
  rw [← mul_div_assoc, div_le_div_right hz, ← Real.exp_add, Real.exp_le_exp,
    le_sub_iff_add_le]

theorem maximizes (s : Finset I) (h a p : I → ℝ) (t : ℝ) (ok : ready s p) :
    selected s p h - t * selected s p a ≤
    selected s (gate h a t) h - t * selected s (gate h a t) a := by
  unfold selected
  rw [mul_sum, mul_sum, ← sum_sub_distrib, ← sum_sub_distrib]
  apply sum_le_sum
  intro i hi
  obtain ⟨lo, up⟩ := ok i hi
  unfold gate
  split
  next g => nlinarith [mul_nonneg (sub_nonneg.mpr up) (sub_nonneg.mpr g)]
  next g => nlinarith [mul_nonneg lo (sub_nonneg.mpr (not_le.mp g).le)]

theorem bestUtility (s : Finset I) (h m a p : I → ℝ) (ok : ready s p) :
    utility s p h m a ≤ utility s (gate h a 1) h m a := by
  rw [split, split]
  linarith [maximizes s h a p 1 ok]

/-- At every positive price the gate minimizes false publication among
policies preserving its hit mass, including randomized policies. -/
theorem frontier (s : Finset I) (h a p : I → ℝ) (t : ℝ) (pos : 0 < t)
    (ok : ready s p) (retain : selected s (gate h a t) h ≤ selected s p h) :
    selected s (gate h a t) a ≤ selected s p a := by
  apply le_of_mul_le_mul_left _ pos
  linarith [maximizes s h a p t ok]

/-- Excess loss of a learned gate. Error on the irrelevant third class need
not enter if we can estimate the difference in relevant masses directly. -/
theorem excess (s : Finset I) (h m a he ae : I → ℝ) :
    utility s (gate h a 1) h m a - utility s (gate he ae 1) h m a ≤
      ∑ i ∈ s, |(h i - a i) - (he i - ae i)| := by
  unfold utility
  rw [← sum_sub_distrib]
  apply sum_le_sum
  intro i _
  have l := neg_le_abs ((h i - a i) - (he i - ae i))
  have u := le_abs_self ((h i - a i) - (he i - ae i))
  unfold gate
  split_ifs <;> linarith

/-- Correct classification of answerability alone can be insufficient. -/
theorem reversal :
    let h := (1:ℝ)/10
    let m := (6:ℝ)/10
    let a := (3:ℝ)/10
    h + m + a = 1 ∧ a < h + m ∧ h < a := by
  norm_num

section
variable [DecidableEq I]

/-- A miss here is a rejected truly correct crop. -/
def dropped (s : Finset I) (x cut : I → ℝ) := s.filter fun i => x i < cut i

def admissible (s : Finset I) (x cut : I → ℝ) (k : ℕ) :=
  ∀ i ∈ s, ((s.erase i).filter fun j => x j < cut i).card < k

/-- A threshold valid for one language remains valid after lowering it to
the most conservative of two thresholds. -/
theorem lower (s : Finset I) (x cut other : I → ℝ) (k : ℕ) (ok : admissible s x cut k) :
    admissible s x (fun i => min (cut i) (other i)) k := by
  intro i hi
  refine lt_of_le_of_lt (card_le_card ?_) (ok i hi)
  intro j hj
  obtain ⟨e, f⟩ := mem_filter.mp hj
  exact mem_filter.mpr ⟨e, lt_of_lt_of_le f (min_le_left _ _)⟩

/-- For each possible held index, form a cutoff on the other scores.
No more than k of the held indices can fall strictly below their own cutoffs.
This includes ties and arbitrary auxiliary data used to lower a cutoff. -/
theorem leaveOut (s : Finset I) (x cut : I → ℝ) (k : ℕ)
    (ok : admissible s x cut k) : (dropped s x cut).card ≤ k := by
  by_cases hn : (dropped s x cut).Nonempty
  · obtain ⟨i, hi, best⟩ := exists_max_image _ x hn
    obtain ⟨ins, lt⟩ := mem_filter.mp hi
    have sub : (dropped s x cut).erase i ⊆ (s.erase i).filter fun j => x j < cut i := by
      intro j hj
      obtain ⟨ne, rest⟩ := mem_erase.mp hj
      exact mem_filter.mpr ⟨mem_erase.mpr ⟨ne, (mem_filter.mp rest).1⟩,
        lt_of_le_of_lt (best j rest) lt⟩
    have bd := lt_of_le_of_lt (card_le_card sub) (ok i ins)
    have eq := card_erase_add_one hi
    omega
  · rw [not_nonempty_iff_eq_empty.mp hn, card_empty]
    exact Nat.zero_le k

variable {Ω : Type}
def lossAt (s : Finset I) (trials : Finset Ω) (weight : Ω → ℝ)
    (x cut : Ω → I → ℝ) (i : I) :=
  ∑ w ∈ trials, if i ∈ dropped s (x w) (cut w) then weight w else (0 : ℝ)

/-- The probabilistic assumption needed is equality of the marginal loss
at every held index. Dependence within a trial is allowed. -/
theorem risk (s : Finset I) (trials : Finset Ω) (weight : Ω → ℝ)
    (x cut : Ω → I → ℝ) (k : ℕ)
    (nw : ∀ w ∈ trials, 0 ≤ weight w) (total : ∑ w ∈ trials, weight w = 1)
    (ok : ∀ w ∈ trials, admissible s (x w) (cut w) k)
    (r : ℝ) (same : ∀ i ∈ s, lossAt s trials weight x cut i = r) :
    (s.card : ℝ) * r ≤ (k : ℝ) := by
  calc
    _ = ∑ i ∈ s, lossAt s trials weight x cut i := by
      rw [sum_congr rfl same, sum_const, nsmul_eq_mul]
    _ ≤ ∑ w ∈ trials, (k : ℝ) * weight w := by
      unfold lossAt
      rw [sum_comm]
      apply sum_le_sum
      intro w hw
      have sub : dropped s (x w) (cut w) ⊆ s := filter_subset _ _
      have e : s.filter (fun i => i ∈ dropped s (x w) (cut w)) = dropped s (x w) (cut w) := by
        ext i
        exact mem_filter.trans ⟨And.right, fun h => ⟨sub h, h⟩⟩
      rw [← sum_filter, e, sum_const, nsmul_eq_mul]
      apply mul_le_mul_of_nonneg_right _ (nw w hw)
      exact Nat.cast_le.mpr (leaveOut _ _ _ _ (ok w hw))
    _ = _ := by rw [← mul_sum, total, mul_one]

end
end EquiSymbol.QuoteOrSilence
