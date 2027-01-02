import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-!
A and C are the unnormalised masses attached to the right sets of
positions for questions 1 and 2. B and D are their respective masses
on the other answer. These are local comparisons inside disjoint sets,
not probabilities conditional on the entire passage. Quantities below
compare cross-products, before division or taking logarithms.
-/
noncomputable section
namespace EquiSymbol.RowChoices

def restricted (a b c d : ℝ) := a*c+b*d

def complete (a b c d : ℝ) := a*c+a*d+b*c+b*d

theorem partition (a b c d : ℝ) :
    complete a b c d = (a+b)*(c+d) := by
  unfold complete
  ring

theorem omitted (a b c d : ℝ) :
    complete a b c d - restricted a b c d = a*d+b*c := by
  unfold restricted complete
  ring

theorem strict_gap {a b c d : ℝ}
    (ha : 0 < a) (hb : 0 < b) (hc : 0 < c) (hd : 0 < d) :
    restricted a b c d < complete a b c d := by
  apply sub_pos.mp
  rw [omitted]
  exact add_pos (mul_pos ha hd) (mul_pos hb hc)

/-- The best of four assignments is uniquely correct precisely when each
question prefers its own answer, if all four location masses are positive. -/
theorem local_iff {a b c d : ℝ}
    (ha : 0 < a) (hb : 0 < b) (hc : 0 < c) :
    (b < a ∧ d < c) ↔ (a*d < a*c ∧ b*c < a*c ∧ b*d < a*c) := by
  constructor
  · rintro ⟨x,y⟩
    have v := mul_lt_mul_of_pos_right x hc
    exact ⟨mul_lt_mul_of_pos_left y ha, v,
      lt_trans (mul_lt_mul_of_pos_left y hb) v⟩
  · rintro ⟨x,y,_⟩
    exact ⟨lt_of_mul_lt_mul_right y hc.le, lt_of_mul_lt_mul_left x ha.le⟩

/-- A sufficient margin expressed as mass, with no numerical logarithms. -/
theorem half_sufficient {a b c d : ℝ}
    (ha : 0 < a) (hb : 0 ≤ b) (hc : 0 < c) (hd : 0 ≤ d)
    (h : complete a b c d < 2*(a*c)) : b < a ∧ d < c := by
  unfold complete at h
  have e : a*d < a*c := by
    linarith [mul_nonneg hb hc.le, mul_nonneg hb hd]
  have f : b*c < a*c := by
    linarith [mul_nonneg ha.le hd, mul_nonneg hb hd]
  exact ⟨lt_of_mul_lt_mul_right f hc.le, lt_of_mul_lt_mul_left e ha.le⟩

/-- Conditional on choosing two different locations, the two-choice
partition is recovered exactly by deleting repeated choices. -/
theorem conditioning (a b c d : ℝ) :
    complete a b c d - (a*d+b*c) = restricted a b c d := by
  linarith [omitted a b c d]

/-- No fixed odds for the two-choice test enforce both row decisions.
Here question 1 always favours its companion by a factor of two. -/
theorem no_uniform_odds (k : ℝ) (h : 0 ≤ k) :
    ∃ a b c d : ℝ, 0 < a ∧ 0 < b ∧ 0 < c ∧ 0 < d ∧
      k*(b*d) < a*c ∧ a < b ∧ d < c := by
  refine ⟨1,2,2*k+2,1,by norm_num,by norm_num,by linarith,by norm_num,?_,by norm_num,?_⟩
  · linarith
  · linarith

/-- Conversely, a unique winner need not take a majority. -/
theorem no_majority_needed :
    (2 : ℝ) < 3 ∧ (3 : ℝ) < 4 ∧ 2*(3*4) < complete 3 2 4 3 := by
  norm_num [complete]

end EquiSymbol.RowChoices
