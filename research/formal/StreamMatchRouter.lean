import Mathlib.Data.Fintype.BigOperators
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
A router chooses one scalar per query. A branch assigns probability
to each permissible key and one extra option of looking nowhere.
The bounds below concern one such consultation. Its value is fed
to the original, nonlinear language model.
-/

namespace EquiSymbol.MatchRouter
noncomputable section
open scoped BigOperators

def blend (w p q : ℝ) : ℝ := (1-w)*p + w*q

theorem normalized {K : Type} [Fintype K] (p q : K → ℝ) (w : ℝ)
    (hp : ∑ i, p i = 1) (hq : ∑ i, q i = 1) :
    ∑ i, blend w (p i) (q i) = 1 := by
  simp only [blend, Finset.sum_add_distrib, ← Finset.mul_sum, hp, hq]
  ring

theorem floor (w p q ε : ℝ) (he : 0 ≤ ε) (hl : ε ≤ w) (hh : ε ≤ 1-w)
    (hp : 0 ≤ p) (hq : 0 ≤ q) :
    ε * max p q ≤ blend w p q := by
  have a := mul_le_mul_of_nonneg_right hl hq
  have b := mul_le_mul_of_nonneg_right hh hp
  have c := mul_nonneg he hp
  have d := mul_nonneg he hq
  unfold blend
  rcases le_total p q with less | more
  · rw [max_eq_right less]
    linarith
  · rw [max_eq_left more]
    linarith

/-- For a nonzero reference event, the bounded gate adds at most log 100
    nats to the loss of whichever matcher was better on that event. -/
theorem regret (w p q : ℝ) (hl : 1/100 ≤ w) (hh : 1/100 ≤ 1-w)
    (hp : 0 ≤ p) (hq : 0 ≤ q) (h : 0 < max p q) :
    -Real.log (blend w p q) ≤ -Real.log (max p q) + Real.log 100 := by
  have low : max p q / 100 ≤ blend w p q := by
    rw [show max p q / 100 = 1/100 * max p q by ring]
    exact floor w p q _ (by norm_num) hl hh hp hq
  have ht : (0:ℝ) < 100 := by norm_num
  have le := Real.log_le_log (div_pos h ht) low
  rw [Real.log_div h.ne' ht.ne'] at le
  linarith

/-- No choice of gate directly increases an isolated match probability
    beyond both branches. A gain in average likelihood may still arise
    from changing the weight across queries. -/
theorem ceiling (w p q : ℝ) (hl : 0 ≤ w) (hh : w ≤ 1) :
    blend w p q ≤ max p q := by
  have a := mul_le_mul_of_nonneg_left (le_max_left p q) (sub_nonneg.mpr hh)
  have b := mul_le_mul_of_nonneg_left (le_max_right p q) hl
  unfold blend
  linarith

/-- If both see a forbidden address, its weight remains zero. -/
theorem masked (w : ℝ) : blend w 0 0 = 0 := by simp [blend]

/-- A shared strict winner remains strict even at the boundary. -/
theorem preserve (w p q r s : ℝ) (hl : 0 ≤ w) (hh : w ≤ 1)
    (hp : r < p) (hq : s < q) : blend w r s < blend w p q := by
  by_cases h : w = 0
  · simp [blend, h, hp]
  have a := mul_le_mul_of_nonneg_left hp.le (sub_nonneg.mpr hh)
  have b := mul_lt_mul_of_pos_left hq (lt_of_le_of_ne hl (Ne.symm h))
  unfold blend
  linarith

/-- If the branches disagree, the exact transition in the two-way
    contest is given by their gaps, not by a majority of experts. -/
theorem switch (w p q r s : ℝ) (hp : r < p) (hq : q < s) :
    blend w r s < blend w p q ↔ w < (p-r)/(p-r+(s-q)) := by
  rw [lt_div_iff (by linarith : 0 < p-r+(s-q))]
  unfold blend
  constructor <;> intro h <;> linarith

/-- On two equiprobable contexts with flipped experts, any constant
    weight has joint success probability at most their average squared. -/
theorem fixed_limit (w p q : ℝ) :
    blend w p q * blend w q p ≤ ((p+q)/2)^2 := by
  have d := sq_nonneg ((w-1/2)*(p-q))
  unfold blend
  linarith only [d]

/-- The same context statistic can overcome that bound when it
    distinguishes which matcher is reliable. -/
theorem contextual_gain (p q : ℝ) (hp : q < p) (hq : 0 ≤ q) :
    ((p+q)/2)^2 < blend (1/100) p q * blend (99/100) q p := by
  have a : 0 < (p-q)*(149*p+51*q) := mul_pos (by linarith) (by linarith)
  unfold blend
  linarith only [a]

end
end EquiSymbol.MatchRouter
