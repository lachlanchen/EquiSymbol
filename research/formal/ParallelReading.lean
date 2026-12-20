import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.NormNum

/-! Training on the first action at which two requests require different replies.
The argument uses the probability of a *visible action* (including stop) after
summing any aliases. The conditional statement alone does not imply that the
prefix is reached. A separate finite sum controls mistakes on entire paths. -/

noncomputable section
namespace EquiSymbol.ParallelReading

def Prob (x : ℝ) := 0 < x ∧ x ≤ 1

def loss (a b c d : ℝ) := Real.log ((1/a + 1/b + 1/c + 1/d) / 4)

variable {a b c d : ℝ}

lemma unit_cost (ha : Prob a) : 1 ≤ 1/a := by
  apply (le_div_iff₀ ha.1).2
  simpa using ha.2

theorem nonnegative (ha : Prob a) (hb : Prob b) (hc : Prob c) (hd : Prob d) :
    0 ≤ loss a b c d := by
  apply Real.log_nonneg
  linarith [unit_cost ha, unit_cost hb, unit_cost hc, unit_cost hd]

lemma one_majority (ha : 0 < a) (u : 1/a < 2) : 1/2 < a := by
  by_contra! bad
  have alt : 2 ≤ 1/a := (le_div_iff₀ ha).2 (by linarith)
  exact (not_le_of_gt u) alt

theorem four_majorities (ha : Prob a) (hb : Prob b) (hc : Prob c) (hd : Prob d)
    (h : loss a b c d < Real.log (5/4)) :
    1/2 < a ∧ 1/2 < b ∧ 1/2 < c ∧ 1/2 < d := by
  have k : (1/a + 1/b + 1/c + 1/d)/4 < 5/4 := by
    by_contra! bad
    exact (not_le_of_gt h) (Real.log_le_log (by norm_num) bad)
  have A := unit_cost ha
  have B := unit_cost hb
  have C := unit_cost hc
  have D := unit_cost hd
  exact ⟨one_majority ha.1 (by linarith), one_majority hb.1 (by linarith),
    one_majority hc.1 (by linarith), one_majority hd.1 (by linarith)⟩

theorem sharp : loss (1/2) 1 1 1 = Real.log (5/4) := by
  norm_num [loss]

theorem strict_choice {other : ℝ} (h : 1/2 < a) (mass : a + other ≤ 1) :
    other < a := by
  linarith

/- If two different requested actions see the identical model state, they
must share its unit mass. Inverse probability error is then at least four. -/
lemma same_state (ha : 0 < a) (hc : 0 < c) (h : a + c ≤ 1) :
    4 ≤ 1/a + 1/c := by
  have pos : 0 ≤ a + c := by linarith
  have bound : 4 * a * c ≤ a + c := by
    nlinarith [sq_nonneg (a-c), mul_le_mul_of_nonneg_left h pos]
  field_simp
  apply (le_div_iff₀ (mul_pos ha hc)).2
  nlinarith

theorem one_collision (ha : Prob a) (hb : Prob b) (hc : Prob c) (hd : Prob d)
    (h : a + c ≤ 1) : Real.log (3/2) ≤ loss a b c d := by
  apply Real.log_le_log (by norm_num)
  linarith [unit_cost hb, unit_cost hd, same_state ha.1 hc.1 h]

theorem both_collisions (ha : Prob a) (hb : Prob b) (hc : Prob c) (hd : Prob d)
    (h : a + c ≤ 1) (k : b + d ≤ 1) : Real.log 2 ≤ loss a b c d := by
  apply Real.log_le_log (by norm_num)
  linarith [same_state ha.1 hc.1 h, same_state hb.1 hd.1 k]

theorem tight_collision : loss (1/2) 1 (1/2) 1 = Real.log (3/2) ∧
    loss (1/2) (1/2) (1/2) (1/2) = Real.log 2 := by
  norm_num [loss]

/- Complete-path bound. bad records a path with a first wrong greedy
decision. At the first mismatch all preceding actions were correct.
The rival there therefore competes under the teacher-forced distribution. -/
theorem first_error {cost rival : ℝ} (ha : 0 < a) (h : a + rival ≤ 1)
    (lost : a ≤ rival) (total : Real.log (1/a) ≤ cost) :
    Real.log 2 ≤ cost := by
  apply le_trans _ total
  apply Real.log_le_log (by norm_num)
  apply (le_div_iff₀ ha).2
  linarith

theorem count_errors {ι : Type} (paths : Finset ι) (cost miss : ι → ℝ)
    (pointwise : ∀ i ∈ paths, miss i * Real.log 2 ≤ cost i) :
    (∑ i ∈ paths, miss i) * Real.log 2 ≤ ∑ i ∈ paths, cost i := by
  rw [Finset.sum_mul]
  exact Finset.sum_le_sum pointwise

end EquiSymbol.ParallelReading
