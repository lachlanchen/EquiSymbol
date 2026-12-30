import Mathlib.Data.Real.Basic
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Algebra.BigOperators.Ring
import Mathlib.Tactic.Linarith

/-!
# Is overlap between two runs of marks surprising?

Condition on the observed page, the bag of question glyphs and the run
length. Ω can be the permutations of the question's positions. I can be
all pairs of starts, even when their windows overlap. The reversal control
defines different events on the same space. This argument concerns the
feature before taking log (1 + x), independently of a learned readout.
-/

namespace ReadingSupport

open Finset
variable {Ω I : Type} [Fintype Ω] [Fintype I]

/-- Probability of agreement at one pair of starts. -/
def chance (p f : Ω → ℝ) := ∑ ω, p ω * f ω

/-- Use the zero contribution convention for a match impossible under the null. -/
noncomputable def exposure (p f : Ω → ℝ) (ω : Ω) := f ω / chance p f

theorem expectation (p f : Ω → ℝ) :
    ∑ ω, p ω * exposure p f ω = if chance p f = 0 then 0 else 1 := by
  simp only [exposure, ← mul_div_assoc, ← Finset.sum_div]
  change chance p f / chance p f = _
  by_cases h : chance p f = 0
  · simp [h]
  · simp [h]

noncomputable def average (p : Ω → ℝ) (f : I → Ω → ℝ) (w : I → ℝ) (ω : Ω) :=
  ∑ i, w i * exposure p (f i) ω

/-- Exact expectation is the total weight of feasible matches.
No independent starts or independent letters are needed. -/
theorem average_mean (p : Ω → ℝ) (f : I → Ω → ℝ) (w : I → ℝ) :
    ∑ ω, p ω * average p f w ω =
    ∑ i, w i * if chance p (f i) = 0 then 0 else 1 := by
  simp only [average, Finset.mul_sum]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro i _
  simp_rw [mul_left_comm (p _) (w i)]
  rw [← Finset.mul_sum, expectation]

theorem average_bound (p : Ω → ℝ) (f : I → Ω → ℝ) (w : I → ℝ)
    (nw : ∀ i, 0 ≤ w i) (total : ∑ i, w i ≤ 1) :
    ∑ ω, p ω * average p f w ω ≤ 1 := by
  rw [average_mean]
  refine le_trans (Finset.sum_le_sum ?_) total
  intro i _
  split
  · simpa using nw i
  · simp

theorem nonnegative (p : Ω → ℝ) (f : I → Ω → ℝ) (w : I → ℝ)
    (np : ∀ ω, 0 ≤ p ω) (nf : ∀ i ω, 0 ≤ f i ω) (nw : ∀ i, 0 ≤ w i) (ω : Ω) :
    0 ≤ average p f w ω := by
  apply Finset.sum_nonneg
  intro i _
  exact mul_nonneg (nw i) (div_nonneg (nf i ω)
    (Finset.sum_nonneg fun v _ => mul_nonneg (np v) (nf i v)))

/-- Markov bound for the uncompressed feature. The page and weights
are fixed before a new draw. This is not a claim about answer quality. -/
theorem high_score (p : Ω → ℝ) (f : I → Ω → ℝ) (w : I → ℝ)
    (np : ∀ ω, 0 ≤ p ω) (nf : ∀ i ω, 0 ≤ f i ω) (nw : ∀ i, 0 ≤ w i)
    (total : ∑ i, w i ≤ 1) (t : ℝ) :
    t * ∑ ω, (if t ≤ average p f w ω then p ω else 0) ≤ 1 := by
  rw [Finset.mul_sum]
  refine le_trans (Finset.sum_le_sum ?_) (average_bound p f w nw total)
  intro ω _
  split
  · rename_i h
    rw [mul_comm t]
    exact mul_le_mul_of_nonneg_left h (np ω)
  · rw [mul_zero]
    exact mul_nonneg (np ω) (nonnegative p f w np nf nw ω)

/-- With posterior support probability p, a wrong answer costs three
times a correct answer's gain. Review has zero payoff. -/
theorem accept (p : ℝ) : 0 < p - 3 * (1 - p) ↔ 3 / 4 < p := by
  constructor <;> intro h <;> linarith

/-- If posterior and score differ by at most d, a wrong decision loses
no more than 4d. The premise is pointwise and must be justified separately. -/
theorem regret (p q d : ℝ) (lo : q - p ≤ d) (hi : p - q ≤ d) :
    max 0 (4 * p - 3) - (if 3 / 4 < q then 4 * p - 3 else 0) ≤ 4 * d := by
  rcases le_total 0 (4 * p - 3) with h | h
  · rw [max_eq_right h]
    split <;> linarith
  · rw [max_eq_left h]
    split <;> linarith

end ReadingSupport
