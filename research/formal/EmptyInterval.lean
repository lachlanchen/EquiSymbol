import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.BigOperators.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

/-!
One set of boundary scores, two decisions. Positive real masses correspond
to exponentiated log scores before finite-precision evaluation. A distribution
conditional on a mark cannot in general decide whether to return a mark.
-/
noncomputable section
namespace EquiSymbol.EmptyInterval
open Finset Real
variable {ι : Type}

/-- Adding a single atom preserves the total probability on the finite space. -/
theorem normalization (A : Finset ι) (f : ι → ℝ) (b : ℝ)
    (h : 0 < (∑ i ∈ A, f i) + b) :
    (∑ i ∈ A, f i / ((∑ j ∈ A, f j) + b)) + b / ((∑ j ∈ A, f j) + b) = 1 := by
  rw [← Finset.sum_div, ← add_div, div_self h.ne']

/-- The nonempty ordering does not depend on the competing mass. -/
theorem sameOrder (x y s b : ℝ) (h : 0 < s + b) :
    x / (s+b) ≤ y / (s+b) ↔ x ≤ y := div_le_div_right h

/-- One event may comprise many occurrences. The location term and presence
term are trained together, with the same presence cost for every nonempty event. -/
theorem eventCost (g s b : ℝ) (hg : 0 < g) (hs : 0 < s) (hb : 0 < b) :
    -log (g / (s + b)) = -log (g / s) - log (s / (s + b)) := by
  rw [log_div hg.ne' (add_pos hs hb).ne', log_div hg.ne' hs.ne',
      log_div hs.ne' (add_pos hs hb).ne']
  ring

/-- If b is the absent mass, quoting the best crop pays u times the reward
of correctly withholding. Incorrect decisions have zero reward. -/
theorem quoteRule (a s b u : ℝ) (h : 0 < s + b) :
    b / (s+b) < u * (a / (s+b)) ↔ b < u * a := by
  rw [← mul_div_assoc, div_lt_div_right h]

/-- The choice based on utility uses exactly the logged margin threshold. -/
theorem logRule (a b u : ℝ) (ha : 0 < a) (hb : 0 < b) (hu : 0 < u) :
    b < u * a ↔ -log u < log a - log b := by
  rw [← log_lt_log_iff hb (mul_pos hu ha), log_mul hu.ne' ha.ne']
  constructor <;> intro h <;> linarith

/-- Multiplying the entire visible distribution by a positive constant
corresponds to shifting both endpoint scores on a region. All conditional
probabilities remain identical, including at ties. -/
theorem sameVisible (A : Finset ι) (f : ι → ℝ) (k : ℝ) (hk : 0 < k) (i : ι) :
    k * f i / (∑ j ∈ A, k * f j) = f i / (∑ j ∈ A, f j) := by
  rw [← Finset.mul_sum, mul_div_mul_left _ _ hk.ne']

/-- At any fixed positive background mass, every nonempty finite distribution
with positive best mass has two scales giving opposite decisions.
Every score or decision function of the full normalized visible law has the
same value at both scales. -/
theorem noConditionalRule (A : Finset ι) (f : ι → ℝ) (b : ℝ)
    (winner : ι) (ha : 0 < f winner) (hb : 0 < b) :
    ∃ u v : ℝ, 0 < u ∧ 0 < v ∧ u * f winner < b ∧ b < v * f winner ∧
      (fun i => u * f i / (∑ j ∈ A, u * f j)) =
      (fun i => v * f i / (∑ j ∈ A, v * f j)) := by
  let a := f winner
  have ha' : 0 < a := ha
  have h : 0 < b / a := div_pos hb ha'
  refine ⟨(b/a)/2, 2*(b/a), by linarith, by linarith, ?_, ?_, ?_⟩
  · change b / a / 2 * a < b
    rw [div_mul_eq_mul_div, div_mul_cancel₀ _ ha'.ne']
    linarith
  · change b < 2 * (b / a) * a
    rw [mul_assoc, div_mul_cancel₀ _ ha'.ne']
    linarith
  · funext i
    exact (sameVisible A f _ (by linarith : 0 < b / a / 2) i).trans
      (sameVisible A f _ (by linarith : 0 < 2 * (b/a)) i).symm

/-- Only a difference in the two endpoint errors relative to the empty
score can change the decision. Applied to scores in log units. -/
theorem stableQuote (s b es eb m t : ℝ) (e₁ : -m ≤ es) (e₂ : eb ≤ m)
    (margin : 2*m+t < s-b) : t < (s+es)-(b+eb) := by linarith

theorem stableRefusal (s b es eb m t : ℝ) (e₁ : es ≤ m) (e₂ : -m ≤ eb)
    (margin : s-b ≤ t-2*m) : (s+es)-(b+eb) ≤ t := by linarith

end EquiSymbol.EmptyInterval
