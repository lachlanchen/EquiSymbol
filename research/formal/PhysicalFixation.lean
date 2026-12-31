import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp

noncomputable section
open Finset Real

namespace EquiSymbol.PhysicalFixation

variable {ι : Type} [Fintype ι]

/-- Contribution of the window after the annotated point is revealed. -/
def updated (p k : ι → ℝ) (z : ℝ) (i : ι) := p i * k i / z

theorem normalized (p k : ι → ℝ) (z : ℝ)
    (h : 0 < z) (hz : ∑ i, p i * k i = z) : ∑ i, updated p k z i = 1 := by
  unfold updated
  rw [← sum_div, hz, div_self h.ne']

/-- Fixed assignment loss equals the location loss plus its posterior penalty.
    The entropy of the teacher has been subtracted on both sides. -/
theorem decompose (p k q : ι → ℝ) (z : ℝ)
    (hp : ∀ i, 0 < p i) (hk : ∀ i, 0 < k i) (h : 0 < z)
    (unit : ∑ i, q i = 1) :
    ∑ i, q i * (log (q i) - log (p i) - log (k i)) =
      -log z + ∑ i, q i * (log (q i) - log (updated p k z i)) := by
  have e : -log z = ∑ i, q i * (-log z) := by rw [← sum_mul, unit, one_mul]
  rw [e, ← sum_add_distrib]
  apply sum_congr rfl
  intro i _
  rw [updated, log_div (mul_pos (hp i) (hk i)).ne' h.ne',
    log_mul (hp i).ne' (hk i).ne']
  ring

theorem likelihood_bound (p k q : ι → ℝ) (z : ℝ)
    (hp : ∀ i, 0 < p i) (hk : ∀ i, 0 < k i) (hq : ∀ i, 0 < q i)
    (h : 0 < z) (hz : ∑ i, p i * k i = z) (unit : ∑ i, q i = 1) :
    -log z ≤ ∑ i, q i * (log (q i) - log (p i) - log (k i)) := by
  rw [decompose p k q z hp hk h unit]
  have point (i : ι) : q i - updated p k z i ≤
      q i * (log (q i) - log (updated p k z i)) := by
    have hi : 0 < updated p k z i := div_pos (mul_pos (hp i) (hk i)) h
    have e := log_le_sub_one_of_pos (div_pos hi (hq i))
    rw [log_div hi.ne' (hq i).ne'] at e
    have a := mul_le_mul_of_nonneg_left e (hq i).le
    rw [mul_sub (q i) (updated p k z i / q i) 1, mul_div_cancel₀ _ (hq i).ne', mul_one] at a
    nlinarith only [a]
  have ok := sum_le_sum (s := univ) fun i _ => point i
  rw [sum_sub_distrib, unit, normalized p k z h hz, sub_self] at ok
  exact le_add_of_nonneg_right ok

/-- Probability mass can move freely between windows hitting the same point. -/
theorem same_point (a b c d k : ℝ) (h : a + b = c + d) :
    a * k + b * k = c * k + d * k := by rw [← add_mul, ← add_mul, h]

/-- A good probed point has indicator g=1. Let u flag unprobed points.
    For a poor probed point the response k must be bounded by c.
    This sufficient condition reaches the actual strict nomination threshold. -/
theorem majority (p k g u : ι → ℝ) (c : ℝ)
    (hc : c < 1) (hp : ∀ i, 0 ≤ p i) (one : ∑ i, p i = 1)
    (envelope : ∀ i, k i ≤ c + (1-c) * (g i + u i))
    (test : c + (1-c) * (1/2 + ∑ i, p i * u i) < ∑ i, p i * k i) :
    1/2 < ∑ i, p i * g i := by
  have upper : ∑ i, p i * k i ≤ c + (1-c) *
      ((∑ i, p i * g i) + ∑ i, p i * u i) := by
    calc
      _ ≤ ∑ i, (p i * c + (1-c) * (p i * g i + p i * u i)) := by
        apply sum_le_sum
        intro i _
        convert mul_le_mul_of_nonneg_left (envelope i) (hp i) using 1
        ring
      _ = _ := by
        rw [sum_add_distrib, ← sum_mul, one, one_mul, ← mul_sum, sum_add_distrib]
  have h := lt_of_lt_of_le test upper
  exact lt_of_add_lt_add_right (lt_of_mul_lt_mul_left (lt_of_add_lt_add_left h)
    (sub_nonneg.mpr hc.le))

/-- The threshold cannot be lowered with only the tail mass and the envelope. -/
theorem half_tie (u c : ℝ) :
    (1/2 : ℝ) * 1 + u * 1 + (1/2-u) * c = c + (1-c) * (1/2 + u) := by ring

end EquiSymbol.PhysicalFixation
