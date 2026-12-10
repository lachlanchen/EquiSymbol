import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic

namespace TenfoldTilt
open scoped BigOperators

/-- The softmax normalizer after bounded multiplicative reweighting. -/
theorem normalizer_interval {ι : Type*} [Fintype ι] (p w : ι → ℝ)
    (prob : ∀ i, 0 ≤ p i) (one : ∑ i, p i = 1) (l u : ℝ)
    (lo : ∀ i, l ≤ w i) (hi : ∀ i, w i ≤ u) :
    l ≤ ∑ i, p i * w i ∧ ∑ i, p i * w i ≤ u := by
  constructor
  · calc
      l = (∑ i, p i) * l := by rw [one, one_mul]
      _ = ∑ i, p i * l := Finset.sum_mul ..
      _ ≤ ∑ i, p i * w i := Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (lo i) (prob i)
  · calc
      ∑ i, p i * w i ≤ ∑ i, p i * u :=
        Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (hi i) (prob i)
      _ = (∑ i, p i) * u := (Finset.sum_mul ..).symm
      _ = u := by rw [one, one_mul]

/-- Every positive leaf has multiplicative error bounded on both sides. -/
theorem relative_interval (w z l u : ℝ) (hl : 0 < l)
    (wl : l ≤ w) (wu : w ≤ u) (zl : l ≤ z) (zu : z ≤ u) :
    l / u ≤ w / z ∧ w / z ≤ u / l := by
  have hz : 0 < z := lt_of_lt_of_le hl zl
  have hu : 0 < u := lt_of_lt_of_le hz zu
  constructor
  · apply (div_le_div_iff₀ hu hz).2
    exact le_trans (mul_le_mul_of_nonneg_left zu hl.le)
      (mul_le_mul_of_nonneg_right wl hu.le)
  · apply (div_le_div_iff₀ hz hl).2
    exact le_trans (mul_le_mul_of_nonneg_right wu hl.le)
      (mul_le_mul_of_nonneg_left zl hu.le)

/-- A strict teacher gap survives when the proposed multipliers cannot bridge it. -/
theorem retains_order (a b wa wb l u z : ℝ) (ha : 0 ≤ a) (hb : 0 ≤ b)
    (hz : 0 < z) (hla : l ≤ wa) (hub : wb ≤ u) (gap : b * u < a * l) :
    b * wb / z < a * wa / z := by
  apply div_lt_div_of_pos_right _ hz
  exact lt_of_le_of_lt (mul_le_mul_of_nonneg_left hub hb)
    (lt_of_lt_of_le gap (mul_le_mul_of_nonneg_left hla ha))

end TenfoldTilt
#print axioms TenfoldTilt.normalizer_interval
#print axioms TenfoldTilt.relative_interval
#print axioms TenfoldTilt.retains_order
