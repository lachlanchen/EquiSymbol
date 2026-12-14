import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.BigOperators.Intervals
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
The weighting of a quotation, the interpretation of its membership score,
and the exact operation of the two scans. These are real-number results.
-/

namespace EquiSymbol.IntervalVotes

/-- Inclusive distance d. The two directional sums use opposite traversal. -/
theorem scans (l r : ℕ → ℕ → ℝ) (s d : ℕ) :
    (∑ i ∈ Finset.range (d+1), (l (s+i) i + r (s+i) (d-i))) =
    (∑ i ∈ Finset.range (d+1), l (s+i) i) +
    ∑ k ∈ Finset.range (d+1), r (s+d-k) k := by
  rw [Finset.sum_add_distrib]
  congr 1
  rw [← Finset.sum_range_reflect (fun k => r (s+d-k) k) (d+1)]
  apply Finset.sum_congr rfl
  intro i hi
  have h := Finset.mem_range.mp hi
  rw [show d+1-1 = d by omega, show s+d-(d-i) = s+i by omega]

theorem strictLog (a x : ℝ) (ha : 0 < a) (hx : 0 < x) (ne : x ≠ a) :
    a * (Real.log x - Real.log a) < x - a := by
  rw [← Real.log_div hx.ne' ha.ne']
  have h := Real.log_lt_sub_one_of_pos (div_pos hx ha) (fun he => ne ((div_eq_one_iff_eq ha.ne').mp he))
  have r := mul_lt_mul_of_pos_left h ha
  rwa [mul_sub, mul_div_cancel₀ _ ha.ne', mul_one] at r

theorem logBound (a x : ℝ) (ha : 0 < a) (hx : 0 < x) :
    a * (Real.log x - Real.log a) ≤ x - a := by
  by_cases h : x = a
  · simp [h]
  exact (strictLog a x ha hx h).le

/-- The positive population has local weight a, the uniform reference b.
Together their binary cross entropy prefers p=a/(a+b) to every other p.
No claim is made that a particular trained network attains this optimum. -/
theorem membership (a b p : ℝ) (ha : 0 < a) (hb : 0 < b)
    (hp : 0 < p) (hp' : p < 1) (ne : p ≠ a/(a+b)) :
    a*Real.log p + b*Real.log (1-p) <
    a*Real.log (a/(a+b)) + b*Real.log (b/(a+b)) := by
  have hz := add_pos ha hb
  have h := strictLog _ _ (div_pos ha hz) hp ne
  have k := logBound _ _ (div_pos hb hz) (sub_pos.mpr hp')
  have h' := mul_lt_mul_of_pos_right h hz
  have k' := mul_le_mul_of_nonneg_right k hz.le
  field_simp only [hz.ne'] at h' k'
  simp only [mul_div_cancel_right₀ _ hz.ne'] at h' k'
  linarith only [h', k']

/-- Log odds of the optimal membership probability give the density ratio. -/
theorem odds (a b : ℝ) (ha : 0 < a) (hb : 0 < b) :
    Real.log ((a/(a+b))/(1-a/(a+b))) = Real.log a - Real.log b := by
  rw [← Real.log_div ha.ne' hb.ne']
  have hz := add_pos ha hb
  have k : 1 - a / (a + b) = b / (a+b) := by
    field_simp
  rw [k, div_div_div_cancel_right₀ hz.ne']

/-- The average is invariant to any global additive shift up to a common
offset, even when comparing quotations of different lengths. -/
theorem shift (n : ℕ) (hn : 0 < (n : ℝ)) (x : ℕ → ℝ) (a : ℝ) :
    (∑ i ∈ Finset.range n, (x i + a))/(n:ℝ) =
    (∑ i ∈ Finset.range n, x i)/(n:ℝ) + a := by
  rw [Finset.sum_add_distrib, Finset.sum_const, Finset.card_range, nsmul_eq_mul,
    add_div, mul_div_cancel_left₀ _ hn.ne']

/-- A finite bound allowing a separate error at each position. -/
theorem lower (n : ℕ) (hn : 0 < (n:ℝ)) (x e : ℕ → ℝ) (a : ℝ)
    (h : ∀ i < n, a-e i ≤ x i) :
    a - (∑ i ∈ Finset.range n, e i)/(n:ℝ) ≤ (∑ i ∈ Finset.range n, x i)/(n:ℝ) := by
  have k := Finset.sum_le_sum (s:=Finset.range n) (fun i hi => h i (Finset.mem_range.mp hi))
  rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_range, nsmul_eq_mul] at k
  have z := div_le_div_of_nonneg_right k hn.le
  rwa [sub_div, mul_div_cancel_left₀ _ hn.ne'] at z

/-- A local margin after averaging the allowed deficits can overcome
a mistaken endpoint model even under absolute numerical error eps. -/
theorem rescue (truth rival a b deficit excess v w eps x y : ℝ)
    (low : a-deficit ≤ v) (high : w ≤ b+excess)
    (gap : 2*(rival-truth) + 4*eps < (a-deficit)-(b+excess))
    (rx : truth+v/2-eps ≤ x) (ry : y ≤ rival+w/2+eps) :
    y < x := by
  linarith

end EquiSymbol.IntervalVotes
