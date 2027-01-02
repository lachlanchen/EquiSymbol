import Mathlib.Data.Real.Basic
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith

/-!
Balance on the time axis of updates, with no assumption that batches have
equal token counts. The last two results apply to one real component of
a varying signal evaluated on a common trajectory.
-/
namespace EquiSymbol.CourseBalance
open Finset

/-- At a nonempty prefix boundary t, for one course of size n, the last
included midpoint is at or before t. The first excluded midpoint is at
or after t. These inequalities also hold at either empty boundary since
0 ≤ t ≤ 1. Equal midpoints may be taken in any order. -/
theorem midpoint (n c t : ℝ) (n_pos : 0 < n) (lo : 0 ≤ t) (hi : t ≤ 1)
    (latest : c > 0 → (2*c-1)/(2*n) ≤ t)
    (next : c < n → t ≤ (2*c+1)/(2*n)) :
    |c - t*n| ≤ 1/2 := by
  have p : 0 < 2*n := by linarith
  apply abs_le.mpr
  constructor
  · by_cases h : c < n
    · have v := (le_div_iff₀ p).mp (next h)
      linarith
    · have v := mul_le_mul_of_nonneg_right hi n_pos.le
      linarith
  · by_cases h : c > 0
    · have v := (div_le_iff₀ p).mp (latest h)
      linarith
    · have v := mul_nonneg lo n_pos.le
      linarith

/-- In four courses the prefix discrepancy for a single course of share p
is at most 1/2+p. Stated after clearing denominators. -/
theorem four (t n a b d c x y z : ℝ) (hn : 0 ≤ n) (other : 0 ≤ a+b+d)
    (hc : |c-t*n| ≤ 1/2) (hx : |x-t*a| ≤ 1/2)
    (hy : |y-t*b| ≤ 1/2) (hz : |z-t*d| ≤ 1/2) :
    2 * |(n+a+b+d)*c - (c+x+y+z)*n| ≤ (n+a+b+d) + 2*n := by
  have h : (n+a+b+d)*c - (c+x+y+z)*n =
      (a+b+d)*(c-t*n) - n*((x-t*a)+(y-t*b)+(z-t*d)) := by ring
  have g : |(x-t*a)+(y-t*b)+(z-t*d)| ≤ 3/2 :=
    (abs_add _ _).trans (add_le_add (abs_add _ _) le_rfl |>.trans (by linarith))
  rw [h]
  have u := abs_sub ( (a+b+d)*(c-t*n)) (n*((x-t*a)+(y-t*b)+(z-t*d)))
  rw [abs_mul, abs_mul, abs_of_nonneg hn, abs_of_nonneg other] at u
  linarith [mul_le_mul_of_nonneg_left hc other, mul_le_mul_of_nonneg_left g hn]

/-- A component of the discrepancy between the assigned gradient and
its fractional contribution when sampled at the same states. -/
theorem partial_summation (n : ℕ) (D f : ℕ → ℝ) (base : D 0 = 0) :
    (∑ i ∈ range n, (D (i+1) - D i)*f i) =
      D n*f n + ∑ i ∈ range n, D (i+1)*(f i-f (i+1)) := by
  induction n with
  | zero => simp [base]
  | succ m ih =>
    rw [sum_range_succ, sum_range_succ, ih]
    ring

/-- At the end of a course the count error is zero. Even for a changing
signal its accumulated linear error is bounded by its total variation
times the extremal prefix discrepancy. This concerns a given trajectory. -/
theorem variation (n : ℕ) (D f : ℕ → ℝ) (B : ℝ)
    (base : D 0 = 0) (last : D n = 0)
    (bounded : ∀ i ∈ range n, |D (i+1)| ≤ B) :
    |∑ i ∈ range n, (D (i+1) - D i)*f i| ≤
      B * ∑ i ∈ range n, |f i-f (i+1)| := by
  rw [partial_summation n D f base, last, zero_mul, zero_add, mul_sum]
  apply (abs_sum_le_sum_abs _ _).trans
  apply sum_le_sum
  intro i hi
  rw [abs_mul]
  exact mul_le_mul_of_nonneg_right (bounded i hi) (abs_nonneg _)

end EquiSymbol.CourseBalance
