import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith

/-!
For a finite calibration population compare all ways of putting a weight
of at most B on a passage. The supporting level can be any real number.
The empirical application uses B = 2 / n and a median of per-passage losses.
-/

namespace RetainedAnswers

variable {ι : Type*} (I : Finset ι)

def cost (p d : ι → ℝ) : ℝ := ∑ i ∈ I, p i * d i

noncomputable def upper (d : ι → ℝ) (B t : ℝ) : ℝ :=
  t + B * ∑ i ∈ I, max (d i - t) 0

theorem centred (p d : ι → ℝ) (h : ∑ i ∈ I, p i = 1) (t : ℝ) :
    cost I p d = t + ∑ i ∈ I, p i * (d i - t) := by
  simp_rw [mul_sub]
  rw [Finset.sum_sub_distrib, ← Finset.sum_mul, h, one_mul]
  unfold cost
  linarith

theorem one {p B : ℝ} (h : 0 ≤ p) (k : p ≤ B) (x : ℝ) :
    p * x ≤ B * max x 0 := by
  exact (mul_le_mul_of_nonneg_left (le_max_left x 0) h).trans
    (mul_le_mul_of_nonneg_right k (le_max_right x 0))

theorem upper_bound (p d : ι → ℝ) {B : ℝ}
    (hs : ∑ i ∈ I, p i = 1)
    (hp : ∀ i ∈ I, 0 ≤ p i ∧ p i ≤ B) (t : ℝ) :
    cost I p d ≤ upper I d B t := by
  rw [centred I p d hs t, upper, Finset.mul_sum]
  exact add_le_add_left (Finset.sum_le_sum fun i hi =>
    one (hp i hi).1 (hp i hi).2 (d i - t)) t

theorem sharp (p d : ι → ℝ) {B : ℝ} (t : ℝ)
    (hs : ∑ i ∈ I, p i = 1)
    (hi : ∀ i ∈ I, t < d i → p i = B)
    (lo : ∀ i ∈ I, d i < t → p i = 0) :
    cost I p d = upper I d B t := by
  rw [centred I p d hs t, upper, Finset.mul_sum]
  congr 1
  refine Finset.sum_congr rfl fun i h => ?_
  rcases lt_trichotomy (d i) t with e | e | e
  · rw [lo i h e, max_eq_right (sub_nonpos.mpr e.le), zero_mul, mul_zero]
  · rw [e, sub_self, max_self, mul_zero, mul_zero]
  · rw [hi i h e, max_eq_left (sub_nonneg.mpr e.le)]

theorem maximizer (p q d : ι → ℝ) {B : ℝ} (t : ℝ)
    (hs : ∑ i ∈ I, p i = 1)
    (hi : ∀ i ∈ I, t < d i → p i = B)
    (lo : ∀ i ∈ I, d i < t → p i = 0)
    (hq : ∑ i ∈ I, q i = 1)
    (bound : ∀ i ∈ I, 0 ≤ q i ∧ q i ≤ B) :
    cost I q d ≤ cost I p d := by
  rw [sharp I p d t hs hi lo]
  exact upper_bound I q d hq bound t

theorem ordered (p d e : ι → ℝ) (hp : ∀ i ∈ I, 0 ≤ p i)
    (h : ∀ i ∈ I, d i ≤ e i) : cost I p d ≤ cost I p e :=
  Finset.sum_le_sum fun i hi => mul_le_mul_of_nonneg_left (h i hi) (hp i hi)

end RetainedAnswers
