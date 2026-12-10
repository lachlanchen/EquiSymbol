import Mathlib

/- Finite identities used by the single-device study. -/
namespace RadialSpaces
open Finset
open scoped BigOperators

theorem hierarchical_total {G S : Type*} [Fintype G] [Fintype S]
    (root : G → ℝ) (slot : G → S → ℝ)
    (hr : ∑ g, root g = 1) (hs : ∀ g, ∑ s, slot g s = 1) :
    ∑ g, ∑ s, root g * slot g s = 1 := by
  simp_rw [← Finset.mul_sum, hs, mul_one]
  exact hr

theorem smoothed_total {S : Type*} [Fintype S] (q counts : S → ℝ)
    (tau n : ℝ) (hq : ∑ s, q s = 1) (hc : ∑ s, counts s = n)
    (h : tau + n ≠ 0) : ∑ s, (tau * q s + counts s) / (tau+n) = 1 := by
  simp_rw [div_eq_mul_inv]
  rw [← Finset.sum_mul, Finset.sum_add_distrib, ← Finset.mul_sum, hq, hc, mul_one]
  exact mul_inv_cancel₀ h

theorem mixture_conditioning (b a qb qa : ℝ) (h : b+a ≠ 0) :
    ((b+a)/2) * ((b*qb+a*qa)/(b+a)) = (b*qb+a*qa)/2 := by
  field_simp
  <;> ring

theorem sequence_half (b a : ℝ) (hb : 0 ≤ b) (ha : 0 ≤ a) :
    max b a / 2 ≤ (b+a)/2 := by
  apply div_le_div_of_nonneg_right _ (by norm_num)
  exact max_le (by linarith) (by linarith)

end RadialSpaces
