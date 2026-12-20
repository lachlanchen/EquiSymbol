import Mathlib.Data.Real.Basic
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/- A soft decision to offer ink and a local mean around the most likely site.
The null weight is part of the denominator. Finite probability statements
are about the actual answers, with no calibration premise. -/
noncomputable section
namespace EquiSymbol.Fovea

variable {I : Type} [DecidableEq I]

def mass (s : Finset I) (p : I → ℝ) := ∑ i ∈ s, p i
def moment (s : Finset I) (p x : I → ℝ) := ∑ i ∈ s, p i * x i

theorem opens (p q : ℝ) (h : p ≤ q) (h' : 1 < 2*p) : 1 ≤ 2*q := by
  linarith

theorem modal (s : Finset I) (p : I → ℝ) (hp : ∀ i, 0 ≤ p i)
    (ht : mass s p ≤ 1) {i j : I} (hi : i ∈ s) (hj : j ∈ s)
    (hne : i ≠ j) (h : 1 < 2*p i) : p j < p i := by
  have hh : p j ≤ ∑ k ∈ s.erase i, p k :=
    Finset.single_le_sum (f := p) (fun k _ => hp k) (Finset.mem_erase.mpr ⟨hne.symm,hj⟩)
  unfold mass at ht
  linarith [Finset.sum_erase_add (f := p) s hi]

theorem others (s : Finset I) (p : I → ℝ) {i : I} (hi : i ∈ s) :
    mass (s.erase i) p = mass s p - p i := by
  unfold mass
  linarith [Finset.sum_erase_add (f := p) s hi]

theorem centred (s : Finset I) (p x : I → ℝ) (i : I) :
    moment s p x - mass s p * x i =
      ∑ j ∈ s.erase i, p j * (x j - x i) := by
  unfold moment mass
  rw [Finset.sum_mul, ← Finset.sum_sub_distrib]
  simp only [← mul_sub]
  by_cases hi : i ∈ s
  · have hz := Finset.sum_erase_add (f := fun j => p j * (x j - x i)) s hi
    simp only [sub_self, mul_zero, add_zero] at hz
    exact hz.symm
  · rw [Finset.erase_eq_of_not_mem hi]

theorem deviation (s : Finset I) (p x : I → ℝ) (hp : ∀ i, 0 ≤ p i)
    {i : I} (hi : i ∈ s) {r : ℝ} (near : ∀ j ∈ s, |x j - x i| ≤ r) :
    |moment s p x - mass s p * x i| ≤ (mass s p - p i) * r := by
  rw [centred, ← others s p hi]
  refine le_trans (Finset.abs_sum_le_sum_abs _ _) ?_
  unfold mass
  rw [Finset.sum_mul]
  apply Finset.sum_le_sum
  intro j hj
  rw [abs_mul, abs_of_nonneg (hp j)]
  exact mul_le_mul_of_nonneg_left (near j (Finset.mem_of_mem_erase hj)) (hp j)

theorem concentration (m p : ℝ) (hm : m ≤ 1) (hp : 0 ≤ p) :
    m - p ≤ m * (1 - p) := by
  nlinarith [mul_nonneg hp (sub_nonneg.mpr hm)]

theorem local_mean (s : Finset I) (p x : I → ℝ) (hp : ∀ i, 0 ≤ p i)
    (ht : mass s p ≤ 1) {i : I} (hi : i ∈ s) (hpos : 0 < p i)
    {r : ℝ} (hr : 0 ≤ r) (near : ∀ j ∈ s, |x j - x i| ≤ r) :
    |moment s p x / mass s p - x i| ≤ r * (1 - p i) := by
  have hm : 0 < mass s p := lt_of_lt_of_le hpos
    (Finset.single_le_sum (f := p) (fun k _ => hp k) hi)
  have h := le_trans (deviation s p x hp hi near)
    (mul_le_mul_of_nonneg_right (concentration _ _ ht (hp i)) hr)
  rw [div_sub' _ _ _ hm.ne', abs_div, abs_of_pos hm, div_le_iff₀ hm]
  linarith

theorem target_bound (s : Finset I) (p x : I → ℝ) (hp : ∀ i, 0 ≤ p i)
    (ht : mass s p ≤ 1) {i : I} (hi : i ∈ s) (h : 1 < 2 * p i)
    (near : ∀ j ∈ s, |x j - x i| ≤ 8) (y : ℝ) :
    |moment s p x / mass s p - y| ≤ |x i - y| + 8 * (1 - p i) := by
  have h' := local_mean s p x hp ht hi (by linarith) (by norm_num : (0:ℝ) ≤ 8) near
  exact le_trans (abs_sub_le _ (x i) _) (by linarith)

theorem reachable (q t i j : ℝ) (e : |q-t| ≤ 5) (hq : |q-i| ≤ 1/2)
    (ht : |t-j| ≤ 1/2) : |i-j| ≤ 6 := by
  rw [abs_le] at *
  constructor <;> linarith

theorem nomination (n : ℝ) (h : |n| ≤ 6) :
    ∃ k ∈ ([-4,-2,0,2,4] : List ℝ), |n-k| ≤ 2 := by
  rw [abs_le] at h
  by_cases a : n ≤ -2
  · exact ⟨-4, by simp, abs_le.mpr (by constructor <;> linarith)⟩
  by_cases b : n ≤ 2
  · exact ⟨0, by simp, abs_le.mpr (by constructor <;> linarith)⟩
  exact ⟨4, by simp, abs_le.mpr (by constructor <;> linarith)⟩

theorem diffuse (q bad : ℝ) (h : 1/2 < q) (h' : q ≤ 1) (hb : bad < q/2) : 1 ≤ 2*q ∧ q - bad > bad ∧ 0 ≤ 1-q := by
  constructor
  · linarith
  constructor <;> linarith

end EquiSymbol.Fovea
