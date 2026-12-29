import Mathlib.Data.Real.Basic
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.LinearCombination

/-!
A physical mark can be split across vision cells, or sent nowhere.
All statements concern real arithmetic before projection to a machine format.
-/
noncomputable section
namespace EquiSymbol.MarkTransfer
open Finset

variable {I J : Type*}

def message (t f r : ℝ) : ℝ := (f - r*t)/(1+t)

def error (A : Finset I) (a p : I → ℝ) (r z : ℝ) : ℝ :=
  z^2 + ∑ i ∈ A, a i * (p i - r - z)^2

theorem weighted (t f r : ℝ) (ht : 0 ≤ t) :
    (1+t)*message t f r = f-r*t := by
  have h : 1+t ≠ 0 := by linarith
  unfold message
  field_simp

theorem uniform (A : Finset I) (a : I → ℝ) (r : ℝ) :
    message (∑ i ∈ A, a i) (∑ i ∈ A, a i*r) r = 0 := by
  unfold message
  rw [← sum_mul, mul_comm _ r, sub_self, zero_div]

theorem centered (B : Finset J) (t f : J → ℝ) (r : ℝ)
    (ht : ∀ j ∈ B, 0 ≤ t j)
    (hr : ∑ j ∈ B, f j = r * ∑ j ∈ B, t j) :
    ∑ j ∈ B, (1 + t j)*message (t j) (f j) r = 0 := by
  rw [sum_congr rfl (fun j hj => weighted (t j) (f j) r (ht j hj))]
  rw [sum_sub_distrib, ← mul_sum, hr, sub_self]

theorem bounded (t f r : ℝ) (ht : 0 ≤ t) (hf : 0 ≤ f) (hft : f ≤ t)
    (hr : 0 ≤ r) (hr1 : r ≤ 1) :
    -1 < message t f r ∧ message t f r < 1 := by
  have h := weighted t f r ht
  have h1 := mul_nonneg hr ht
  have h2 := mul_nonneg (sub_nonneg.mpr hr1) ht
  have hp : 0 < 1+t := by linarith
  constructor
  · apply lt_of_mul_lt_mul_left _ hp.le
    linarith
  · apply lt_of_mul_lt_mul_left _ hp.le
    linarith

theorem expand (A : Finset I) (a p : I → ℝ) (r z : ℝ) :
    error A a p r z = error A a p r 0 +
      (1 + ∑ i ∈ A, a i)*z^2 - 2*z*((∑ i ∈ A, a i*p i) - r*∑ i ∈ A, a i) := by
  have h : ∑ i ∈ A, a i*(p i-r-z)^2 =
      ∑ i ∈ A, (a i*(p i-r-0)^2 + a i*z^2 - 2*z*(a i*p i - r*a i)) := by
    apply sum_congr rfl
    intro i _
    ring
  unfold error
  rw [h, sum_sub_distrib, sum_add_distrib, ← sum_mul, ← mul_sum, sum_sub_distrib,
      ← mul_sum]
  ring

/-- An exact optimality certificate. A different message strictly increases
the local error, including at a cell with no ink. -/
theorem square_gap (A : Finset I) (a p : I → ℝ) (r t f z : ℝ)
    (ht : t = ∑ i ∈ A, a i) (hf : f = ∑ i ∈ A, a i*p i) (hn : 0 ≤ t) :
    error A a p r z - error A a p r (message t f r) =
      (1 + t)*(z-message t f r)^2 := by
  rw [expand A a p r z, expand A a p r (message t f r), ← ht, ← hf,
      ← weighted t f r hn]
  ring

theorem unique (A : Finset I) (a p : I → ℝ) (r t f z : ℝ)
    (ht : t = ∑ i ∈ A, a i) (hf : f = ∑ i ∈ A, a i*p i) (hn : 0 ≤ t)
    (hz : z ≠ message t f r) :
    error A a p r (message t f r) < error A a p r z := by
  rw [← sub_pos, square_gap A a p r t f z ht hf hn]
  exact mul_pos (by linarith) (sq_pos_of_ne_zero (sub_ne_zero.mpr hz))

theorem cell_energy (A : Finset I) (a p : I → ℝ) (r t f : ℝ)
    (ht : t = ∑ i ∈ A, a i) (hf : f = ∑ i ∈ A, a i*p i)
    (ha : ∀ i ∈ A, 0 ≤ a i) :
    (1 + t)*(message t f r)^2 ≤ ∑ i ∈ A, a i*(p i-r)^2 := by
  have hn : 0 ≤ t := ht.symm ▸ sum_nonneg ha
  have h := square_gap A a p r t f 0 ht hf hn
  rw [zero_sub, neg_sq] at h
  have he : 0 ≤ error A a p r (message t f r) :=
    add_nonneg (sq_nonneg _) (sum_nonneg (fun i hi => mul_nonneg (ha i hi) (sq_nonneg _)))
  have h0 : error A a p r 0 = ∑ i ∈ A, a i*(p i-r)^2 := by simp [error]
  linarith

/-- No centered signal can carry more squared energy than the visible
Bernoulli variance. This applies to fractional, overlapping observations. -/
theorem energy (B : Finset J) (t f : J → ℝ) (r : ℝ)
    (ht : ∀ j ∈ B, 0 ≤ t j)
    (hf : ∀ j ∈ B, 0 ≤ f j)
    (hle : ∀ j ∈ B, f j ≤ t j)
    (hr : ∑ j ∈ B, f j = r * ∑ j ∈ B, t j) :
    ∑ j ∈ B, (1 + t j)*(message (t j) (f j) r)^2 ≤
      r*(1-r)*∑ j ∈ B, t j := by
  have local_bound : ∀ j ∈ B, (1 + t j)*(message (t j) (f j) r)^2 ≤
      f j*(1-2*r) + t j*r^2 := by
    intro j hj
    set m := message (t j) (f j) r
    have h : (1 + t j)*m = f j-r*t j := weighted _ _ _ (ht j hj)
    have eq :
        f j*(1-2*r)+t j*r^2 - (1+t j)*m^2 =
        m^2 + f j*(1-r-m)^2 + (t j-f j)*(r+m)^2 := by
      linear_combination -2*m*h
    exact sub_nonneg.mp (eq.symm ▸ add_nonneg
      (add_nonneg (sq_nonneg _) (mul_nonneg (hf j hj) (sq_nonneg _)))
      (mul_nonneg (sub_nonneg.mpr (hle j hj)) (sq_nonneg _)))
  apply le_trans (sum_le_sum local_bound)
  rw [sum_add_distrib, ← sum_mul, ← sum_mul, hr]
  exact le_of_eq (by ring)

theorem area_bound (B : Finset J) (t f : J → ℝ) (r : ℝ)
    (ht : ∀ j ∈ B, 0 ≤ t j) (hf : ∀ j ∈ B, 0 ≤ f j)
    (hle : ∀ j ∈ B, f j ≤ t j)
    (hr : ∑ j ∈ B, f j = r * ∑ j ∈ B, t j) :
    ∑ j ∈ B, (1 + t j)*(message (t j) (f j) r)^2 ≤
      (∑ j ∈ B, t j) / 4 := by
  apply le_trans (energy B t f r ht hf hle hr)
  nlinarith [mul_nonneg (sq_nonneg (r-1/2)) (sum_nonneg ht)]

end EquiSymbol.MarkTransfer
