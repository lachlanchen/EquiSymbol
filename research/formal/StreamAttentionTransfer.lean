import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Data.Real.Sqrt
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp

/-!
A sufficient condition for a student to reproduce the peak of one teacher head.
The laws here condition on the actual passage positions after quantization.
We never assume the position of maximum attention is an answer.
-/

namespace EquiSymbol.AttentionTransfer

open Finset Real

theorem one_site {p q : ℝ} (hp : 0 < p) (hq : 0 < q) :
    (√p - √q)^2 ≤ p * (log p - log q) - p + q := by
  have x : 0 < √p := sqrt_pos.mpr hp
  have y : 0 < √q := sqrt_pos.mpr hq
  have z := log_le_sub_one_of_pos (div_pos y x)
  rw [log_div y.ne' x.ne', log_sqrt hq.le, log_sqrt hp.le] at z
  have h := mul_le_mul_of_nonneg_left z hp.le
  have alg : p * (√q / √p - 1) = √p * √q - p := by
    rw [mul_sub, mul_one]
    congr 1
    rw [← mul_div_assoc, div_eq_iff x.ne']
    nlinarith [congrArg (fun v : ℝ => v * √q) (sq_sqrt hp.le)]
  rw [alg] at h
  nlinarith [sq_sqrt hp.le, sq_sqrt hq.le]

variable {I : Type} [Fintype I] (p q : I → ℝ)

noncomputable def discrepancy := ∑ i, p i * (log (p i) - log (q i))

theorem square_control (hp : ∀ i, 0 < p i) (hq : ∀ i, 0 < q i)
    (sp : ∑ i, p i = 1) (sq : ∑ i, q i = 1) :
    ∑ i, (√(p i) - √(q i))^2 ≤ discrepancy p q := by
  have h := sum_le_sum (s := univ) (fun i _ => one_site (hp i) (hq i))
  rw [sum_add_distrib, sum_sub_distrib, sp, sq, sub_add_cancel] at h
  exact h

theorem wrong_order {a b u v : ℝ} (h : b ≤ a) (e : u ≤ v) :
    (a - b)^2 ≤ 2 * ((a - u)^2 + (b - v)^2) := by
  have x : (a - b)^2 ≤ ((a - u) - (b - v))^2 := by
    exact pow_le_pow_left (sub_nonneg.mpr h) (by linarith) 2
  nlinarith [sq_nonneg ((a - u) + (b - v))]

theorem preserve (hp : ∀ i, 0 < p i) (hq : ∀ i, 0 < q i)
    (sp : ∑ i, p i = 1) (sq : ∑ i, q i = 1)
    {i j : I} (h : p j < p i)
    (margin : 2 * discrepancy p q < (√(p i) - √(p j))^2) :
    q j < q i := by
  classical
  by_contra! e
  have ne : i ≠ j := fun eq => h.ne (congrArg p eq.symm)
  have part : (√(p i) - √(q i))^2 + (√(p j) - √(q j))^2 ≤ discrepancy p q := by
    apply le_trans _ (square_control p q hp hq sp sq)
    have hsub : ({i, j} : Finset I) ⊆ univ := subset_univ _
    have hh := sum_le_sum_of_subset_of_nonneg (f := fun k => (√(p k) - √(q k))^2)
      hsub (fun k _ _ => sq_nonneg _)
    simpa [ne] using hh
  have z := wrong_order (sqrt_le_sqrt h.le) (sqrt_le_sqrt e)
  linarith

theorem unique_peak (hp : ∀ i, 0 < p i) (hq : ∀ i, 0 < q i)
    (sp : ∑ i, p i = 1) (sq : ∑ i, q i = 1)
    {i : I} {r : ℝ} (top : r < p i)
    (others : ∀ j, j ≠ i → p j ≤ r)
    (margin : 2 * discrepancy p q < (√(p i) - √r)^2) :
    ∀ j, j ≠ i → q j < q i := by
  intro j h
  apply preserve p q hp hq sp sq (lt_of_le_of_lt (others j h) top)
  apply lt_of_lt_of_le margin
  exact pow_le_pow_left (sub_nonneg.mpr (sqrt_le_sqrt top.le))
    (sub_le_sub_left (sqrt_le_sqrt (others j h)) _) 2

end EquiSymbol.AttentionTransfer
