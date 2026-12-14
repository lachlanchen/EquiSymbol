import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
Allocation of independent logits. Compare two distributions at a fixed input.
Each direct stamp has its own group. The remaining group has a fixed conditional
law. Positive masses are sufficient for softmax at finite real logits.
-/
noncomputable section
namespace EquiSymbol.Allocation
open Finset

def term (p q : ℝ) := p * Real.log (p / q)

variable {I : Type*} [Fintype I]

/-- The excess log loss of an arbitrary positive categorical law is nonnegative. -/
theorem gibbs (p q : I → ℝ) (hp : ∀ i, 0 < p i) (hq : ∀ i, 0 < q i)
    (same : ∑ i, p i = ∑ i, q i) : 0 ≤ ∑ i, term (p i) (q i) := by
  have h : ∀ i, p i - q i ≤ term (p i) (q i) := by
    intro i
    have a := hp i
    have b := hq i
    have L := mul_le_mul_of_nonneg_left
      (Real.log_le_sub_one_of_pos (div_pos b a)) a.le
    rw [Real.log_div (ne_of_gt b) (ne_of_gt a), mul_sub, mul_sub, mul_div_cancel₀ _ (ne_of_gt a)] at L
    unfold term
    rw [Real.log_div (ne_of_gt a) (ne_of_gt b)]
    linarith
  have H := sum_le_sum (s := univ) (fun i _ => h i)
  rwa [sum_sub_distrib, same, sub_self] at H

/-- A direct row and its target have no residual conditional cost at their own class. -/
theorem own (p : ℝ) (h : 0 < p) : term p p = 0 := by
  simp [term, h.ne']

/-- Splitting the contribution of one tail cell into marginal and conditional terms. -/
theorem split_one {r s x y : ℝ} (hr : 0 < r) (hs : 0 < s)
    (hx : 0 < x) (hy : 0 < y) :
    term (r*x) (s*y) = x * term r s + r * term x y := by
  unfold term
  rw [Real.log_div (mul_pos hr hx).ne' (mul_pos hs hy).ne', Real.log_mul hr.ne' hx.ne',
      Real.log_mul hs.ne' hy.ne', Real.log_div hr.ne' hs.ne', Real.log_div hx.ne' hy.ne']
  ring

/-- The tail contributes the same loss at every feasible allocation of the head mass. -/
theorem split_tail {r s : ℝ} (hr : 0 < r) (hs : 0 < s)
    (x y : I → ℝ) (hx : ∀ i, 0 < x i) (hy : ∀ i, 0 < y i) (h : ∑ i, x i = 1) :
    ∑ i, term (r*x i) (s*y i) = term r s + r * ∑ i, term (x i) (y i) := by
  simp_rw [fun i => split_one hr hs (hx i) (hy i)]
  rw [sum_add_distrib, ← sum_mul, h, one_mul, mul_sum]

variable {H : Type*} [Fintype H]

/-- Given an equal total mass, replacing the candidate head and residual mass
    with their true masses cannot increase loss. -/
theorem optimal (p q : H → ℝ) (hp : ∀ j, 0 < p j) (hq : ∀ j, 0 < q j)
    {r s : ℝ} (hr : 0 < r) (hs : 0 < s)
    (h : (∑ j, p j) + r = (∑ j, q j) + s)
    (x y : I → ℝ) (hx : ∀ i, 0 < x i) (hy : ∀ i, 0 < y i) (hx1 : ∑ i, x i = 1) :
    (∑ j, term (p j) (p j)) + ∑ i, term (r*x i) (r*y i) ≤
    (∑ j, term (p j) (q j)) + ∑ i, term (r*x i) (s*y i) := by
  let a : Option H → ℝ := fun z => z.elim r p
  let b : Option H → ℝ := fun z => z.elim s q
  have ha : ∀ i, 0 < a i := by
    rintro (_|j)
    · exact hr
    · exact hp j
  have hb : ∀ i, 0 < b i := by
    rintro (_|j)
    · exact hs
    · exact hq j
  have ht : ∑ i, a i = ∑ i, b i := by
    rw [Fintype.sum_option, Fintype.sum_option]
    change r + ∑ j, p j = s + ∑ j, q j
    linarith
  have L := gibbs a b ha hb ht
  rw [Fintype.sum_option] at L
  change 0 ≤ term r s + ∑ j, term (p j) (q j) at L
  rw [split_tail hr hr x y hx hy hx1, split_tail hr hs x y hx hy hx1,
      own _ hr, sum_eq_zero (fun j _ => own _ (hp j))]
  linarith

/-- Direct exponential weights yielding the requested normalized head masses. -/
theorem normalizer (p : H → ℝ) (w : I → ℝ) {r : ℝ}
    (h : ∑ j, p j + r = 1) (hr : 0 < r) :
    (∑ j, p j * ((∑ i, w i) / r)) + ∑ i, w i = (∑ i, w i) / r := by
  rw [← sum_mul]
  field_simp
  linear_combination (∑ i, w i) * h

/-- The prescribed row can actually be produced by a finite real logit. -/
theorem realize {p w r : ℝ} (hp : 0 < p) (hw : 0 < w) (hr : 0 < r) :
    Real.exp (Real.log p + Real.log w - Real.log r) / (w / r) = p := by
  rw [Real.exp_sub, Real.exp_add, Real.exp_log hp, Real.exp_log hw, Real.exp_log hr]
  field_simp

/-- A split isolates a new image and incurs no larger optimal residual loss. -/
theorem peel (p q : I → ℝ) (hp : ∀ i, 0 < p i) (hq : ∀ i, 0 < q i)
    (h : (∑ i, p i) = 1) {b c d e : ℝ}
    (hb : 0 < b) (hc : 0 < c) (hd : 0 < d) (he : 0 < e) (hm : b + d = c + e) :
    d * (∑ i, term (p i) (q i)) ≤
    term b c + ∑ i, term (d*p i) (e*q i) := by
  have L := optimal (fun _ : Unit => b) (fun _ => c) (fun _ => hb) (fun _ => hc)
    hd he (by simpa using hm) p q hp hq h
  simpa [split_tail hd hd p q hp hq h, own _ hb, own _ hd] using L

/-- Once an input is fixed, the common normalizer cannot reorder the shared tail. -/
theorem retained_ratio {a b z t : ℝ} (hb : b ≠ 0) (hz : 0 < z) (ht : 0 < t) :
    a / z / (b / z) = a / t / (b / t) := by
  field_simp

/-- Materializing the combined weight is sound before finite-precision rounding. -/
theorem compile (v : I → ℝ) (w : Fin 4 → I → ℝ) (b : Fin 4 → ℝ) :
    (∑ i, v i * ∑ j, w j i) + (∑ j, b j) =
      ∑ j, ((∑ i, v i * w j i) + b j) := by
  simp_rw [mul_sum]
  rw [sum_add_distrib, sum_comm]

end EquiSymbol.Allocation
