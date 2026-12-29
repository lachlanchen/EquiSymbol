import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
Predictions against later views. Each conditioning event contains a fixed
early view. An event can contain multiple later drawings, and zero entries
of the later optical law are allowed. Logarithms use nats throughout.
-/
noncomputable section
namespace EquiSymbol.EarlyForms

open Finset Real
variable {I Y : Type*} [Fintype I] [Fintype Y]

def average (w : I → ℝ) (t : I → Y → ℝ) (a : Y) := ∑ i, w i * t i a

def CE (p q : Y → ℝ) := ∑ a, p a * (-log (q a))

def excess (p q : Y → ℝ) := CE p q - CE p p

theorem total (w : I → ℝ) (t : I → Y → ℝ)
    (hw : ∑ i, w i = 1) (ht : ∀ i, ∑ a, t i a = 1) :
    ∑ a, average w t a = 1 := by
  unfold average
  rw [sum_comm]
  simp_rw [← mul_sum, ht, mul_one]
  exact hw

theorem conditional (w : I → ℝ) (t : I → Y → ℝ) (q : Y → ℝ) :
    (∑ i, w i * CE (t i) q) = CE (average w t) q := by
  simp only [average, CE, mul_sum, sum_mul, mul_assoc]
  rw [sum_comm]

theorem local_cost (p q : ℝ) (hp : 0 ≤ p) (hq : 0 < q) :
    (√p - √q)^2 ≤ p * (-log q) - p * (-log p) + (q - p) := by
  rcases hp.eq_or_lt with he | hp'
  · subst p
    simp [sq_sqrt hq.le]
  have x := sqrt_pos.mpr hp'
  have y := sqrt_pos.mpr hq
  have b := log_le_sub_one_of_pos (div_pos y x)
  rw [log_div y.ne' x.ne', log_sqrt hq.le, log_sqrt hp] at b
  have b' := mul_le_mul_of_nonneg_left b hp
  have e : p * (√q / √p) = √p * √q := by
    rw [← mul_div_assoc, div_eq_iff x.ne']
    nlinarith only [congrArg (fun u : ℝ => u * √q) (sq_sqrt hp)]
  rw [mul_sub p (√q / √p), e] at b'
  nlinarith only [sq_sqrt hp, sq_sqrt hq.le, b']

variable (p q : Y → ℝ)
variable (hp : ∀ a, 0 ≤ p a) (hq : ∀ a, 0 < q a)
variable (up : ∑ a, p a = 1) (uq : ∑ a, q a = 1)

include hp hq up uq in
theorem root_bound :
    (∑ a, (√(p a) - √(q a))^2) ≤ excess p q := by
  have z := sum_le_sum (s := univ) (fun a _ => local_cost _ _ (hp a) (hq a))
  rw [sum_add_distrib, sum_sub_distrib, sum_sub_distrib, uq, up,
    sub_self, add_zero] at z
  exact z

include hp hq up uq in
theorem optimal :
    CE p p ≤ CE p q := by
  have z := root_bound p q hp hq up uq
  exact sub_nonneg.mp (le_trans (sum_nonneg (fun _ _ => sq_nonneg _)) z)

include hp hq up uq in
theorem coordinate (a : Y) (r : ℝ) (hr : 0 ≤ r) (cost : excess p q ≤ r^2) :
    -r ≤ √(p a) - √(q a) ∧ √(p a) - √(q a) ≤ r := by
  have total' := le_trans (root_bound p q hp hq up uq) cost
  have b : (√(p a) - √(q a))^2 ≤ r^2 :=
    le_trans (single_le_sum (f := fun i => (√(p i) - √(q i))^2)
      (fun _ _ => sq_nonneg _) (mem_univ a)) total'
  constructor <;> nlinarith

/- The later representation can itself be a biased proxy for the printed
    label. A bound on that error is an assumption, separate from fit. -/
include hp hq up uq in
theorem transfer (truth : Y → ℝ) (a b : Y) (r d : ℝ)
    (hr : 0 ≤ r) (cost : excess p q ≤ r^2)
    (yes : √(truth a) - √(p a) ≤ d) (no : √(p b) - √(truth b) ≤ d)
    (gap : 2*(r+d) < √(truth a) - √(truth b)) : q b < q a := by
  have high := (coordinate p q hp hq up uq a r hr cost).2
  have low := (coordinate p q hp hq up uq b r hr cost).1
  by_contra! wrong
  linarith [sqrt_le_sqrt wrong]

/-- Reassigning the late laws within a volume preserves marginal losses
    for anyone who predicts the same distribution for every opening. -/
theorem uninformative (π : Equiv.Perm I) (t : I → Y → ℝ) :
    (∑ i, CE (t (π i)) q) = ∑ i, CE (t i) q :=
  Equiv.sum_comp π (fun i => CE (t i) q)

theorem rename (π : Equiv.Perm Y) :
    CE (p ∘ π) (q ∘ π) = CE p q :=
  Equiv.sum_comp π (fun a => p a * (-log (q a)))

end EquiSymbol.EarlyForms
