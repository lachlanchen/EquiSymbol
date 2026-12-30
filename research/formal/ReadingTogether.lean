import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp

/-!
The outcome of a reader is either a bank reply (including decline)
or a particular interval. Quoting is a coarse decision. A location
loss refines it, without labelling which viewing window to trust.
All logs use nats. Targets may vanish on any number of responses.
-/
noncomputable section
namespace EquiSymbol.ReadingTogether

open Finset Real

variable {A W S : Type} [Fintype A] [Fintype W] [Fintype S]

def cost (q p : A → ℝ) := ∑ i, -q i * log (p i)

/-- Refinement of a single coarse response with teacher mass a.
    The conditional probabilities for q are allowed to be zero. -/
theorem refine_cost {a b : ℝ} (hb : 0 < b)
    (q p : A → ℝ) (nq : ∑ i, q i = 1) (hp : ∀ i, 0 < p i) :
    cost (fun i => a * q i) (fun i => b * p i) =
    -a * log b + a * cost q p := by
  unfold cost
  conv_rhs =>
    lhs
    rw [← mul_one (-a * log b), ← nq]
  rw [mul_sum, mul_sum, ← sum_add_distrib]
  apply sum_congr rfl
  intro i _
  rw [log_mul hb.ne' (hp i).ne']
  ring

/-- Decompose a single passage even when its windows have different
    address sets. This is a nested sum on a finite family, with no
    requirement for a global padded array. -/
theorem view_cost {a b : ℝ} (hb : 0 < b)
    (I : W → Type) [∀ w, Fintype (I w)]
    (q p : W → ℝ) (nq : ∑ i, q i = 1) (hp : ∀ i, 0 < p i)
    (f g : (w : W) → I w → ℝ)
    (nf : ∀ w, ∑ i, f w i = 1) (hg : ∀ w i, 0 < g w i) :
    (∑ w, cost (fun i => a * q w * f w i) (fun i => b * p w * g w i)) =
    -a * log b + a * (cost q p + ∑ w, q w * cost (f w) (g w)) := by
  have h : (∑ w, cost (fun i => a * q w * f w i) (fun i => b * p w * g w i)) =
      cost (fun w => a * q w) (fun w => b * p w) +
       a * (∑ w, q w * cost (f w) (g w)) := by
    unfold cost
    rw [mul_sum, ← sum_add_distrib]
    apply sum_congr rfl
    intro w _
    rw [← mul_assoc a (q w)]
    exact refine_cost (mul_pos hb (hp w)) (f w) (g w) (nf w) (hg w)
  rw [h, refine_cost hb q p nq hp]
  ring

/-- Group the rejection routes *within* each model before taking logs. -/
theorem pool_decline {u v s t : ℝ} (hs : 0 < s) (ht : 0 < t)
    (hu : 0 ≤ u) (hv : 0 ≤ v) :
    -(u+v) * log (s+t) ≤ -u * log s + -v * log t := by
  have a := mul_le_mul_of_nonneg_left (log_le_log hs (le_add_of_nonneg_right ht.le)) hu
  have b := mul_le_mul_of_nonneg_left (log_le_log ht (le_add_of_nonneg_left hs.le)) hv
  linarith

/-- A scalar inequality valid also at a zero teacher probability. -/
theorem root_bound {p q : ℝ} (hp : 0 < p) (hq : 0 ≤ q) :
    (√q - √p)^2 ≤ q * (log q - log p) + p - q := by
  rcases hq.eq_or_lt with e | h
  · rw [← e]
    simpa using (sq_sqrt hp.le).le
  have a := log_le_sub_one_of_pos (div_pos (sqrt_pos.2 hp) (sqrt_pos.2 h))
  rw [log_div (sqrt_pos.2 hp).ne' (sqrt_pos.2 h).ne', log_sqrt hp.le, log_sqrt h.le] at a
  have b := mul_le_mul_of_nonneg_left a (show 0 ≤ 2*q by positivity)
  have c : 2*q*(√p/√q-1)=2*√p*√q-2*q := by
    field_simp [ne_of_gt (sqrt_pos.2 h)]
    nlinarith [congrArg (fun r => 2*√p*r) (sq_sqrt h.le)]
  rw [c] at b
  nlinarith [sq_sqrt hp.le,sq_sqrt h.le]

/-- The excess of the full objective bounds a metric on the actual
    response space. A coarse objective cannot give this bound for addresses. -/
theorem regret (q p : A → ℝ) (hq : ∀ i, 0 ≤ q i) (hp : ∀ i, 0 < p i)
    (nq : ∑ i, q i = 1) (np : ∑ i, p i = 1) :
    (∑ i, (√(q i) - √(p i))^2) ≤ cost q p - cost q q := by
  have h := sum_le_sum (s := univ) (fun i _ => root_bound (hp i) (hq i))
  refine h.trans ?_
  rw [sum_sub_distrib, sum_add_distrib, np, nq, add_sub_cancel_right]
  unfold cost
  rw [← sum_sub_distrib]
  apply sum_le_sum
  intro i _
  exact le_of_eq (by ring)

/-- No rival can overtake a teacher response whose square-root gap
    is certified by the entire cross-entropy regret. -/
theorem retain_pair (q p : A → ℝ) (hq : ∀ i, 0 ≤ q i) (hp : ∀ i, 0 < p i)
    (nq : ∑ i, q i = 1) (np : ∑ i, p i = 1)
    (a b : A) (gap : q b < q a)
    (small : 2*(cost q p - cost q q) < (√(q a) - √(q b))^2) : p b < p a := by
  classical
  by_contra! h
  have d := Real.sqrt_le_sqrt h
  have e := Real.sqrt_le_sqrt gap.le
  have ne : a ≠ b := by rintro rfl; exact (lt_irrefl _ gap)
  let f := fun i => (√(q i) - √(p i))^2
  have z : f a + f b ≤ cost q p - cost q q := by
    have r : ({a,b} : Finset A) ⊆ univ := subset_univ _
    have y := sum_le_sum_of_subset_of_nonneg (f := f) r (fun _ _ _ => sq_nonneg _)
    rw [sum_pair ne] at y
    exact y.trans (regret q p hq hp nq np)
  dsimp only [f] at z
  have k : (√(q a)-√(q b))^2 ≤
      ((√(q a)-√(p a))-(√(q b)-√(p b)))^2 :=
    by rw [sq, sq]; exact mul_self_le_mul_self (by linarith) (by linarith)
  nlinarith [sq_nonneg ((√(q a)-√(p a))+(√(q b)-√(p b)))]

end EquiSymbol.ReadingTogether
