import Mathlib.Data.Fintype.Order
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum

/-!
A detector exports class evidence at a location. We can observe the evidence
with a detector that saw the training image and with one that omitted it.
Only a common coordinate system is assumed. No independence of the paired
observations is required for the finite diagnostics.
-/
noncomputable section
namespace EquiSymbol.DetectorTransfer
open Finset

variable {C : Type} [Fintype C] [DecidableEq C]

def loss (p q : C → ℝ) := ∑ i, (q i - p i)^2

def drift (target seen fresh : C → ℝ) :=
  2 * ∑ i, (seen i - target i) * (fresh i - seen i)

def atom (i : C) (j : C) : ℝ := if j = i then 1 else 0

def risk (p q : C → ℝ) := ∑ i, p i * loss (atom i) q

omit [DecidableEq C] in
theorem nonnegative (p q : C → ℝ) : 0 ≤ loss p q := by
  unfold loss
  exact sum_nonneg fun i _ => sq_nonneg _

omit [DecidableEq C] in
theorem self (p : C → ℝ) : loss p p = 0 := by
  simp [loss]

omit [DecidableEq C] in
theorem split_loss (p u v : C → ℝ) :
    loss p v = loss p u + loss u v + drift p u v := by
  unfold loss drift
  rw [mul_sum, ← sum_add_distrib, ← sum_add_distrib]
  exact sum_congr rfl fun i _ => by ring

theorem point_loss (q : C → ℝ) (t : C) :
    loss (atom t) q = (∑ i, (q i)^2) + 1 - 2 * q t := by
  calc
    _ = ∑ i, ((q i)^2 + (if i = t then 1 - 2 * q t else 0)) := by
      refine sum_congr rfl ?_
      intro i _
      by_cases h : i = t
      · subst i; simp [atom]; ring
      · simp [atom,h]
    _ = _ := by rw [sum_add_distrib]; simp; ring

theorem expected (p q : C → ℝ) (h : ∑ i, p i = 1) :
    risk p q = (∑ i, (q i)^2) + 1 - 2 * ∑ i, p i * q i := by
  unfold risk
  simp_rw [point_loss, mul_sub]
  rw [sum_sub_distrib, ← sum_mul, h, one_mul, mul_sum]
  congr 1
  exact sum_congr rfl fun i _ => by ring

/-- On a fixed conditioning event the calibration penalty is exactly squared drift
when the in-sample prediction equals its own conditional distribution. -/
theorem excess (p q : C → ℝ) (h : ∑ i, p i = 1) :
    risk p q - risk p p = loss p q := by
  rw [expected p q h, expected p p h]
  calc
    _ = (∑ i, (q i)^2) + (∑ i, (p i)^2) - 2 * ∑ i, p i * q i := by
      simp_rw [← pow_two]; ring
    _ = _ := by
      rw [mul_sum, ← sum_add_distrib, ← sum_sub_distrib]
      exact sum_congr rfl fun i _ => by ring

theorem proper (p q : C → ℝ) (h : ∑ i, p i = 1) : risk p p ≤ risk p q := by
  have := nonnegative p q
  linarith [excess p q h]

theorem two_sites (p q : C → ℝ) (i j : C) (h : i ≠ j) :
    (q i - p i)^2 + (q j - p j)^2 ≤ loss p q := by
  let f : C → ℝ := fun k => (q k - p k)^2
  calc
    _ = ∑ k ∈ ({i,j} : Finset C), f k := by simp [f,h]
    _ ≤ _ := sum_le_sum_of_subset_of_nonneg (subset_univ _) (fun _ _ _ => sq_nonneg _)

/-- A deterministic change of winner costs squared displacement.
Other labels can only increase the necessary movement. -/
theorem displacement (p q : C → ℝ) (i j : C) :
    ((p i - p j) - (q i - q j))^2 ≤ 2 * loss p q := by
  by_cases h : i = j
  · subst j; simp [nonnegative]
  have d := two_sites p q i j h
  nlinarith [sq_nonneg ((q i - p i) + (q j - p j))]

theorem reversal (p q : C → ℝ) (i j : C) (a : p j ≤ p i) (b : q i ≤ q j) :
    (p i - p j)^2 ≤ 2 * loss p q := by
  apply le_trans _ (displacement p q i j)
  nlinarith [mul_nonneg (sub_nonneg.mpr a) (sub_nonneg.mpr b), sq_nonneg (q i-q j)]

theorem stable (p q : C → ℝ) (i j : C) (a : p j ≤ p i)
    (m : 2 * loss p q < (p i - p j)^2) : q j < q i := by
  by_contra! h
  exact (not_le.mpr m) (reversal p q i j a h)

/-- The constant 2 is attained with just two possible symbols. -/
theorem sharp :
    let p := fun i : Bool => if i then (1 : ℝ) else 0
    let q := fun _ : Bool => (1 : ℝ) / 2
    (p true - p false)^2 = 2 * loss p q := by
  have bool_set : (univ : Finset Bool) = {true,false} := by decide
  norm_num [loss,bool_set]

theorem hit_penalty (q : C → ℝ) (i j : C) (h : i ≠ j) (b : q i ≤ q j) :
    1 ≤ 2 * loss (atom i) q := by
  have d := reversal (atom i) q i j (by simp [atom,Ne.symm h]) b
  simpa [atom,Ne.symm h] using d

theorem regret (p q : C → ℝ) (i j : C) (hp : ∑ k, p k = 1)
    (a : p j ≤ p i) (b : q i ≤ q j) :
    (p i - p j)^2 ≤ 2 * (risk p q - risk p p) := by
  rw [excess p q hp]
  exact reversal p q i j a b

omit [DecidableEq C] in
/-- Exact pooled diagnostic for any paired detector outputs and any target.
The signed residual term cannot be dropped for finite fits. -/
theorem paired {T : Type} [Fintype T] (p u v : T → C → ℝ) :
    (∑ t, loss (p t) (v t)) - (∑ t, loss (p t) (u t)) =
    (∑ t, loss (u t) (v t)) + ∑ t, drift (p t) (u t) (v t) := by
  rw [← sum_sub_distrib, ← sum_add_distrib]
  refine sum_congr rfl ?_
  intro t _
  linarith [split_loss (p t) (u t) (v t)]

omit [DecidableEq C] in
theorem cancellation (p u v : C → ℝ) :
    drift p u v + drift p v u = -2 * loss u v := by
  unfold drift loss
  rw [mul_sum, mul_sum, mul_sum, ← sum_add_distrib]
  exact sum_congr rfl fun i _ => by ring

end EquiSymbol.DetectorTransfer
