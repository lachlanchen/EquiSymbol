import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! A trust region on the *effect* of a shared update. The two factors can
be large, rescaled, or linearly dependent. All equations are over the reals.
We make no hypothesis on rotations, the evaluation set, or target words.
-/
noncomputable section
open Finset
namespace EquiSymbol.LocalLessons

variable {I J K : Type}
def factor (s : Finset K) (a : I → K → ℝ) (b : K → J → ℝ) (i : I) (j : J) :=
  ∑ k ∈ s, a i k * b k j

def cost (rows : Finset I) (cols : Finset J) (m : I → J → ℝ) :=
  ∑ i ∈ rows, ∑ j ∈ cols, (m i j)^2

def small (rows : Finset I) (cols : Finset J) (s : Finset K)
    (a : I → K → ℝ) (b : K → J → ℝ) :=
  ∑ k ∈ s, ∑ t ∈ s,
    (∑ i ∈ rows, a i k * a i t) * (∑ j ∈ cols, b k j * b t j)

theorem oneEntry (s : Finset K) (a : I → K → ℝ) (b : K → J → ℝ)
    (i : I) (j : J) :
    (factor s a b i j)^2 =
    ∑ k ∈ s, ∑ t ∈ s, (a i k * a i t) * (b k j * b t j) := by
  rw [factor, sq, sum_mul]
  refine sum_congr rfl fun k _ => ?_
  rw [mul_sum]
  refine sum_congr rfl fun t _ => ?_
  ring

theorem reduceRows (rows : Finset I) (s : Finset K)
    (r : I → K → K → ℝ) :
    (∑ i ∈ rows, ∑ k ∈ s, ∑ t ∈ s, r i k t) =
    ∑ k ∈ s, ∑ t ∈ s, ∑ i ∈ rows, r i k t := by
  rw [sum_comm]
  exact sum_congr rfl fun k _ => sum_comm

theorem gram (rows : Finset I) (cols : Finset J) (s : Finset K)
    (a : I → K → ℝ) (b : K → J → ℝ) :
    cost rows cols (factor s a b) = small rows cols s a b := by
  unfold cost small
  simp_rw [oneEntry, reduceRows cols s, reduceRows rows s]
  refine sum_congr rfl fun k _ => sum_congr rfl fun t _ => ?_
  rw [sum_mul]
  refine sum_congr rfl fun i _ => ?_
  rw [mul_sum]

/-- Each of the two rank-two changes has an identity part which cancels. -/
theorem four (e a b c d f g h p : ℝ) :
    (e + (a*b + c*d)) - (e + (f*g + h*p)) =
    a*b + c*d + f*(-g) + h*(-p) := by ring

def applyM (rows : Finset I) (m : I → J → ℝ) (x : I → ℝ) (j : J) :=
  ∑ i ∈ rows, x i * m i j

def energy (s : Finset I) (x : I → ℝ) := ∑ i ∈ s, (x i)^2

theorem nonnegative (s : Finset I) (x : I → ℝ) : 0 ≤ energy s x :=
  sum_nonneg fun _ _ => sq_nonneg _

theorem uniform (rows : Finset I) (cols : Finset J) (m : I → J → ℝ)
    (x : I → ℝ) : energy cols (applyM rows m x) ≤ energy rows x * cost rows cols m := by
  unfold energy cost applyM
  conv_rhs => rw [sum_comm (s := rows), mul_sum]
  exact sum_le_sum fun j _ => sum_mul_sq_le_sq_mul_sq rows x (fun i => m i j)

theorem effect (rows : Finset I) (cols : Finset J) (s : Finset K)
    (a : I → K → ℝ) (b : K → J → ℝ) (x : I → ℝ)
    (u v : I → J → ℝ) (r : ℝ) (h : ∀ i j, u i j - v i j = factor s a b i j)
    (test : small rows cols s a b ≤ r^2) :
    energy cols (fun j => applyM rows u x j - applyM rows v x j) ≤
      energy rows x * r^2 := by
  have d : (fun j => applyM rows u x j - applyM rows v x j) =
      applyM rows (factor s a b) x := by
    funext j
    unfold applyM
    rw [← sum_sub_distrib]
    refine sum_congr rfl fun i _ => ?_
    rw [← mul_sub, h]
  rw [d]
  have f := uniform rows cols (factor s a b) x
  rw [gram] at f
  exact f.trans (mul_le_mul_of_nonneg_left test (nonnegative rows x))

/-- The sum of movements over the coordinate probes is *exactly* the test cost. -/
theorem sharp [DecidableEq I] (rows : Finset I) (cols : Finset J) (s : Finset K)
    (a : I → K → ℝ) (b : K → J → ℝ) :
    (∑ k ∈ rows, energy cols (applyM rows (factor s a b) (fun i => if k = i then 1 else 0))) =
    small rows cols s a b := by
  rw [← gram]
  unfold cost energy
  refine sum_congr rfl fun i hi => sum_congr rfl fun j _ => ?_
  simp [applyM, ite_mul, hi]

end EquiSymbol.LocalLessons
