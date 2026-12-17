import Mathlib.Data.Fintype.BigOperators
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/- The training-only order forecast. All coordinates belong to one source page. -/
noncomputable section
namespace EquiSymbol.DrawingOrder
open Finset

variable {I J A : Type*} [Fintype I] [Fintype J] [Fintype A]

def dist2 (p x : I → ℝ) := ∑ i, (p i - x i)^2

theorem nonneg (p x : I → ℝ) : 0 ≤ dist2 p x :=
  sum_nonneg fun i _ ↦ sq_nonneg (p i - x i)

theorem split (p x y : I → ℝ) :
    2 * (dist2 p x + dist2 p y) =
    dist2 x y + 4 * dist2 p (fun i ↦ (x i + y i) / 2) := by
  unfold dist2
  rw [← sum_add_distrib, mul_sum, mul_sum, ← sum_add_distrib]
  apply sum_congr rfl
  intros
  ring

variable [DecidableEq I]

def point (u : I) (i : I) : ℝ := if i = u then 1 else 0

theorem separation (u v : I) (h : u ≠ v) : dist2 (point u) (point v) = 2 := by
  have sq (i : I) : (point u i - point v i)^2 = point u i + point v i := by
    by_cases hu : i = u
    · subst i
      simp [point, h]
    by_cases hv : i = v
    · subst i
      simp [point, hu]
    simp [point, hu, hv]
  unfold dist2
  simp_rw [sq]
  rw [sum_add_distrib]
  simp [point]
  norm_num

/- All aliases matter, even when the key is repeated. -/
def pool (name : A → I) (mass : A → ℝ) (i : I) :=
  ∑ a, if name a = i then mass a else 0

theorem total (name : A → I) (mass : A → ℝ) :
    ∑ i, pool name mass i = ∑ a, mass a := by
  unfold pool
  rw [sum_comm]
  simp

theorem projected (name : A → I) (mass : A → ℝ) (f : I → ℝ) :
    ∑ i, pool name mass i * f i = ∑ a, mass a * f (name a) := by
  unfold pool
  simp_rw [sum_mul]
  rw [sum_comm]
  simp [ite_mul]

def cost (pred : J → I → ℝ) (target : J → I) :=
  ∑ j, dist2 (pred j) (point (target j))

theorem margin (pred : J → I → ℝ) (u v : J → I) :
    (∑ j, if u j = v j then (0 : ℝ) else 1) ≤ cost pred u + cost pred v := by
  unfold cost
  rw [← sum_add_distrib]
  apply sum_le_sum
  intro j _
  split
  · exact add_nonneg (nonneg _ _) (nonneg _ _)
  · rename_i h
    have a := split (pred j) (point (u j)) (point (v j))
    rw [separation _ _ h] at a
    linarith [nonneg (pred j) (fun i ↦ (point (u j) i + point (v j) i)/2)]

theorem prefer (pred : J → I → ℝ) (u v : J → I)
    (apart : 2 ≤ ∑ j, if u j = v j then (0 : ℝ) else 1)
    (low : cost pred u < 1) : cost pred u < cost pred v := by
  linarith [margin pred u v]

theorem no_order (p : I → ℝ) (u v : I) (h : u ≠ v) :
    1 ≤ dist2 p (point u) + dist2 p (point v) := by
  have a := split p (point u) (point v)
  rw [separation _ _ h] at a
  linarith [nonneg p (fun i ↦ (point u i + point v i)/2)]

theorem tight (u v : I) (h : u ≠ v) :
    let p := fun i ↦ (point u i + point v i) / 2
    dist2 p (point u) + dist2 p (point v) = 1 := by
  let p := fun i ↦ (point u i + point v i) / 2
  have a := split p (point u) (point v)
  have z : dist2 p p = 0 := by simp [dist2]
  change 2 * (dist2 p (point u) + dist2 p (point v)) =
      dist2 (point u) (point v) + 4 * dist2 p p at a
  rw [separation _ _ h, z] at a
  change dist2 p (point u) + dist2 p (point v) = 1
  linarith

end EquiSymbol.DrawingOrder
