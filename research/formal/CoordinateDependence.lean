import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Algebra.BigOperators.Ring
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum

/-!
# Which coordinate interactions can affect the best glyph?

D is the signed change between two joint grids with the same marginals.
Each cell includes the probability of entering the grid. All scores outside
the grid (including the blank) remain fixed. No independence of the true
data distribution is assumed.
-/
namespace CoordinateDependence

variable {I J : Type*} [Fintype I] [Fintype J]

def balanced (d : I → J → ℝ) : Prop :=
  (∀ i, ∑ j, d i j = 0) ∧ (∀ j, ∑ i, d i j = 0)

def budget (d : I → J → ℝ) := ∑ i, ∑ j, |d i j|

theorem product_preserves (p : I → J → ℝ) (z : ℝ) (total : ∑ i, ∑ j, p i j = 1) :
    balanced (fun i j => z * ((∑ k, p i k) * (∑ k, p k j) - p i j)) := by
  have other : ∑ j, ∑ i, p i j = 1 := by rw [Finset.sum_comm, total]
  constructor
  · intro i
    simp_rw [← Finset.mul_sum, Finset.sum_sub_distrib, ← Finset.mul_sum, other]
    simp
  · intro j
    simp_rw [← Finset.mul_sum, Finset.sum_sub_distrib, ← Finset.sum_mul, total]
    simp

/-- Adding any row or column potential does not change the measured error. -/
theorem dual (d w : I → J → ℝ) (h : balanced d) (u : I → ℝ) (v : J → ℝ)
    (box : ∀ i j, |w i j - u i - v j| ≤ 1) :
    |∑ i, ∑ j, w i j * d i j| ≤ budget d := by
  have r : ∑ i, ∑ j, u i * d i j = 0 := by
    simp_rw [← Finset.mul_sum, h.1, mul_zero, Finset.sum_const_zero]
  have c : ∑ i, ∑ j, v j * d i j = 0 := by
    rw [Finset.sum_comm]
    simp_rw [← Finset.mul_sum, h.2, mul_zero, Finset.sum_const_zero]
  have eq : ∑ i, ∑ j, (w i j - u i - v j) * d i j = ∑ i, ∑ j, w i j * d i j := by
    simp_rw [sub_mul, Finset.sum_sub_distrib, r, c, sub_zero]
  rw [← eq]
  refine le_trans (Finset.abs_sum_le_sum_abs _ _) (Finset.sum_le_sum ?_)
  intro i _
  refine le_trans (Finset.abs_sum_le_sum_abs _ _) (Finset.sum_le_sum ?_)
  intro j _
  rw [abs_mul]
  exact mul_le_of_le_one_left (abs_nonneg _) (box i j)

variable [DecidableEq I] [DecidableEq J]

def cell (i : I) (j : J) (a : ℝ) (x : I) (y : J) :=
  if x = i then (if y = j then a else 0) else 0

theorem evaluate (d : I → J → ℝ) (i : I) (j : J) (a : ℝ) :
    ∑ x, ∑ y, cell i j a x y * d x y = a * d i j := by
  simp [cell, ite_mul, Finset.sum_ite_irrel]

theorem single (d : I → J → ℝ) (h : balanced d) (i : I) (j : J) :
    |4 * d i j| ≤ budget d := by
  rw [← evaluate]
  apply dual d _ h (fun x => if x=i then 2 else 0) (fun y => if y=j then 1 else -1)
  intro x y
  by_cases a : x=i <;> by_cases b : y=j <;> norm_num [cell,a,b]

theorem two (d : I → J → ℝ) (h : balanced d) (i k : I) (j l : J) :
    |2 * (d i j - d k l)| ≤ budget d := by
  obtain ⟨a,b⟩ := abs_le.mp (single d h i j)
  obtain ⟨c,e⟩ := abs_le.mp (single d h k l)
  apply abs_le.mpr
  constructor <;> linarith

theorem separated (d : I → J → ℝ) (h : balanced d)
    (i k : I) (j l : J) (row : i ≠ k) (col : j ≠ l) :
    |3 * (d i j - d k l)| ≤ budget d := by
  have f := dual d (fun x y => cell i j 3 x y - cell k l 3 x y) h
    (fun x => if x=i then 1 else if x=k then -1 else 0)
    (fun y => if y=j then 1 else if y=l then -1 else 0)
  have box : ∀ x y,
      |cell i j 3 x y - cell k l 3 x y -
        (if x=i then 1 else if x=k then -1 else 0) -
        (if y=j then 1 else if y=l then -1 else 0)| ≤ 1 := by
    intro x y
    by_cases a : x=i
    · subst x
      by_cases b : y=j
      · subst y
        norm_num [cell,row,col]
      · by_cases e : y=l <;> norm_num [cell,row,b,e,col.symm]
    by_cases b : y=j
    · subst y
      by_cases e : x=k <;> norm_num [cell,a,col,e,row.symm]
    by_cases c : x=k <;> by_cases e : y=l <;> norm_num [cell,a,b,c,e,row.symm,col.symm]
  have result := f box
  simp_rw [sub_mul, Finset.sum_sub_distrib, evaluate, ← mul_sub] at result
  exact result

/-- With D = projected probability minus full probability, a positive
margin beyond the corresponding budget preserves the strict choice. -/
theorem retain {old rival x y factor bound : ℝ} (pos : 0 < factor)
    (estimate : |factor * (x - y)| ≤ bound)
    (gap : bound < factor * (old - rival)) :
    rival + y < old + x := by
  have hlo := (abs_le.mp estimate).1
  have h : 0 < factor * (old + x - (rival + y)) := by linarith
  exact sub_pos.mp (pos_of_mul_pos_right h pos.le)

end CoordinateDependence
