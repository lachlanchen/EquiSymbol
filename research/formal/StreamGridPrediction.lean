import Mathlib.Data.Fintype.BigOperators
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith

/-!
A student group may intersect several teacher phrases. Its geometric
target is defined on the marks that both models see. These statements
are for real arithmetic, with the teacher held fixed. Apply them on
each nonempty hidden group, coordinate by coordinate. Restriction to
the actual (possibly short) last group excludes padding.
-/

noncomputable section
namespace EquiSymbol.GridPrediction
open Finset

variable {M W D : Type*} [Fintype M] [Fintype D]

def loss (y : M → ℝ) (p : ℝ) : ℝ := ∑ i, (p - y i)^2

def count (M : Type*) [Fintype M] : ℝ := ∑ _i : M, (1 : ℝ)

def centre (y : M → ℝ) : ℝ := (∑ i, y i) / count M

theorem count_pos [Nonempty M] : 0 < count M := by
  unfold count
  exact sum_pos (fun _ _ ↦ one_pos) univ_nonempty

theorem centred [Nonempty M] (y : M → ℝ) :
    ∑ i, (centre y - y i) = 0 := by
  rw [sum_sub_distrib]
  have a : ∑ _i : M, centre y = count M * centre y := by
    unfold count
    rw [sum_mul]
    simp
  rw [a]
  unfold centre
  have h : count M ≠ 0 := ne_of_gt count_pos
  rw [mul_div_cancel₀ _ h, sub_self]

theorem split_loss [Nonempty M] (y : M → ℝ) (p : ℝ) :
    loss y p = loss y (centre y) + count M * (p - centre y)^2 := by
  have term (i : M) :
      (p-y i)^2 = (centre y-y i)^2 + 1*(p-centre y)^2 +
         2*(p-centre y)*(centre y-y i) := by ring
  unfold loss count
  simp_rw [term]
  have z : ∑ i, 2*(p-centre y)*(centre y-y i) = 0 := by
    rw [← mul_sum, centred, mul_zero]
  rw [sum_add_distrib, sum_add_distrib, z, add_zero, sum_mul]

theorem optimum [Nonempty M] (y : M → ℝ) (p : ℝ) :
    loss y (centre y) ≤ loss y p := by
  rw [split_loss y p]
  exact le_add_of_nonneg_right (mul_nonneg (le_of_lt count_pos) (sq_nonneg _))

theorem strict [Nonempty M] (y : M → ℝ) {p : ℝ} (h : p ≠ centre y) :
    loss y (centre y) < loss y p := by
  rw [split_loss y p]
  exact lt_add_of_pos_right _ (mul_pos count_pos (sq_pos_of_ne_zero (sub_ne_zero.mpr h)))

/-- The bank of overlap counts can replace a markwise gather exactly.
Each teacher word receives one vote per overlapping mark. -/
theorem overlap [Fintype W] [DecidableEq W] (word : M → W) (state : W → ℝ) :
    ∑ w, ((∑ i, if word i = w then (1:ℝ) else 0) * state w) =
      ∑ i, state (word i) := by
  simp_rw [sum_mul]
  rw [sum_comm]
  apply sum_congr rfl
  intro i _
  simp [ite_mul]

theorem overlap_centre [Fintype W] [DecidableEq W] (word : M → W) (state : W → ℝ) :
    (∑ w, ((∑ i, if word i = w then (1:ℝ) else 0) * state w)) / count M =
     centre (fun i ↦ state (word i)) := by
  rw [overlap]
  rfl

/-- Training to overlap averages uses a count-weighted loss. A group
with a single mark does not carry three votes. The additive constant
can differ for true and displaced targets. -/
theorem vector_excess [Nonempty M] (y : D → M → ℝ) (p : D → ℝ) :
    (∑ j, loss (y j) (p j)) - ∑ j, loss (y j) (centre (y j)) =
       count M * ∑ j, (p j - centre (y j))^2 := by
  rw [← sum_sub_distrib, mul_sum]
  apply sum_congr rfl
  intro j _
  rw [split_loss (y j) (p j)]
  ring

theorem any_update [Nonempty M] (y : M → ℝ) (p q : ℝ) :
    loss y p - loss y q = count M * ((p-centre y)^2 - (q-centre y)^2) := by
  rw [split_loss y p, split_loss y q]
  ring

end EquiSymbol.GridPrediction
