import Mathlib.Algebra.BigOperators.Ring
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Data.Fintype.BigOperators

/-!
A channel removed from a feed-forward network produces an activation on
each calibration position. Only its contribution to the down-projection
disappears. These results handle any number of channels removed at once,
for one arbitrary output coordinate. They make no distributional assumption.
-/

noncomputable section
namespace EquiSymbol.Width

open scoped BigOperators

variable {T K : Type} [Fintype T] [Fintype K]

def applyRow (a : T → K → ℝ) (w : K → ℝ) (t : T) := ∑ k, a t k * w k

def error (a : T → K → ℝ) (y : T → ℝ) (w : K → ℝ) :=
  ∑ t, (applyRow a w t - y t)^2

def penalty (w : K → ℝ) := ∑ k, (w k)^2

def fit (μ : ℝ) (a : T → K → ℝ) (y : T → ℝ) (w : K → ℝ) :=
  error a y w + μ * penalty w

def normal (μ : ℝ) (a : T → K → ℝ) (y : T → ℝ) (w : K → ℝ) (k : K) :=
  (∑ t, a t k * (applyRow a w t - y t)) + μ * w k

def gram (a : T → K → ℝ) (k j : K) := ∑ t, a t k * a t j

omit [Fintype T] in
theorem linear (a : T → K → ℝ) (w v : K → ℝ) (t : T) :
    applyRow a (w + v) t = applyRow a w t + applyRow a v t := by
  simp [applyRow, mul_add, Finset.sum_add_distrib]

/-- Link the normal equations used by the numerical solver to the residual. -/
theorem gram_equation (μ : ℝ) (a : T → K → ℝ) (y : T → ℝ) (w : K → ℝ) (k : K) :
    normal μ a y w k = 0 ↔
      (∑ j, gram a k j * w j) + μ * w k = ∑ t, a t k * y t := by
  have hx : (∑ j, gram a k j * w j) = ∑ t, a t k * applyRow a w t := by
    unfold gram applyRow
    simp_rw [Finset.sum_mul,Finset.mul_sum,mul_assoc]
    rw [Finset.sum_comm]
  unfold normal
  simp_rw [mul_sub,Finset.sum_sub_distrib]
  rw [hx]
  constructor <;> intro h <;> linarith

theorem transpose (a : T → K → ℝ) (x : T → ℝ) (v : K → ℝ) :
    ∑ t, x t * applyRow a v t = ∑ k, (∑ t, a t k * x t) * v k := by
  unfold applyRow
  simp_rw [Finset.mul_sum, Finset.sum_mul]
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl (fun _ _ => Finset.sum_congr rfl (fun _ _ => by ring))

theorem penalty_nonnegative (w : K → ℝ) : 0 ≤ penalty w :=
  Finset.sum_nonneg (fun _ _ => sq_nonneg _)

theorem penalty_positive (v : K → ℝ) (h : v ≠ 0) : 0 < penalty v := by
  obtain ⟨k,hk⟩ := Function.ne_iff.mp h
  have hx : 0 < (v k)^2 := sq_pos_of_ne_zero hk
  exact lt_of_lt_of_le hx (Finset.single_le_sum (f:=fun i => (v i)^2)
    (fun _ _ => sq_nonneg _) (Finset.mem_univ k))

theorem error_nonnegative (a : T → K → ℝ) (y : T → ℝ) (v : K → ℝ) :
    0 ≤ error a y v := Finset.sum_nonneg (fun _ _ => sq_nonneg _)

/-- This identity also holds with a nonzero floating point solve residual. -/
theorem remainder (μ : ℝ) (a : T → K → ℝ) (y : T → ℝ) (w v : K → ℝ) :
    fit μ a y (w+v) = fit μ a y w + fit μ a 0 v + 2 * ∑ k, normal μ a y w k * v k := by
  have ex : error a y (w+v) = error a y w + error a 0 v +
        2 * ∑ t, (applyRow a w t - y t) * applyRow a v t := by
    unfold error
    rw [Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
    apply Finset.sum_congr rfl
    intro t _
    rw [linear,Pi.zero_apply]
    ring
  have px : penalty (w+v) = penalty w + penalty v + 2 * ∑ k, w k * v k := by
    unfold penalty
    rw [Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
    apply Finset.sum_congr rfl
    intro k _
    rw [Pi.add_apply]
    ring
  unfold fit
  rw [ex,px,transpose a (fun t => applyRow a w t - y t) v]
  have nx : (∑ k, normal μ a y w k * v k) =
      (∑ k, (∑ t, a t k * (applyRow a w t - y t)) * v k) +
      μ * ∑ k, w k * v k := by
    unfold normal
    rw [Finset.mul_sum, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl (fun _ _ => by ring)
  rw [nx]
  ring

theorem strict_minimum (μ : ℝ) (a : T → K → ℝ) (y : T → ℝ) (w z : K → ℝ)
    (positive : 0 < μ) (solved : ∀ k, normal μ a y w k = 0) (different : z ≠ w) :
    fit μ a y w < fit μ a y z := by
  have id : w + (z-w) = z := add_sub_cancel _ _
  have eq := remainder μ a y w (z-w)
  rw [id] at eq
  simp only [solved,zero_mul,Finset.sum_const_zero,mul_zero,add_zero] at eq
  rw [eq]
  exact lt_add_of_pos_right _ (add_pos_of_nonneg_of_pos (error_nonnegative _ _ _)
    (mul_pos positive (penalty_positive _ (sub_ne_zero.mpr different))))

/-- The compensated *activation error* cannot exceed that of pure deletion. -/
theorem deletion_bound (μ : ℝ) (a : T → K → ℝ) (y : T → ℝ) (w : K → ℝ)
    (positive : 0 < μ) (solved : ∀ k, normal μ a y w k = 0) :
    error a y w ≤ error a y 0 := by
  by_cases h : (0 : K → ℝ) = w
  · exact le_of_eq (congrArg (error a y) h.symm)
  have best := strict_minimum μ a y w 0 positive solved h
  have zero : penalty (0 : K → ℝ) = 0 := by simp [penalty]
  unfold fit at best
  rw [zero,mul_zero,add_zero] at best
  exact le_trans (le_add_of_nonneg_right (mul_nonneg positive.le (penalty_nonnegative _))) best.le

/-- At any approximate solution, bound suboptimality by the normal residual.
This is one reason to compute it before discarding the activation statistics. -/
theorem residual_bound (μ : ℝ) (a : T → K → ℝ) (y : T → ℝ) (w z : K → ℝ)
    (positive : 0 < μ) :
    μ * (fit μ a y w - fit μ a y z) ≤ penalty (normal μ a y w) := by
  let v := z-w
  have id : w+v=z := add_sub_cancel _ _
  have eq := remainder μ a y w v
  rw [id] at eq
  have hs : 0 ≤ penalty (normal μ a y w) + μ^2 * penalty v +
                 2 * μ * ∑ k, normal μ a y w k * v k := by
    unfold penalty
    rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
    apply Finset.sum_nonneg
    intro k _
    have h := sq_nonneg (normal μ a y w k + μ * v k)
    linarith only [h]
  rw [eq]
  unfold fit
  have hp := mul_nonneg positive.le (error_nonnegative a 0 v)
  linarith only [hs,hp]

/-- An exact calibration optimum can be worse than deletion on other
positions, even for one survivor and the same magnitude of omitted response. -/
theorem reversal :
    let a : Unit → Unit → ℝ := fun _ _ => 1
    let y : Unit → ℝ := fun _ => 2
    let w : Unit → ℝ := fun _ => 1
    (∀ k, normal 1 a y w k = 0) ∧
      error a y w < error a y 0 ∧ error a (-y) w > error a (-y) 0 := by
  simp [normal,error,applyRow]
  refine ⟨?_,?_,?_⟩ <;> linarith

end EquiSymbol.Width
end
