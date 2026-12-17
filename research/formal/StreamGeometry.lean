import Mathlib.Algebra.BigOperators.Ring
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.LinearCombination
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-!
# What the joint evidence forecast measures

A is the finite set of legal intervals. f and g are coordinates of
the two ends' contextual features. d is the difference of two laws.
No independence or injectivity of the endpoint features is required.
-/
noncomputable section
namespace EquiSymbol.Geometry
open Finset
variable {A I J : Type} [Fintype A] [Fintype I] [Fintype J]

def mean (d x : A → ℝ) := ∑ a, d a * x a
def inner (f : I → A → ℝ) (a b : A) := ∑ i, f i a * f i b
def singles (d : A → ℝ) (f : I → A → ℝ) := ∑ i, (mean d (f i))^2
def coupled (d : A → ℝ) (f : I → A → ℝ) (g : J → A → ℝ) :=
  ∑ i, ∑ j, (mean d (fun a => f i a * g j a))^2
def loss (d : A → ℝ) (f : I → A → ℝ) (g : J → A → ℝ) :=
  (singles d f + singles d g + coupled d f g) / 3

theorem square_mean (d x : A → ℝ) :
    mean d x ^ 2 = ∑ a, ∑ b, d a * d b * (x a * x b) := by
  unfold mean
  rw [sq, sum_mul]
  apply sum_congr rfl
  intro a _
  rw [mul_sum]
  apply sum_congr rfl
  intro b _
  ring

theorem single_kernel (d : A → ℝ) (f : I → A → ℝ) :
    singles d f = ∑ a, ∑ b, d a * d b * inner f a b := by
  unfold singles inner
  simp only [square_mean, mul_sum]
  rw [sum_comm]
  apply sum_congr rfl
  intro a _
  rw [sum_comm]

theorem joint_kernel (d : A → ℝ) (f : I → A → ℝ) (g : J → A → ℝ) :
    coupled d f g = ∑ a, ∑ b, d a * d b * (inner f a b * inner g a b) := by
  have eq : coupled d f g = ∑ i, singles d (fun j a => f i a * g j a) := rfl
  rw [eq]
  simp only [single_kernel]
  rw [sum_comm]
  apply sum_congr rfl
  intro a _
  rw [sum_comm]
  apply sum_congr rfl
  intro b _
  unfold inner
  simp only [sum_mul, mul_sum]
  conv_rhs => rw [sum_comm]
  apply sum_congr rfl
  intro i _
  apply sum_congr rfl
  intro j _
  ring

theorem nonnegative (d : A → ℝ) (f : I → A → ℝ) (g : J → A → ℝ) :
    0 ≤ loss d f g := by
  unfold loss singles coupled
  exact div_nonneg (add_nonneg
    (add_nonneg (sum_nonneg fun _ _ => sq_nonneg _)
      (sum_nonneg fun _ _ => sq_nonneg _))
    (sum_nonneg fun _ _ => sum_nonneg fun _ _ => sq_nonneg _)) (by norm_num)

theorem kernel_identity (d : A → ℝ) (f : I → A → ℝ) (g : J → A → ℝ) :
    loss d f g = (∑ a, ∑ b, d a * d b *
      ((1 + inner f a b) * (1 + inner g a b) - 1)) / 3 := by
  rw [loss, single_kernel, single_kernel, joint_kernel]
  congr 1
  simp only [← sum_add_distrib]
  apply sum_congr rfl
  intro a _
  apply sum_congr rfl
  intro b _
  ring

/-- Contract the end before summing the outer products. D vanishes off the legal band. -/
theorem contract (D : I → J → ℝ) (x : I → ℝ) (y : J → ℝ) :
    (∑ i, ∑ j, D i j * (x i * y j)) =
    ∑ i, x i * (∑ j, D i j * y j) := by
  apply sum_congr rfl
  intro i _
  rw [mul_sum]
  apply sum_congr rfl
  intro j _
  ring

/-- A mass exchange on a legal rectangle is invisible to both one-ended tests. -/
theorem invisible (x y u v t : ℝ) :
    t*x + t*y - t*x - t*y = 0 ∧ t*u + t*v - t*v - t*u = 0 := by
  constructor <;> ring

theorem visible_pair (x y u v t : ℝ) (a : x ≠ y) (b : u ≠ v) (c : t ≠ 0) :
    0 < (t*(x*u) + t*(y*v) - t*(x*v) - t*(y*u))^2 := by
  rw [show t*(x*u) + t*(y*v) - t*(x*v) - t*(y*u) = t * (x-y) * (u-v) by ring]
  exact sq_pos_of_ne_zero (mul_ne_zero (mul_ne_zero c (sub_ne_zero.mpr a)) (sub_ne_zero.mpr b))

/-- If two views look identical after covering, w and z are the squared
    separations of the two answer features in each intact view. -/
def risk (w z r s p : ℝ) := w * (p-r)^2 + z * (p-s)^2

theorem excess (w z r s m p : ℝ) (h : (w+z)*m = w*r + z*s) :
    risk w z r s p - risk w z r s m = (w+z)*(p-m)^2 := by
  unfold risk
  linear_combination 2 * (p-m) * h

theorem strict_optimum (w z r s m p : ℝ) (h : (w+z)*m = w*r + z*s)
    (hw : 0 < w+z) (hne : p ≠ m) :
    risk w z r s m < risk w z r s p := by
  apply sub_pos.mp
  rw [excess w z r s m p h]
  exact mul_pos hw (sq_pos_of_ne_zero (sub_ne_zero.mpr hne))

theorem mean_optimal_iff (w z r s : ℝ) :
    (w+z)*((r+s)/2) = w*r+z*s ↔ w=z ∨ r=s := by
  have h : (w+z)*((r+s)/2) - (w*r+z*s) = -(w-z)*(r-s)/2 := by ring
  rw [← sub_eq_zero, h]
  simp [sub_eq_zero, div_eq_zero_iff]
  rw [eq_comm (a := z) (b := w)]

end EquiSymbol.Geometry
