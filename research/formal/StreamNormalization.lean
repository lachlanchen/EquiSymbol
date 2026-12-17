import Mathlib.Data.Fintype.BigOperators
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith

/-!
Which projection errors survive a residual block with post-normalization?
Use an extra constant coordinate to cover a strictly positive epsilon.
All statements here describe real arithmetic at the input to a single branch.
-/

noncomputable section
namespace EquiSymbol.Normalization
open Finset

variable {I J : Type*} [Fintype I] [Fintype J]

def energy (u : I → ℝ) : ℝ := ∑ i, (u i)^2
def gap (u v : I → ℝ) : ℝ := energy (fun i ↦ u i - v i)

theorem gap_nonnegative (u v : I → ℝ) : 0 ≤ gap u v :=
  sum_nonneg (fun i _ ↦ sq_nonneg (u i - v i))

theorem diameter (u v : I → ℝ) (s : ℝ) (hu : energy u = s) (hv : energy v = s) :
    gap u v ≤ 4*s := by
  calc
    gap u v ≤ ∑ i, (2 * (u i)^2 + 2 * (v i)^2) :=
      sum_le_sum (fun i _ ↦ by dsimp; nlinarith [sq_nonneg (u i + v i)])
    _ = 4*s := by
      rw [sum_add_distrib, ← mul_sum, ← mul_sum, show ∑ i, (u i)^2 = s from hu,
        show ∑ i, (v i)^2 = s from hv]
      ring

theorem radial (u v : I → ℝ) (a b s : ℝ) (hu : energy u = s) (hv : energy v = s) :
    gap (fun i ↦ a*u i) (fun i ↦ b*v i) =
       a*b * gap u v + s*(a-b)^2 := by
  calc
    _ = ∑ i, (a*b*(u i-v i)^2 + a*(a-b)*(u i)^2 + b*(b-a)*(v i)^2) :=
      sum_congr rfl fun i _ ↦ by ring
    _ = _ := by
      unfold gap energy
      rw [sum_add_distrib, sum_add_distrib, ← mul_sum, ← mul_sum, ← mul_sum]
      unfold energy at hu hv
      rw [hu, hv]
      ring

/-- Normalize from x = a u to y = b v. The denominator only depends on x. -/
theorem one_side (u v : I → ℝ) (a b s : ℝ) (ha : 0 ≤ a) (hb : 0 ≤ b)
    (hu : energy u = s) (hv : energy v = s) :
    a^2 * gap u v ≤ 4 * gap (fun i ↦ a*u i) (fun i ↦ b*v i) := by
  rw [radial u v a b s hu hv]
  have h := mul_nonneg (sub_nonneg.mpr (diameter u v s hu hv)) (sq_nonneg (a-b))
  have k := mul_nonneg (add_nonneg (sq_nonneg b)
    (mul_nonneg (mul_nonneg (by norm_num : (0:ℝ) ≤ 2) ha) hb)) (gap_nonnegative u v)
  linarith only [h, k]

/-- u and v are normalized augmented vectors. Set the gain to zero
on the added coordinate for the epsilon term. -/
theorem post (u v g t : I → ℝ) (a b s M : ℝ) (ha : 0 ≤ a) (hb : 0 ≤ b)
    (hu : energy u = s) (hv : energy v = s)
    (hM : ∀ i, (g i)^2 ≤ M^2) :
    a^2 * gap (fun i ↦ g i*u i+t i) (fun i ↦ g i*v i+t i) ≤
      4 * M^2 * gap (fun i ↦ a*u i) (fun i ↦ b*v i) := by
  have h : gap (fun i ↦ g i*u i+t i) (fun i ↦ g i*v i+t i) ≤ M^2 * gap u v := by
    unfold gap energy
    rw [mul_sum]
    refine sum_le_sum (fun i _ ↦ ?_)
    dsimp
    rw [add_sub_add_right_eq_sub, ← mul_sub, mul_pow]
    exact mul_le_mul_of_nonneg_right (hM i) (sq_nonneg _)
  calc
    _ ≤ a^2 * (M^2 * gap u v) := mul_le_mul_of_nonneg_left h (sq_nonneg _)
    _ = M^2 * (a^2 * gap u v) := by ring
    _ ≤ M^2 * (4 * gap (fun i ↦ a*u i) (fun i ↦ b*v i)) :=
      mul_le_mul_of_nonneg_left (one_side u v a b s ha hb hu hv) (sq_nonneg M)
    _ = _ := by ring

def linear (x θ : J → ℝ) : ℝ := ∑ j, x j * θ j

def risk (x : I → J → ℝ) (y w : I → ℝ) (r : ℝ) (θ : J → ℝ) : ℝ :=
  (∑ i, w i * (linear (x i) θ - y i)^2) + r * energy θ

theorem action (x θ δ : J → ℝ) :
    linear x (fun j ↦ θ j + δ j) = linear x θ + linear x δ := by
  unfold linear
  simp_rw [mul_add, sum_add_distrib]

/-- Every alternative has a quantified excess objective. This is a
rowwise statement for the removed, centered response and active inputs. -/
theorem improvement (x : I → J → ℝ) (y w : I → ℝ) (r : ℝ) (θ δ : J → ℝ)
    (normal : ∀ j, (∑ i, w i * (linear (x i) θ - y i) * x i j) + r * θ j = 0) :
    risk x y w r (fun j ↦ θ j + δ j) = risk x y w r θ +
      (∑ i, w i * (linear (x i) δ)^2) + r * energy δ := by
  have cross : (∑ i, w i * (linear (x i) θ - y i) * linear (x i) δ)
       + r * (∑ j, θ j * δ j) = 0 := by
    calc
      _ = ∑ j, ((∑ i, w i * (linear (x i) θ - y i) * x i j) + r * θ j) * δ j := by
        simp_rw [add_mul, sum_add_distrib, sum_mul]
        rw [sum_comm (f:=fun j i ↦ w i * (linear (x i) θ - y i) * x i j * δ j)]
        have f : ∀ i, linear (x i) δ = ∑ j, x i j * δ j := fun _ ↦ rfl
        simp_rw [f, mul_assoc, mul_sum]
      _ = _ := by simp [normal]
  have e : energy (fun j ↦ θ j + δ j) = energy θ + energy δ + 2 * (∑ j, θ j * δ j) := by
    unfold energy
    rw [mul_sum, ← sum_add_distrib, ← sum_add_distrib]
    exact sum_congr rfl fun j _ ↦ by ring
  have h : (∑ i, w i * (linear (x i) (fun j ↦ θ j + δ j) - y i)^2) =
      (∑ i, w i * (linear (x i) θ - y i)^2) + (∑ i, w i * (linear (x i) δ)^2) +
      2 * (∑ i, w i * (linear (x i) θ - y i) * linear (x i) δ) := by
    rw [mul_sum, ← sum_add_distrib, ← sum_add_distrib]
    refine sum_congr rfl (fun i _ ↦ ?_)
    rw [action]
    ring
  unfold risk
  rw [h, e]
  linarith only [cross]

theorem optimum (x : I → J → ℝ) (y w : I → ℝ) (r : ℝ) (θ δ : J → ℝ)
    (hw : ∀ i, 0 ≤ w i)
    (normal : ∀ j, (∑ i, w i * (linear (x i) θ - y i) * x i j) + r * θ j = 0) :
    risk x y w r θ + r * energy δ ≤ risk x y w r (fun j ↦ θ j + δ j) := by
  rw [improvement x y w r θ δ normal]
  exact add_le_add_right (le_add_of_nonneg_right
      (sum_nonneg (fun i _ ↦ mul_nonneg (hw i) (sq_nonneg _)))) _

end EquiSymbol.Normalization
