import Mathlib.Data.Real.Basic
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity

noncomputable section
open Finset

/-! Reading a character by its row, column and one shared visual index.
All claims concern exact real arithmetic on finite grids. -/
namespace EquiSymbol.ThirdCoordinate

variable {I J D K : Type}

def cell (p : I → ℝ) (q : J → ℝ) (F : D → ℝ) (d : I → J → D)
    (i : I) (j : J) : ℝ := p i * q j * F (d i j)

def partition [Fintype I] [Fintype J]
    (p : I → ℝ) (q : J → ℝ) (F : D → ℝ) (d : I → J → D) :=
  ∑ i, ∑ j, cell p q F d i j

def joint [Fintype I] [Fintype J]
    (p : I → ℝ) (q : J → ℝ) (F : D → ℝ) (d : I → J → D) (i : I) (j : J) :=
  cell p q F d i j / partition p q F d

/-- A product classifier assigns the two diagonals the same product. -/
theorem independent (p : I → ℝ) (q : J → ℝ) (a b : I) (u v : J) :
    (p a * q u) * (p b * q v) = (p a * q v) * (p b * q u) := by ring

/-- A shared coordinate can break that equality. This covers any rectangle
whose two diagonal positions have higher factors than the two other corners. -/
theorem distinguish [Fintype I] [Fintype J]
    (p : I → ℝ) (q : J → ℝ) (F : D → ℝ) (d : I → J → D)
    (a b : I) (u v : J) (hp : 0 < p a * p b) (hq : 0 < q u * q v)
    (hz : 0 < partition p q F d)
    (h : F (d a v) * F (d b u) < F (d a u) * F (d b v)) :
    joint p q F d a v * joint p q F d b u < joint p q F d a u * joint p q F d b v := by
  have w := mul_lt_mul_of_pos_left h
    (div_pos (mul_pos hp hq) (mul_pos hz hz))
  unfold joint cell
  convert w using 1 <;> ring

variable [Fintype I] [Fintype J]

theorem prior (p : I → ℝ) (q : J → ℝ)
    (hp : ∑ i, p i = 1) (hq : ∑ j, q j = 1) :
    ∑ i, ∑ j, p i * q j = 1 := by
  simp_rw [← mul_sum, hq, mul_one]
  exact hp

theorem mass_bounds (p : I → ℝ) (q : J → ℝ) (F : D → ℝ) (d : I → J → D)
    (hp : ∑ i, p i = 1) (hq : ∑ j, q j = 1)
    (p0 : ∀ i, 0 ≤ p i) (q0 : ∀ j, 0 ≤ q j)
    (hf : ∀ k, 1 ≤ F k ∧ F k ≤ 32) :
    1 ≤ partition p q F d ∧ partition p q F d ≤ 32 := by
  have pos : ∀ i j, 0 ≤ p i * q j := fun i j => mul_nonneg (p0 i) (q0 j)
  constructor
  · rw [← prior p q hp hq]
    exact sum_le_sum fun i _ => sum_le_sum fun j _ =>
      le_mul_of_one_le_right (pos i j) (hf (d i j)).1
  · calc
      _ ≤ ∑ i, ∑ j, p i * q j * 32 :=
        sum_le_sum fun i _ => sum_le_sum fun j _ =>
          mul_le_mul_of_nonneg_left (hf (d i j)).2 (pos i j)
      _ = _ := by simp_rw [← sum_mul, prior p q hp hq, one_mul]

theorem normalized (p : I → ℝ) (q : J → ℝ) (F : D → ℝ) (d : I → J → D)
    (hz : 0 < partition p q F d) :
    ∑ i, ∑ j, joint p q F d i j = 1 := by
  unfold joint
  simp_rw [← sum_div]
  exact div_self hz.ne'

theorem centered (p : I → ℝ) (q : J → ℝ) (F : D → ℝ) (d : I → J → D)
    (hp : ∑ i, p i = 1) (hq : ∑ j, q j = 1) :
    1 + partition p q (fun k => F k - 1) d = partition p q F d := by
  simp only [partition, cell, mul_sub, mul_one, sum_sub_distrib, prior p q hp hq]
  ring

variable [Fintype D] [DecidableEq D] [Fintype K]

omit [Fintype I] [Fintype J] in
/-- Expand one factor via the inner products of the sign vectors.
For the row control the column sign is identically one. -/
theorem factor_identity (d : I → J → D) (H : D → K → ℝ)
    (A : I → K → ℝ) (B : J → K → ℝ) (W : ℝ)
    (orth : ∀ r s, ∑ k, H r k * H s k = if r = s then W else 0)
    (relation : ∀ i j k, A i k * B j k = H (d i j) k)
    (F : D → ℝ) (i : I) (j : J) :
    ∑ k, A i k * B j k * (∑ r, F r * H r k) = W * F (d i j) := by
  calc
    _ = ∑ k, ∑ r, F r * (H (d i j) k * H r k) := by
      apply sum_congr rfl
      intro k _
      rw [relation, mul_sum]
      apply sum_congr rfl
      intro r _
      ring
    _ = ∑ r, F r * (∑ k, H (d i j) k * H r k) := by
      rw [sum_comm]
      simp_rw [mul_sum]
    _ = _ := by simp [orth, mul_ite, mul_comm]

/-- Three short matrix products give precisely the normalization constant
of the full table. -/
theorem contraction (p : I → ℝ) (q : J → ℝ) (F : D → ℝ) (d : I → J → D)
    (H : D → K → ℝ) (A : I → K → ℝ) (B : J → K → ℝ) (W : ℝ)
    (orth : ∀ r s, ∑ k, H r k * H s k = if r = s then W else 0)
    (relation : ∀ i j k, A i k * B j k = H (d i j) k) :
    ∑ k, (∑ i, p i * A i k) * (∑ j, q j * B j k) * (∑ r, F r * H r k) =
    W * partition p q F d := by
  calc
    _ = ∑ k, ∑ i, ∑ j, p i * q j *
          (A i k * B j k * (∑ r, F r * H r k)) := by
      apply sum_congr rfl
      intro k _
      rw [sum_mul, sum_mul]
      apply sum_congr rfl
      intro i _
      conv_lhs =>
        lhs
        rw [mul_sum]
      rw [sum_mul]
      apply sum_congr rfl
      intro j _
      ring
    _ = _ := by
      rw [sum_comm]
      unfold partition
      rw [mul_sum]
      apply sum_congr rfl
      intro i _
      rw [sum_comm, mul_sum]
      apply sum_congr rfl
      intro j _
      rw [← mul_sum, factor_identity d H A B W orth relation F i j]
      unfold cell
      ring

end EquiSymbol.ThirdCoordinate
