import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.BigOperators.Ring
import Mathlib.Data.Real.Basic
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
A decoder based on visible distances, independent of learned logits.
A squared-error predictor may approximate a conditional average, which
need not look like the most frequent drawing. On a box we can check
every image with one extremal image per rival, including exact ties.
-/
namespace EquiSymbol.Page

open Finset
noncomputable section
variable {K D : Type} [Fintype K] [Fintype D]

def dist (p a : D → ℝ) := ∑ j, (p j - a j)^2
def mean (w : K → ℝ) (v : K → D → ℝ) := fun j => ∑ i, w i * v i j
def loss (w : K → ℝ) (v : K → D → ℝ) (a : D → ℝ) := ∑ i, w i * dist (v i) a

theorem coordinate (w z : K → ℝ) (mass : ∑ i, w i = 1) (a b : ℝ) :
    ∑ i, w i * ((z i - b)^2 - (z i - a)^2) =
    ((∑ i, w i * z i) - b)^2 - ((∑ i, w i * z i) - a)^2 := by
  calc
    _ = ∑ i, (w i * z i * (2 * (a - b)) + w i * (b^2 - a^2)) := by
        apply sum_congr rfl
        intro i _
        ring
    _ = _ := by rw [sum_add_distrib, ← sum_mul, ← sum_mul, mass]; ring

/-- The distance margin on the conditional average is exactly the excess risk. -/
theorem projection (w : K → ℝ) (v : K → D → ℝ) (mass : ∑ i, w i = 1) (a b : D → ℝ) :
    loss w v b - loss w v a = dist (mean w v) b - dist (mean w v) a := by
  unfold loss dist
  rw [← sum_sub_distrib, ← sum_sub_distrib]
  simp_rw [← mul_sub, ← sum_sub_distrib, mul_sum]
  rw [sum_comm]
  apply sum_congr rfl
  intro j _
  exact coordinate w (fun i => v i j) mass (a j) (b j)

theorem risk_minimum (w : K → ℝ) (v : K → D → ℝ) (mass : ∑ i, w i = 1) (a b : D → ℝ) :
    loss w v a ≤ loss w v b ↔ dist (mean w v) a ≤ dist (mean w v) b := by
  rw [← sub_nonneg, projection w v mass, sub_nonneg]

/-- Three possible grey levels with counts 49, 21 and 30. -/
theorem unequal_decisions :
    (49 : ℝ) > 30 ∧ (49 : ℝ) > 21 ∧
    (49 * (0 - 60)^2 + 21 * (60 - 60)^2 + 30 * (90 - 60)^2 : ℝ) <
    49 * (0 - 0)^2 + 21 * (60 - 0)^2 + 30 * (90 - 0)^2 := by
  norm_num

def inside (lo hi p : D → ℝ) := ∀ j, lo j ≤ p j ∧ p j ≤ hi j
def corner (lo hi a b : D → ℝ) := fun j => if b j ≤ a j then lo j else hi j

omit [Fintype D] in
theorem attainable {lo hi : D → ℝ} (order : ∀ j, lo j ≤ hi j) (a b : D → ℝ) :
    inside lo hi (corner lo hi a b) := by
  intro j
  unfold corner
  split <;> simp [order j]

theorem one_pixel {l h p : ℝ} (a b : ℝ) (bounds : l ≤ p ∧ p ≤ h) :
    ((if b ≤ a then l else h) - b)^2 - ((if b ≤ a then l else h) - a)^2 ≤
    (p - b)^2 - (p - a)^2 := by
  split
  · next hb =>
      linarith only [mul_nonneg (sub_nonneg.mpr hb) (sub_nonneg.mpr bounds.1)]
  · next hb =>
      linarith only [mul_nonneg (sub_nonneg.mpr (le_of_not_ge hb)) (sub_nonneg.mpr bounds.2)]

theorem worst_rival {lo hi p : D → ℝ} (u : inside lo hi p) (a b : D → ℝ) :
    dist (corner lo hi a b) b - dist (corner lo hi a b) a ≤ dist p b - dist p a := by
  unfold dist
  rw [← sum_sub_distrib, ← sum_sub_distrib]
  apply sum_le_sum
  intro j _
  exact one_pixel (a j) (b j) (u j)

/-- Prefer the lower address at equality. -/
def wins (i k : ℕ) (a b p : D → ℝ) :=
  if i < k then dist p a ≤ dist p b else dist p a < dist p b

theorem box_certificate {lo hi : D → ℝ} (order : ∀ j, lo j ≤ hi j)
    (i k : ℕ) (a b : D → ℝ) :
    (∀ p, inside lo hi p → wins i k a b p) ↔ wins i k a b (corner lo hi a b) := by
  refine ⟨fun h => h _ (attainable order a b), ?_⟩
  intro h p u
  have e := worst_rival u a b
  unfold wins at *
  by_cases c : i < k <;> simp [c] at h ⊢ <;> linarith

theorem all_rivals {lo hi : D → ℝ} (order : ∀ j, lo j ≤ hi j)
    (S : Set ℕ) (v : ℕ → D → ℝ) (i : ℕ) :
    (∀ p, inside lo hi p → ∀ k ∈ S, k ≠ i → wins i k (v i) (v k) p) ↔
    ∀ k ∈ S, k ≠ i → wins i k (v i) (v k) (corner lo hi (v i) (v k)) := by
  constructor
  · intro h k mem ne
    exact h _ (attainable order _ _) k mem ne
  · intro h p u k mem ne
    exact (box_certificate order i k (v i) (v k)).mpr (h k mem ne) p u

/-- Integer endpoints are themselves valid bytes, so the witness is physical. -/
theorem shades (x y : ℕ) (hy : y ≤ 255) :
    (y + 8) / 17 = (x + 8) / 17 ↔
    17 * ((x + 8) / 17) - 8 ≤ y ∧ y ≤ min 255 (17 * ((x + 8) / 17) + 8) := by
  omega

end
end EquiSymbol.Page
