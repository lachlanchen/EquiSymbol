import Mathlib.Data.Real.Basic
import Mathlib.Algebra.BigOperators.Ring
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Linarith
import Mathlib.Data.Fintype.BigOperators

/-! A single coordinate of the hidden state at a question and a site.
All sums below include ordered pairs. Repeating either index gives zero.
No distributional assumptions or independence of observed features. -/
namespace EquiSymbol.InteractionGrid
open Finset
variable {Q S : Type*}

def change (x : Q → S → ℝ) (i k : Q) (j l : S) : ℝ :=
  (x i j - x i l) - (x k j - x k l)

theorem invariant (x : Q → S → ℝ) (a : Q → ℝ) (b : S → ℝ)
    (i k : Q) (j l : S) :
    change (fun u v => x u v + a u + b v) i k j l = change x i k j l := by
  unfold change
  ring

theorem additive (x : Q → S → ℝ) (i : Q) (j : S) :
    (∀ u v, change x i u j v = 0) ↔ ∃ a : Q → ℝ, ∃ b : S → ℝ, ∀ u v, x u v = a u + b v := by
  constructor
  · intro h
    refine ⟨fun u => x u j - x i j, fun v => x i v, ?_⟩
    intro u v
    have k := h u v
    unfold change at k
    change x u v = x u j - x i j + x i v
    linarith only [k]
  · rintro ⟨a,b,h⟩ u v
    simp only [change, h]
    ring

theorem two_by_two (a b c d h : ℝ) :
    (a-h)^2+(b+h)^2+(c+h)^2+(d-h)^2 =
    (a^2+b^2+c^2+d^2) - ((a-b)-(c-d))^2/4 + 4*(h-((a-b)-(c-d))/4)^2 := by
  ring

theorem best (a b c d h : ℝ) :
    (a^2+b^2+c^2+d^2) - ((a-b)-(c-d))^2/4 ≤
      (a-h)^2+(b+h)^2+(c+h)^2+(d-h)^2 := by
  rw [two_by_two]
  exact le_add_of_nonneg_right (mul_nonneg (by norm_num) (sq_nonneg _))

variable [Fintype Q] [Fintype S]

theorem pair (x y : Q → ℝ) (hx : ∑ i, x i = 0) (hy : ∑ i, y i = 0) :
    (∑ i, ∑ k, (x i - x k)*(y i - y k)) = 2*(Fintype.card Q : ℝ)*(∑ i, x i*y i) := by
  have ex : ∀ i k, (x i - x k)*(y i - y k) =
      x i*y i + x k*y k - x i*y k - y i*x k := by
    intros; ring
  have one (i : Q) : ∑ k, (x i - x k)*(y i - y k) =
      (Fintype.card Q : ℝ)*(x i*y i) + ∑ k, x k*y k := by
    simp only [ex, sum_sub_distrib, sum_add_distrib]
    rw [sum_const, ← mul_sum, ← mul_sum, hx, hy]
    simp
  simp_rw [one]
  rw [sum_add_distrib, ← mul_sum, sum_const, card_univ, nsmul_eq_mul]
  ring

def Centered (x : Q → S → ℝ) : Prop :=
    (∀ i, ∑ j, x i j = 0) ∧ (∀ j, ∑ i, x i j = 0)

def field (x y : Q → S → ℝ) : ℝ := ∑ i, ∑ j, x i j*y i j

def rectangles (x y : Q → S → ℝ) : ℝ :=
  ∑ i, ∑ k, ∑ j, ∑ l, change x i k j l * change y i k j l

theorem collapse (x y : Q → S → ℝ) (hx : Centered x) (hy : Centered y) :
    rectangles x y = 4*(Fintype.card Q : ℝ)*(Fintype.card S : ℝ)*field x y := by
  have per : ∀ i k, (∑ j, ∑ l, change x i k j l * change y i k j l) =
      2*(Fintype.card S : ℝ)*(∑ j, (x i j-x k j)*(y i j-y k j)) := by
    intro i k
    have r (m : Q → S → ℝ) (j l : S) :
        change m i k j l = (m i j-m k j) - (m i l-m k l) := by unfold change; ring
    simp only [r]
    exact pair (fun j => x i j-x k j) (fun j => y i j-y k j)
      (by rw [sum_sub_distrib, hx.1, hx.1, sub_zero])
      (by rw [sum_sub_distrib, hy.1, hy.1, sub_zero])
  have across : ∀ j, (∑ i, ∑ k, (x i j-x k j)*(y i j-y k j)) =
      2*(Fintype.card Q : ℝ)*(∑ i, x i j*y i j) :=
    fun j => pair _ _ (hx.2 j) (hy.2 j)
  unfold rectangles field
  simp only [per, ← mul_sum]
  simp_rw [show ∀ i, (∑ k, ∑ j, (x i j-x k j)*(y i j-y k j)) =
      ∑ j, ∑ k, (x i j-x k j)*(y i j-y k j) from fun _ => sum_comm]
  rw [sum_comm]
  simp only [across, ← mul_sum]
  rw [sum_comm]
  ring

end EquiSymbol.InteractionGrid

#print axioms EquiSymbol.InteractionGrid.invariant
#print axioms EquiSymbol.InteractionGrid.additive
#print axioms EquiSymbol.InteractionGrid.two_by_two
#print axioms EquiSymbol.InteractionGrid.best
#print axioms EquiSymbol.InteractionGrid.pair
#print axioms EquiSymbol.InteractionGrid.collapse
