import Mathlib.Data.Real.Sqrt
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
A code for a class represents the concatenation of dictionary entries.
The normalized concatenation may differ from the original direction. We can
bound that difference for each incoming unit query without storing the original.
These results are about real scores, independent of their machine evaluation.
-/

noncomputable section
namespace EquiSymbol.Direction
open scoped BigOperators

variable {D I : Type} [Fintype D]

def dot (x y : D → ℝ) : ℝ := ∑ i, x i * y i
def residual (x v : D → ℝ) (t : ℝ) (i : D) : ℝ := x i - t * v i

theorem sym (x y : D → ℝ) : dot x y = dot y x := by
  unfold dot
  exact Finset.sum_congr rfl fun i _ => mul_comm _ _

theorem left (x y v : D → ℝ) (t : ℝ) :
    dot (residual x v t) y = dot x y - t * dot v y := by
  simp only [dot, residual, sub_mul, mul_assoc, Finset.sum_sub_distrib, Finset.mul_sum]

theorem square (x y : D → ℝ) :
    dot x y ^ 2 ≤ dot x x * dot y y := by
  simpa only [dot,sq] using Finset.sum_mul_sq_le_sq_mul_sq Finset.univ x y

theorem projected (x y v : D → ℝ) (hv : dot v v = 1) :
    dot (residual x v (dot x v)) (residual y v (dot y v)) =
      dot x y - dot x v * dot y v := by
  rw [left, sym x, left, sym v (residual _ _ _), left, hv, sym y x, sym v x]
  ring

theorem cap (x y v : D → ℝ) (hx : dot x x = 1) (hy : dot y y = 1) (hv : dot v v = 1) :
    (dot x y - dot x v * dot y v)^2 ≤ (1 - dot x v ^ 2)*(1 - dot y v ^ 2) := by
  have h := square (residual x v (dot x v)) (residual y v (dot y v))
  rw [projected x y v hv, projected x x v hv, projected y y v hv, hx, hy] at h
  simpa only [sq] using h

theorem ball (x y v : D → ℝ) (hx : dot x x = 1) (hy : dot y y = 1) (hv : dot v v = 1) :
    (dot x y - dot x v)^2 ≤ 2 - 2*dot y v := by
  have h := square (residual y v 1) x
  rw [left, left, sym y (residual _ _ _), left, sym v (residual _ _ _), left,
    hy, hv, hx, sym v y, sym y x, sym v x] at h
  simpa only [one_mul, mul_one] using
    h.trans_eq (show (1 - 1 * dot y v - 1 * (dot y v - 1 * 1)) * 1 = 2 - 2*dot y v by ring)

/-- Enclose a dot product using only two endpoints of a bin for the row cosine. -/
theorem bin (z s c a b : ℝ) (hs : s^2 ≤ 1)
    (ha : a ≤ c) (hb : c ≤ b)
    (h : (z-s*c)^2 ≤ (1-s^2)*(1-c^2)) :
    let radius := Real.sqrt ((1-s^2)*(1-(max 0 (max a (-b)))^2))
    min (s*a) (s*b) - radius ≤ z ∧ z ≤ max (s*a) (s*b) + radius := by
  have hc : max 0 (max a (-b)) ≤ |c| := by
    exact max_le (abs_nonneg _) (max_le (ha.trans (le_abs_self _))
      ((neg_le_neg hb).trans (neg_le_abs _)))
  have ab : (max 0 (max a (-b)))^2 ≤ c^2 := by
    have t := mul_self_le_mul_self (le_max_left 0 _) hc
    simpa only [← sq, sq_abs] using t
  have g := h.trans (mul_le_mul_of_nonneg_left (sub_le_sub_left ab 1) (sub_nonneg.mpr hs))
  have u := Real.le_sqrt_of_sq_le g
  have l := Real.le_sqrt_of_sq_le (show (-(z-s*c))^2 ≤ _ from (neg_sq _).le.trans g)
  dsimp
  rcases le_total 0 s with pos | neg
  · constructor
    · linarith [min_le_left (s*a) (s*b), mul_le_mul_of_nonneg_left ha pos]
    · linarith [le_max_right (s*a) (s*b), mul_le_mul_of_nonneg_left hb pos]
  · constructor
    · linarith [min_le_right (s*a) (s*b), mul_le_mul_of_nonpos_left hb neg]
    · linarith [le_max_left (s*a) (s*b), mul_le_mul_of_nonpos_left ha neg]

def kept (lo hi : I → ℝ) (i : I) : Prop := ∀ j, lo j ≤ hi i

theorem retains_all_maxima (lo hi exact : I → ℝ)
    (box : ∀ j, lo j ≤ exact j ∧ exact j ≤ hi j)
    {i : I} (h : ∀ j, exact j ≤ exact i) : kept lo hi i := by
  intro j
  exact (box j).1.trans ((h j).trans (box i).2)

/-- Rescoring on the surviving set suffices, even when the exact optimum ties. -/
theorem recover (lo hi exact : I → ℝ)
    (box : ∀ j, lo j ≤ exact j ∧ exact j ≤ hi j)
    {i w : I} (hw : ∀ j, exact j ≤ exact w)
    (h : ∀ j, kept lo hi j → exact j ≤ exact i) : ∀ j, exact j ≤ exact i := by
  intro j
  exact (hw j).trans (h w (retains_all_maxima lo hi exact box hw))

theorem unique (lo hi exact : I → ℝ)
    (box : ∀ j, lo j ≤ exact j ∧ exact j ≤ hi j)
    {i : I} (only : ∀ j, kept lo hi j → j = i)
    {w : I} (hw : ∀ j, exact j ≤ exact w) : w = i :=
  only w (retains_all_maxima lo hi exact box hw)

end EquiSymbol.Direction
