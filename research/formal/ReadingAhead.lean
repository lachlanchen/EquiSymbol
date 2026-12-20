import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.BigOperators.Ring
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
Two different answers share a training batch. The first and second
rows have logits (a,b) and (c,d) on those two answers. Their normalizers
also include every other answer in the batch. No premise concerns the
writer's generated answers.
-/
noncomputable section
namespace EquiSymbol.ReadingAhead

def margin (a b c d : ℝ) := a - b + (d - c)

theorem additive_cancel (a b c d i j k l : ℝ) :
    margin (a+i+k) (b+i+l) (c+j+k) (d+j+l) = margin a b c d := by
  unfold margin
  ring

variable {D : Type} [Fintype D]

def dot (u v : D → ℝ) := ∑ i, u i * v i

theorem change (x y h k : D → ℝ) (β : ℝ) :
    margin (β * dot x h) (β * dot x k) (β * dot y h) (β * dot y k) =
      β * dot (fun i => x i - y i) (fun i => h i - k i) := by
  unfold dot margin
  simp only [Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl fun i _ => by ring

theorem common_prompt (x h k : D → ℝ) (β : ℝ) :
    margin (β * dot x h) (β * dot x k) (β * dot x h) (β * dot x k) = 0 := by
  unfold margin
  ring

/-- Whole softmax rows may also have other columns. -/
theorem pair_vs_rest (a b Z : ℝ)
    (h : Real.exp a + Real.exp b ≤ Z) :
    Real.exp a / Z * (1 + Real.exp (b - a)) ≤ 1 := by
  have hp : 0 < Z := lt_of_lt_of_le (add_pos (Real.exp_pos _) (Real.exp_pos _)) h
  rw [div_mul_eq_mul_div, div_le_iff₀ hp, mul_add, mul_one, one_mul,
      ← Real.exp_add, show a + (b - a) = b by ring]
  exact h

/-- The two wrong-to-right odds have a known product. The minimum
penalty at fixed margin occurs when their logs agree. -/
theorem odds (u v : ℝ) :
    (1 + Real.exp ((u+v)/2))^2 ≤ (1 + Real.exp u)*(1 + Real.exp v) := by
  let p := Real.exp (u/2)
  let q := Real.exp (v/2)
  have hu : Real.exp u = p*p := by
    dsimp only [p]
    rw [← Real.exp_add, add_halves]
  have hv : Real.exp v = q*q := by
    dsimp only [q]
    rw [← Real.exp_add, add_halves]
  have h : Real.exp ((u+v)/2) = p*q := by
    dsimp only [p,q]
    rw [add_div, Real.exp_add]
  rw [hu, hv, h]
  nlinarith [sq_nonneg (p-q)]

/-- A partially observed 2-by-2 softmax table, embedded in arbitrarily
many other columns. x and z are the probabilities on the correct diagonal. -/
theorem envelope (a b c d Z W : ℝ)
    (hZ : Real.exp a + Real.exp b ≤ Z) (hW : Real.exp d + Real.exp c ≤ W) :
    (Real.exp a / Z * (Real.exp d / W)) *
       (1 + Real.exp (-(margin a b c d)/2))^2 ≤ 1 := by
  have hz := lt_of_lt_of_le (add_pos (Real.exp_pos _) (Real.exp_pos _)) hZ
  have hw := lt_of_lt_of_le (add_pos (Real.exp_pos _) (Real.exp_pos _)) hW
  have hx := div_pos (Real.exp_pos a) hz
  have hy := div_pos (Real.exp_pos d) hw
  have h := mul_le_mul_of_nonneg_left (odds (b-a) (c-d)) (mul_pos hx hy).le
  rw [show -(margin a b c d)/2 = (b-a+(c-d))/2 by unfold margin; ring]
  refine h.trans ?_
  rw [mul_mul_mul_comm]
  have e := mul_le_mul_of_nonneg_right (pair_vs_rest _ _ _ hZ)
    (mul_pos hy (add_pos zero_lt_one (Real.exp_pos (c-d)))).le
  rw [one_mul] at e
  exact e.trans (pair_vs_rest _ _ _ hW)

theorem certificate (a b c d Z W : ℝ)
    (hZ : Real.exp a + Real.exp b ≤ Z) (hW : Real.exp d + Real.exp c ≤ W)
    (h : 1/4 < Real.exp a / Z * (Real.exp d / W)) :
    0 < margin a b c d := by
  by_contra h0
  have h1 : 1 ≤ Real.exp (-(margin a b c d)/2) :=
    Real.one_le_exp_iff.mpr (by linarith [not_lt.mp h0])
  have h2 : 4 ≤ (1 + Real.exp (-(margin a b c d)/2))^2 := by
    nlinarith [sq_nonneg (Real.exp (-(margin a b c d)/2) - 1)]
  have h3 := mul_le_mul_of_nonneg_left h2 (lt_trans (by norm_num) h).le
  linarith [h3, envelope a b c d Z W hZ hW]

/-- Equal binary rows attain the envelope at every possible margin. -/
theorem sharp (s : ℝ) :
    margin 0 (-s/2) (-s/2) 0 = s ∧
    (Real.exp 0 / (Real.exp 0 + Real.exp (-s/2)) *
      (Real.exp 0 / (Real.exp 0 + Real.exp (-s/2)))) *
      (1 + Real.exp (-s/2))^2 = 1 := by
  constructor
  · unfold margin
    ring
  · rw [Real.exp_zero, sq, mul_mul_mul_comm]
    have e : 0 < 1 + Real.exp (-s/2) := add_pos zero_lt_one (Real.exp_pos _)
    rw [div_mul_cancel₀ _ e.ne', one_mul]

end EquiSymbol.ReadingAhead
