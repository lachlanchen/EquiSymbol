import Mathlib.Data.Fintype.BigOperators
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Algebra.BigOperators.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum

/- A unit target is an average of original contextual directions, followed by
normalization. Coordinate sets can include all hidden positions of a page. -/
noncomputable section
namespace EquiSymbol.VisualRoles
open Finset
variable {I : Type*} [Fintype I]

def err (x y : I → ℝ) := ∑ i, (x i - y i)^2
def sep (w x : I → ℝ) := ∑ i, w i * x i

theorem err_pos (x y : I → ℝ) : 0 ≤ err x y :=
  sum_nonneg fun i _ ↦ sq_nonneg (x i - y i)

theorem without_question (p t u : I → ℝ) :
    err t u ≤ 2 * (err p t + err p u) := by
  unfold err
  rw [← sum_add_distrib, mul_sum]
  apply sum_le_sum
  intro i _
  nlinarith [sq_nonneg (2 * p i - t i - u i)]

theorem must_distinguish (p q t u : I → ℝ)
    (low : 2 * (err p t + err q u) < err t u) : p ≠ q := by
  intro h
  subst q
  exact (not_lt_of_ge (without_question p t u)) low

theorem hidden_margin (p t w : I → ℝ) (c : ℝ) :
    4*c * (sep w t - sep w p) ≤ (∑ i, (w i)^2) + 4*c^2 * err p t := by
  unfold err sep
  rw [← sum_sub_distrib, mul_sum, mul_sum, ← sum_add_distrib]
  apply sum_le_sum
  intro i _
  nlinarith [sq_nonneg (w i - 2*c*(t i-p i))]

theorem margin_transfer (p t w : I → ℝ) (c gap residual bias : ℝ)
    (hc : 0 < c)
    (link : sep w p + bias ≤ gap + residual)
    (enough : (∑ i, (w i)^2) + 4*c^2 * err p t < 4*c * (sep w t + bias - residual)) :
    0 < gap := by
  have pos : 0 < 4*c := mul_pos (by norm_num) hc
  have pm : 0 < 4*c * (sep w p + bias - residual) := by
    linarith [hidden_margin p t w c]
  have a : 0 < sep w p + bias - residual := pos_of_mul_pos_right pm (le_of_lt pos)
  linarith

/-- For a single correct action the competing answer may be any text span, not
just the other proposed drawing. Apply separately to all four requests. -/
theorem all_wrong_intervals {A : Type*} (p t : I → ℝ) (w : A → I → ℝ)
    (bias residual scale score : A → ℝ) (yes : A) (wrong : A → Prop)
    (pos : ∀ a, wrong a → 0 < scale a)
    (links : ∀ a, wrong a → sep (w a) p + bias a ≤ score yes - score a + residual a)
    (safe : ∀ a, wrong a → (∑ i, (w a i)^2) + 4*(scale a)^2 * err p t <
        4*scale a * (sep (w a) t + bias a - residual a)) :
    ∀ a, wrong a → score a < score yes := by
  intro a ha
  exact sub_pos.mp (margin_transfer p t (w a) (scale a) (score yes-score a)
    (residual a) (bias a) (pos a ha) (links a ha) (safe a ha))

/-- A constant answer independent of the prediction can always reverse a
pair, including when the targets are predicted exactly. -/
theorem unplugged (t : I → ℝ) :
    ∃ (p : I → ℝ) (trueScore wrongScore : ℝ),
      err p t = 0 ∧ trueScore < wrongScore := by
  exact ⟨t, 0, 1, by simp [err], zero_lt_one⟩

theorem parameter_limit :
    (20519132 : ℕ) + 406339 + 6 * 16 * 384 * 8 + 96 + 384 =
      21220863 ∧ (21220863 : ℕ) * 100 ≤ 2127532032 := by decide

end EquiSymbol.VisualRoles
