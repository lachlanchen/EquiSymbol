import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum

/-! A typed answer and a pointer can compete on the same visual evidence. -/
namespace EquiSymbol.MixedQuotes
open Real Finset

noncomputable section
variable {I : Type}

def pool (s : Finset I) (x : I → ℝ) : ℝ := ∑ i ∈ s, exp (x i)

def ordinary (s : Finset I) (x : I → ℝ) := 1 / (1 + pool s x)

def select (s : Finset I) (x : I → ℝ) (i : I) := exp (x i) / (1 + pool s x)

theorem denominator (s : Finset I) (x : I → ℝ) : 0 < 1 + pool s x := by
  apply add_pos_of_pos_of_nonneg one_pos
  exact sum_nonneg fun i _ => (exp_pos (x i)).le

theorem normalized (s : Finset I) (x : I → ℝ) :
    ordinary s x + ∑ i ∈ s, select s x i = 1 := by
  simp only [select, ordinary]
  rw [← Finset.sum_div, ← add_div]
  exact div_self (denominator s x).ne'

/-- All branches reduce to ordinary writing when the address set is empty. -/
theorem empty_page (x : I → ℝ) : ordinary ∅ x = 1 := by
  simp [ordinary, pool]

/-- The common shift leaves the ratios of local choices unchanged. -/
theorem local_odds (a b c : ℝ) :
    exp (a+c) / exp (b+c) = exp a / exp b := by
  rw [exp_add, exp_add, mul_div_mul_right _ _ (exp_pos c).ne']

theorem shifted_pool (s : Finset I) (x : I → ℝ) (c : ℝ) :
    pool s (fun i => x i + c) = pool s x * exp c := by
  simp only [pool, exp_add, sum_mul]

/-- With the outside action fixed, that same shift is visible to the model. -/
theorem outside_odds (s : Finset I) (x : I → ℝ) (i : I) :
    log (select s x i / ordinary s x) = x i := by
  rw [select, ordinary, div_div_div_cancel_right₀ (denominator s x).ne', div_one, log_exp]

theorem prefer_drawing (s : Finset I) (x : I → ℝ) (i : I) :
    ordinary s x < select s x i ↔ 0 < x i := by
  rw [ordinary, select, div_lt_div_right (denominator s x), ← exp_zero, exp_lt_exp]

/-- Two equally ordered lists of drawings can require opposite decisions. -/
theorem shift_decides (s : Finset I) (x : I → ℝ) (i : I) :
    ∃ a b : ℝ, (∀ j k, exp (x j+a) / exp (x k+a) = exp (x j+b) / exp (x k+b)) ∧
        ordinary s (fun j => x j + a) < select s (fun j => x j + a) i ∧
        ¬ ordinary s (fun j => x j + b) < select s (fun j => x j + b) i := by
  refine ⟨1 - x i, -1 - x i, ?_, ?_, ?_⟩
  · intro j k
    rw [local_odds, local_odds]
  · rw [prefer_drawing]
    linarith
  · rw [prefer_drawing]
    linarith

/-- A question-independent distribution must pay for two disjoint correct
actions on the same page. Neither their scores nor the number of other
candidate positions is fixed here. -/
theorem blind_product (p q : ℝ) (hp : 0 ≤ p) (hq : 0 ≤ q) (h : p+q ≤ 1) :
    4 * (p*q) ≤ 1 := by
  have hsq := mul_self_le_mul_self (add_nonneg hp hq) h
  nlinarith [sq_nonneg (p-q)]

theorem blind_nats (p q : ℝ) (hp : 0 < p) (hq : 0 < q) (h : p+q ≤ 1) :
    log 4 ≤ -log p - log q := by
  have small := blind_product p q hp.le hq.le h
  have mono := Real.log_le_log (mul_pos (by norm_num : (0:ℝ) < 4) (mul_pos hp hq)) small
  rw [log_mul (by norm_num) (mul_pos hp hq).ne', log_mul hp.ne' hq.ne', log_one] at mono
  linarith

/-- With one local candidate the bound is attained at zero relative score. -/
theorem equality_one (i : I) (x : I → ℝ) (z : x i = 0) :
    4 * (ordinary {i} x * select {i} x i) = 1 := by
  norm_num [ordinary, select, pool, z]

/-- Credit for choosing a route differs from credit for writing the answer.
The two routes can legitimately yield the very same drawing. -/
theorem ordinary_can_help (w p r : ℝ) (hw : 0 < w) (hr : 0 < r) :
    p < p + w*r := lt_add_of_pos_right p (mul_pos hw hr)

end
end EquiSymbol.MixedQuotes
