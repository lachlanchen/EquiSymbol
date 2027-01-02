import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.LinearCombination
import Mathlib.Tactic.NormNum

/-!
Scores for a fixed set of candidate locations. At all heads the candidates
are visible both before and after the question. The full normalization
may include different ordinary text at the two query positions.
-/
namespace EquiSymbol.MarkedReading
open Finset Real

noncomputable section
variable {H Q I : Type}

def delta (A : Q → I → ℝ) (p q : Q) (i j : I) :=
  (A p i + A q j) - (A p j + A q i)

def headGain (after before z₁ z₀ : ℝ) :=
  log (exp after / z₁) - log (exp before / z₀)

/-- All other visible positions enter by a term independent of the key. -/
theorem offset (a b : ℝ) {z₁ z₀ : ℝ} (h : 0 < z₁) (g : 0 < z₀) :
    headGain a b z₁ z₀ = (a-b) + (log z₀-log z₁) := by
  rw [headGain, log_div (exp_pos _).ne' h.ne', log_div (exp_pos _).ne' g.ne',
      log_exp, log_exp]
  ring

/-- The decision uses a raw query-key projection. Its margin equals the
margin of a weighted combination of exact changes in log attention. -/
theorem attention_contrast (s : Finset H) (w z₁ z₀ : H → ℝ) (u v : H → I → ℝ)
    (i j : I) (h : ∀ k ∈ s, 0 < z₁ k) (g : ∀ k ∈ s, 0 < z₀ k) :
    (∑ k ∈ s, w k * headGain (u k i) (v k i) (z₁ k) (z₀ k)) -
       (∑ k ∈ s, w k * headGain (u k j) (v k j) (z₁ k) (z₀ k)) =
    (∑ k ∈ s, w k * (u k i - v k i)) - (∑ k ∈ s, w k * (u k j - v k j)) := by
  rw [← sum_sub_distrib, ← sum_sub_distrib]
  refine sum_congr rfl ?_
  intro k hk
  rw [offset _ _ (h k hk) (g k hk), offset _ _ (h k hk) (g k hk)]
  ring

/-- In particular a strictly positive margin has a probability-ratio meaning
even when the two heads normalize over different visible sets of tokens. -/
theorem odds_order (x y : ℝ) : 1 < exp x / exp y ↔ y < x := by
  rw [lt_div_iff (exp_pos y), one_mul, exp_lt_exp]

theorem nuisance (A : Q → I → ℝ) (a : Q → ℝ) (b : I → ℝ) (p q : Q) (i j : I) :
    delta (fun x t => A x t + a x + b t) p q i j = delta A p q i j := by
  simp only [delta]
  ring

/-- Equal rectangle contrasts are equivalent to a row term and a column term.
It suffices to check rectangles with a common anchor corner. -/
theorem identify (A B : Q → I → ℝ) (q : Q) (j : I) :
    (∀ p i, delta A p q i j = delta B p q i j) ↔
    (∃ a : Q → ℝ, ∃ b : I → ℝ, ∀ p i, B p i = A p i + a p + b i) := by
  constructor
  · intro h
    refine ⟨fun p => B p j - A p j, fun i => (B q i - A q i) - (B q j - A q j), ?_⟩
    intro p i
    have hh := h p i
    unfold delta at hh
    linear_combination -hh
  · rintro ⟨a,b,h⟩ p i
    have eq : B = fun x y => A x y + a x + b y := funext fun x => funext (h x)
    rw [eq, nuisance]

def prob (score norm : ℝ) := exp score / norm

/-- Condition two independent choices on using precisely these two different
locations, once each. Their conditional odds depend only on the contrast. -/
theorem conditional_odds (a b c d : ℝ) {r s : ℝ} (hr : 0 < r) (hs : 0 < s) :
    (prob a r * prob d s) / (prob b r * prob c s) = exp ((a+d)-(b+c)) := by
  rw [prob, prob, prob, prob, div_mul_div_comm, div_mul_div_comm,
      exp_sub, exp_add, exp_add]
  exact div_div_div_cancel_right₀ (mul_pos hr hs).ne' _ _

theorem both_imply_pair (A : Q → I → ℝ) (p q : Q) (i j : I)
    (first : A p j < A p i) (second : A q i < A q j) :
    0 < delta A p q i j := by
  unfold delta
  exact sub_pos.mpr (add_lt_add first second)

/-- A strict assignment can coexist with neither individual answer being
correct when there is a third location. The third candidate wins both calls. -/
theorem third_place :
    ∃ A : Bool → ℕ → ℝ, 0 < delta A true false 0 1 ∧
      A true 0 < A true 2 ∧ A false 1 < A false 2 := by
  refine ⟨fun q j => if j = 2 then 4 else if j = (if q then 0 else 1) then 2 else 0, ?_⟩
  simp [delta]
  norm_num


/-- A tangent bound for one categorical cross-entropy. The competing logits can
be a list of drawing scores or the two sums for a matched assignment. Take
A and B as log normalizers, and i as the correct class. -/
theorem softmax_tangent (s : Finset I) (x y : I → ℝ) (i : I) (A B : ℝ)
    (first : ∑ j ∈ s, exp (x j - A) = 1)
    (last : ∑ j ∈ s, exp (y j - B) = 1) :
    (A - x i) + ((∑ j ∈ s, exp (x j - A) * (y j - x j)) - (y i - x i)) ≤
      B - y i := by
  have term (j : I) : exp (x j - A) * (y j - x j) ≤
      (exp (y j - B) - exp (x j - A)) + exp (x j - A) * (B-A) := by
    have h := mul_le_mul_of_nonneg_left
      (add_one_le_exp ((y j - B) - (x j - A))) (exp_pos (x j-A)).le
    rw [← exp_add, add_sub_cancel] at h
    linarith
  have res := sum_le_sum (s := s) fun j _ => term j
  rw [sum_add_distrib, sum_sub_distrib, ← sum_mul, first, last] at res
  linarith

/-- The same first-order inequality holds for any nonnegative mix of
individual and paired training examples. -/
theorem mix_tangent (s : Finset I) (w f g d : I → ℝ)
    (positive : ∀ i ∈ s, 0 ≤ w i) (term : ∀ i ∈ s, f i + d i ≤ g i) :
    (∑ i ∈ s, w i * f i) + (∑ i ∈ s, w i * d i) ≤ ∑ i ∈ s, w i * g i := by
  rw [← sum_add_distrib]
  refine sum_le_sum fun i hi => ?_
  rw [← mul_add]
  exact mul_le_mul_of_nonneg_left (term i hi) (positive i hi)

/-- The numerical bound uses a tangent inequality for the unpenalized objective.
This implication does not assume the optimizer actually reached a minimum. -/
theorem residual_bound (s : Finset H) (grad d : H → ℝ) (f g : ℝ)
    (tangent : f + (∑ k ∈ s, grad k * d k) + (∑ k ∈ s, d k ^ 2) / 200 ≤ g) :
    f - g ≤ 50 * ∑ k ∈ s, grad k ^ 2 := by
  have aux : 0 ≤ (∑ k ∈ s, d k ^ 2) + 200 * (∑ k ∈ s, grad k * d k)
               + 10000 * (∑ k ∈ s, grad k ^ 2) := by
    rw [mul_sum, mul_sum, ← sum_add_distrib, ← sum_add_distrib]
    apply sum_nonneg
    intro k _
    convert sq_nonneg (d k + 100 * grad k) using 1
    ring
  linarith


/-- Regularize the average by one two-hundredth of the squared norm.
The error bound is valid at any iterate in exact arithmetic. -/
theorem fit_gap (s : Finset H) (grad w d : H → ℝ) (f g : ℝ)
    (tangent : f + (∑ k ∈ s, grad k * d k) ≤ g) :
    (f + (∑ k ∈ s, w k ^ 2) / 200) - (g + (∑ k ∈ s, (w k + d k) ^ 2) / 200)
        ≤ 50 * ∑ k ∈ s, (grad k + w k / 100) ^ 2 := by
  apply residual_bound s (fun k => grad k + w k / 100) d
  have identity :
      (∑ k ∈ s, w k ^ 2) +
        200 * (∑ k ∈ s, (grad k + w k / 100) * d k) + (∑ k ∈ s, d k ^ 2)
        = (∑ k ∈ s, (w k + d k) ^ 2) + 200 * (∑ k ∈ s, grad k * d k) := by
    rw [mul_sum, mul_sum, ← sum_add_distrib, ← sum_add_distrib, ← sum_add_distrib]
    exact sum_congr rfl fun k _ => by ring
  linarith

end
end EquiSymbol.MarkedReading
