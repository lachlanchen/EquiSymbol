import Mathlib.Algebra.BigOperators.Intervals
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum

/-!
The finite set is the set of legal physical actions. The same displayed number
can have more than one explanation. An empty decision contributes weight one.
For an arithmetic pair the inputs L,R are the two nonnegative square roots of
local evidence, so their product is the geometric mean.
-/
noncomputable section
namespace EquiSymbol.AnswerAddress
open Finset

variable {α : Type}

def value (S : Finset α) (p e : α → ℝ) : ℝ := ∑ i ∈ S, p i * e i

theorem value_nonneg (S : Finset α) (p e : α → ℝ)
    (hp : ∀ i ∈ S, 0 ≤ p i) (he : ∀ i ∈ S, 0 ≤ e i) : 0 ≤ value S p e := by
  exact sum_nonneg fun i hi => mul_nonneg (hp i hi) (he i hi)

/-- The normalized empty and nonempty choices exhaust the law. -/
theorem together (S : Finset α) (p e : α → ℝ)
    (hp : ∀ i ∈ S, 0 ≤ p i) (he : ∀ i ∈ S, 0 ≤ e i) :
    1 / (1 + value S p e) +
      (∑ i ∈ S, p i * e i / (1 + value S p e)) = 1 := by
  have ht := value_nonneg S p e hp he
  rw [← sum_div, ← add_div]
  exact div_self (show (1 + value S p e) ≠ 0 by linarith)

/-- Reweighting all actions in one branch and normalizing inside it only
requires one scalar adjustment to the probability of the branch. -/
theorem factor (b n d x : ℝ) (hn : 0 < n) :
    (b * n / d) * (x / n) = b * x / d := by
  calc
    _ = (b * x / d) * (n / n) := by ring
    _ = _ := by rw [div_self hn.ne', mul_one]

theorem same_evidence (S : Finset α) (p : α → ℝ) (a : ℝ)
    (h : ∑ i ∈ S, p i = 1) :
    value S p (fun _ => a) = a := by
  simp only [value, ← sum_mul, h, one_mul]

/-- A citation with several aliases must be compared against other alias
classes after pooling. All use the same positive denominator. -/
theorem pooled_order (A B : Finset α) (p e : α → ℝ) (d : ℝ) (hd : 0 < d) :
    (∑ i ∈ A, p i * e i / d) > (∑ i ∈ B, p i * e i / d) ↔
    value A p e > value B p e := by
  rw [← sum_div, ← sum_div, gt_iff_lt, div_lt_div_right hd]
  rfl

theorem survives (A B : Finset α) (p e : α → ℝ) (lo hi : ℝ)
    (hp : ∀ i, 0 ≤ p i) (hl : ∀ i ∈ A, lo ≤ e i) (hh : ∀ i ∈ B, e i ≤ hi)
    (gap : (∑ i ∈ B, p i) * hi < (∑ i ∈ A, p i) * lo) :
    value B p e < value A p e := by
  simp only [sum_mul] at gap
  exact lt_of_le_of_lt (sum_le_sum fun i h => mul_le_mul_of_nonneg_left (hh i h) (hp i))
    (lt_of_lt_of_le gap (sum_le_sum fun i h => mul_le_mul_of_nonneg_left (hl i h) (hp i)))

/-- Exact cost of requiring support at both endpoints, relative to drawing
one endpoint uniformly from each pair. This is a mass identity before
normalization, not an error bound. -/
theorem two_locations (S : Finset α) (p L R : α → ℝ) :
    value S p (fun i => ((L i)^2 + (R i)^2)/2) -
    value S p (fun i => L i * R i) =
    ∑ i ∈ S, p i * (L i - R i)^2/2 := by
  rw [value, value, ← sum_sub_distrib]
  exact sum_congr rfl fun i _ => by ring

theorem two_locations_le (S : Finset α) (p L R : α → ℝ) (hp : ∀ i ∈ S, 0 ≤ p i) :
    value S p (fun i => L i * R i) ≤
    value S p (fun i => ((L i)^2 + (R i)^2)/2) := by
  rw [← sub_nonneg, two_locations]
  exact sum_nonneg fun i hi =>
    div_nonneg (mul_nonneg (hp i hi) (sq_nonneg _)) (by norm_num)

theorem equal_endpoints (S : Finset α) (p L R : α → ℝ)
    (hp : ∀ i ∈ S, 0 < p i) :
    value S p (fun i => ((L i)^2 + (R i)^2)/2) =
    value S p (fun i => L i * R i) ↔ ∀ i ∈ S, L i = R i := by
  rw [← sub_eq_zero, two_locations,
    sum_eq_zero_iff_of_nonneg (fun i hi =>
      div_nonneg (mul_nonneg (hp i hi).le (sq_nonneg _)) (by norm_num))]
  constructor
  · intro h i hi
    by_contra hn
    have ht : 0 < p i * (L i - R i)^2/2 :=
      div_pos (mul_pos (hp i hi) (sq_pos_of_ne_zero (sub_ne_zero.mpr hn))) (by norm_num)
    exact ht.ne' (h i hi)
  · intro h i hi
    simp [h i hi]

end EquiSymbol.AnswerAddress
