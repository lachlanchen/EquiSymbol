import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-!
Question evidence. The reader is fixed. We compare two placements of the
mixture over i. All displayed variables here are masses or likelihood ratios,
not the activations before exponentiation.
-/

open Finset

namespace EquiSymbol.QuestionEvidence

variable {α : Type} (s : Finset α)

noncomputable def atSource (w : ℝ) (b : ℕ → ℝ) (n : ℕ) : ℝ :=
  w * ∏ t ∈ range n, b t / w

theorem update (w : ℝ) (b : ℕ → ℝ) (n : ℕ) :
    atSource w b (n+1) = atSource w b n * (b n / w) := by
  unfold atSource
  rw [prod_range_succ, mul_assoc]

theorem first (w : ℝ) (b : ℕ → ℝ) (h : 0 < w) :
    atSource w b 1 = b 0 := by
  rw [show 1 = 0+1 from rfl, update]
  simp only [atSource, range_zero, prod_empty, mul_one]
  field_simp

theorem commonDenominator (w : α → ℝ) (a : α → ℕ → ℝ) (d : ℕ → ℝ)
    (n : ℕ) (hw : ∀ i ∈ s, 0 < w i) :
    (∑ i ∈ s, atSource (w i) (fun t => w i * a i t / d t) n) =
    (∑ i ∈ s, w i * ∏ t ∈ range n, a i t) / ∏ t ∈ range n, d t := by
  rw [Finset.sum_div]
  apply sum_congr rfl
  intro i hi
  unfold atSource
  have h : w i ≠ 0 := ne_of_gt (hw i hi)
  have eq : ∀ t : ℕ, (w i * a i t / d t) / w i = a i t / d t := by
    intro t
    rw [div_right_comm, mul_div_cancel_left₀ _ h]
  simp_rw [eq]
  rw [prod_div_distrib, mul_div_assoc]

theorem independentDenominator (w : α → ℝ) (a : α → ℕ → ℝ) (d : ℕ → ℝ)
    (n : ℕ) :
    (∏ t ∈ range n, ∑ i ∈ s, w i * a i t / d t) =
    (∏ t ∈ range n, ∑ i ∈ s, w i * a i t) / ∏ t ∈ range n, d t := by
  simp_rw [← Finset.sum_div]
  rw [prod_div_distrib]

theorem twoTurnGap (w x y : α → ℝ) (h : ∑ i ∈ s, w i = 1) :
    (∑ i ∈ s, w i * x i * y i) -
    (∑ i ∈ s, w i * x i) * ∑ i ∈ s, w i * y i =
    ∑ i ∈ s, w i * (x i - ∑ j ∈ s, w j * x j) *
      (y i - ∑ j ∈ s, w j * y j) := by
  let a := ∑ i ∈ s, w i * x i
  let b := ∑ i ∈ s, w i * y i
  have expand (i : α) : w i * (x i - a) * (y i - b) =
      w i * x i * y i - w i * x i * b - w i * y i * a + w i * (a * b) := by
    ring
  change (∑ i ∈ s, w i * x i * y i) - a * b =
    ∑ i ∈ s, w i * (x i - a) * (y i - b)
  simp_rw [expand]
  rw [sum_add_distrib, sum_sub_distrib, sum_sub_distrib, ← sum_mul,
    ← sum_mul, ← sum_mul, h]
  change _ = (∑ i ∈ s, w i * x i * y i) - a * b - b * a + 1 * (a * b)
  ring

theorem pairGap (w x y a b : ℝ) :
    (w*x*a + (1-w)*y*b) - (w*x + (1-w)*y) * (w*a + (1-w)*b) =
    w*(1-w)*(x-y)*(a-b) := by
  ring

theorem changesDecision :
    let u := (3 : ℝ)/2
    let v := (1 : ℝ)/4
    (u^2 + v^2)/2 > 1 ∧ ((u+v)/2)^2 < 1 ∧
    ((2+v)/2)^2 > 1 ∧ 2*v < 1 := by
  norm_num

end EquiSymbol.QuestionEvidence
