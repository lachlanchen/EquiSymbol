import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.BigOperators.Ring
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! Four placements of the same two drawings. Bounds apply to the per-question
part of the actual objective, before corpus weighting or auxiliary penalties.
No decoder changes, gold constraints, or choice of tie-break are required. -/
namespace EquiSymbol.QuestionCoverage
open Finset

abbrev Layout := Fin 4

noncomputable def coupled (loss : Layout → ℝ) (M : ℝ) : ℝ :=
  (∑ i, loss i) / 8 + M / 2

/-- Each of the four worlds must keep at least an eighth of the weight.
An adversary is free to place the other half wherever it hurts most. -/
theorem upper (loss w : Layout → ℝ) (M : ℝ)
    (large : ∀ i, loss i ≤ M)
    (budget : ∑ i, w i = 1) (floor : ∀ i, 1/8 ≤ w i) :
    (∑ i, w i * loss i) ≤ coupled loss M := by
  have h := Finset.sum_le_sum (s := Finset.univ)
    (fun i _ ↦ mul_le_mul_of_nonneg_left (large i) (sub_nonneg.mpr (floor i)))
  simp_rw [sub_mul, sum_sub_distrib, ← sum_mul, ← mul_sum] at h
  simp [budget] at h
  rw [← one_div (8 : ℝ)] at h
  unfold coupled
  linarith

theorem attainment (loss : Layout → ℝ) (j : Layout) :
    ∃ w : Layout → ℝ, (∑ i, w i) = 1 ∧ (∀ i, 1/8 ≤ w i) ∧
       (∑ i, w i * loss i) = coupled loss (loss j) := by
  refine ⟨fun i => 1/8 + if i = j then 1/2 else 0, ?_, ?_, ?_⟩
  · simp [sum_add_distrib]
    norm_num
  · intro i
    dsimp only
    split <;> norm_num
  · simp [add_mul, sum_add_distrib, ite_mul, ← mul_sum, coupled]
    ring

/-- If a wrong location ties or beats every member of the valid set, its
probability competes with every accepted address. Distinct addresses only. -/
theorem failed_choice {X : Type*} (s : Finset X) (p : X → ℝ) (b : X)
    (big : ∀ i ∈ s, p i ≤ p b) (total : (∑ i ∈ s, p i) + p b ≤ 1) :
    (∑ i ∈ s, p i) ≤ (s.card : ℝ) / (s.card + 1 : ℝ) := by
  have h : (∑ i ∈ s, p i) ≤ (s.card : ℝ) * p b := by
    simpa [nsmul_eq_mul] using sum_le_card_nsmul s p (p b) big
  have c : 0 ≤ (s.card : ℝ) := by positivity
  apply (le_div_iff₀ (by linarith : 0 < (s.card : ℝ) + 1)).mpr
  nlinarith only [mul_le_mul_of_nonneg_left total c,h]

/-- Apply to any admissible softmax with a nonempty accepted set. -/
theorem location_floor {X : Type*} [Fintype X] (s : Finset X) (p : X → ℝ)
    (b : X) (outside : b ∉ s) (big : ∀ i ∈ s, p i ≤ p b)
    (pos : 0 < ∑ i ∈ s, p i) (nn : ∀ i, 0 ≤ p i) (norm : ∑ i, p i = 1) :
    -Real.log ((s.card : ℝ) / (s.card + 1 : ℝ)) ≤ -Real.log (∑ i ∈ s, p i) := by
  classical
  have total : (∑ i ∈ s, p i) + p b ≤ 1 := by
    rw [add_comm, ← sum_insert outside, ← norm]
    exact sum_le_sum_of_subset_of_nonneg (subset_univ _) (fun i _ _ ↦ nn i)
  exact neg_le_neg (Real.log_le_log pos (failed_choice s p b big total))

theorem protects_each (loss : Layout → ℝ) (M : ℝ) (j : Layout)
    (nn : ∀ i, 0 ≤ loss i) (large : ∀ i, loss i ≤ M) :
    5/8 * loss j ≤ coupled loss M := by
  have h : loss j ≤ ∑ i, loss i :=
    single_le_sum (s := univ) (f := loss) (fun i _ ↦ nn i) (mem_univ j)
  unfold coupled
  linarith [large j]

theorem tight (j : Layout) (d : ℝ) :
    coupled (fun i => if i = j then d else 0) d = 5/8 * d := by
  simp [coupled]
  ring

/-- The sharp factor per failed question and layout is 5/16 for a pair,
compared with 1/8 for the average of eight individual losses. -/
theorem all_layouts (a b : Layout → ℝ) (A B c : ℝ)
    (pa : ∀ i, 0 ≤ a i) (pb : ∀ i, 0 ≤ b i)
    (la : ∀ i, a i ≤ A) (lb : ∀ i, b i ≤ B)
    (low : (coupled a A + coupled b B)/2 < 5/16 * c) :
    ∀ i, a i < c ∧ b i < c := by
  intro i
  have u := protects_each a A i pa la
  have v := protects_each b B i pb lb
  constructor <;> linarith [pa i,pb i]

/-- With a common location law on a page, disjoint answer sets cannot
both be probable. Works even when the two sets have different sizes. -/
theorem ignores_question (x y : ℝ) (px : 0 < x) (py : 0 < y) (disjoint : x + y ≤ 1) :
    Real.log 2 ≤ (-Real.log x + -Real.log y)/2 := by
  have h : 2 * 2 * (x * y) ≤ 1 := by
    nlinarith [sq_nonneg (x-y),
      mul_le_mul_of_nonneg_left disjoint (by linarith : 0 ≤ x+y)]
  have l := Real.log_le_log (by positivity) h
  rw [Real.log_one,Real.log_mul (by norm_num) (by positivity),
      Real.log_mul (by norm_num) (by norm_num),Real.log_mul px.ne' py.ne'] at l
  linarith

theorem pair_penalty (x y : ℝ) :
    Real.log (1 + Real.exp (-((x-y)+(y-x)))) = Real.log 2 := by
  rw [show (x-y)+(y-x)=0 by ring, neg_zero, Real.exp_zero]
  norm_num

end EquiSymbol.QuestionCoverage
