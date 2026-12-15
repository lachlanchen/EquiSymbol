import Mathlib.Algebra.BigOperators.Ring
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! A comparison at whole visual addresses. No assumption about
    the calibration of scores, or what a given page means. -/

namespace EquiSymbol.Contrast

noncomputable def weight (p q : ℝ) := p ^ 2 / (p + q)

lemma lower {p q : ℝ} (hp : 0 < p) (hq : 0 ≤ q) (ht : q ≤ 1) :
    p ^ 2 / (p + 1) ≤ weight p q := by
  unfold weight
  exact div_le_div_of_nonneg_left (sq_nonneg p) (by linarith) (by linarith)

lemma upper {p q : ℝ} (hp : 0 < p) (hq : 0 ≤ q) :
    weight p q ≤ p := by
  unfold weight
  rw [div_le_iff₀ (by linarith : 0 < p + q)]
  nlinarith [mul_nonneg hp.le hq]

lemma unchanged {p : ℝ} (hp : 0 < p) : weight p p = p / 2 := by
  unfold weight
  rw [div_eq_div_iff (by linarith : p + p ≠ 0) (by linarith : (2:ℝ) ≠ 0)]
  ring

variable {I : Type}

theorem early {p q : I → ℝ} {i : I} (hp : ∀ j, 0 < p j)
    (hq : ∀ j, 0 ≤ q j) (ht : q i ≤ 1)
    (lead : ∀ j, j ≠ i → p j < p i ^ 2 / (p i + 1)) :
    ∀ j, j ≠ i → weight (p j) (q j) < weight (p i) (q i) := by
  intro j hj
  exact lt_of_le_of_lt (upper (hp j) (hq j))
    (lt_of_lt_of_le (lead j hj) (lower (hp i) (hq i) ht))

lemma empty {p : ℝ} (hp : 0 < p) : weight p 0 = p := by
  unfold weight
  rw [add_zero, div_eq_iff hp.ne']
  ring

variable [Fintype I]

theorem sharp [DecidableEq I] {p : I → ℝ} {i j : I} (hne : j ≠ i)
    (hj : 0 < p j) (small : p i ^ 2 / (p i + 1) ≤ p j) :
    ∃ q : I → ℝ, (∀ k, 0 ≤ q k) ∧ (∑ k, q k) = 1 ∧
      weight (p i) (q i) ≤ weight (p j) (q j) := by
  refine ⟨fun k => if k = i then 1 else 0, ?_, ?_, ?_⟩
  · intro k
    by_cases e : k = i <;> simp [e]
  · simp
  · simp only [if_pos rfl, if_neg hne, empty hj]
    exact small

lemma localMass {p q : ℝ} (hp : 0 < p) (hq : 0 ≤ q) :
    4 * weight p q = 3*p - q + (p-q)^2/(p+q) := by
  unfold weight
  have d : p + q ≠ 0 := by linarith
  field_simp
  ring

theorem triangular {p q : I → ℝ} (hp : ∀ i, 0 < p i)
    (hq : ∀ i, 0 ≤ q i) (ap : ∑ i, p i = 1) (aq : ∑ i, q i = 1) :
    4 * (∑ i, weight (p i) (q i)) = 2 + ∑ i, (p i - q i)^2 / (p i + q i) := by
  calc
    _ = ∑ i, (3*p i - q i + (p i-q i)^2/(p i+q i)) := by
      rw [Finset.mul_sum]
      exact Finset.sum_congr rfl (fun i _ => localMass (hp i) (hq i))
    _ = _ := by
      rw [Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum, ap, aq]
      ring

theorem admissible {p q : I → ℝ} (hp : ∀ i, 0 < p i)
    (hq : ∀ i, 0 ≤ q i) (ap : ∑ i, p i = 1) (aq : ∑ i, q i = 1) :
    1/2 ≤ (∑ i, weight (p i) (q i)) ∧ (∑ i, weight (p i) (q i)) ≤ 1 := by
  constructor
  · have h : 0 ≤ ∑ i, (p i-q i)^2/(p i+q i) :=
      Finset.sum_nonneg (fun i _ => div_nonneg (sq_nonneg _) (add_nonneg (hp i).le (hq i)))
    linarith [triangular hp hq ap aq]
  · exact (Finset.sum_le_sum (fun i _ => upper (hp i) (hq i))).trans ap.le

end EquiSymbol.Contrast
