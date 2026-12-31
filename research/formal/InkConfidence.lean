import Mathlib.Data.Real.Basic
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum

/-!
Fix one observed site description. Index the possible readings of its marks by i.
The conditional frequencies w sum to one. Given each reading, p is the true
conditional probability of exact credit. Neither fitted score is assumed to be p.
The equalities are algebraic. The interpretation as risk needs probabilities.
-/

noncomputable section
namespace EquiSymbol.InkConfidence
open Finset

def risk (p q : ℝ) := p * (1 - q)^2 + (1 - p) * q^2

theorem excess (p q : ℝ) : risk p q - risk p p = (q - p)^2 := by
  unfold risk
  ring

/-- The realised score gain splits into alignment with the old error and a cost. -/
theorem alignment (y a b : ℝ) :
    (y - a)^2 - (y - b)^2 = 2 * (y - a) * (b - a) - (b - a)^2 := by
  ring

variable {I : Type}

theorem refinement (s : Finset I) (w p b : I → ℝ) (m a : ℝ)
    (hw : ∑ i ∈ s, w i = 1) (hm : ∑ i ∈ s, w i * p i = m) :
    ∑ i ∈ s, w i * (risk (p i) a - risk (p i) (b i)) =
      ∑ i ∈ s, w i * (p i - m)^2 + (a - m)^2 -
      ∑ i ∈ s, w i * (b i - p i)^2 := by
  calc
    _ = ∑ i ∈ s, (w i * (p i - m)^2 + w i * (a - m)^2 -
            w i * (b i - p i)^2 + (w i * p i - w i * m) * (2 * (m - a))) := by
      apply sum_congr rfl
      intro i _
      unfold risk
      ring
    _ = _ := by
      simp only [sum_add_distrib, sum_sub_distrib, ← sum_mul, hw, hm, one_mul, sub_self,
        zero_mul, add_zero]

/-- For a calibrated site score, the new fit must beat the conditional variance budget. -/
theorem gain_iff (s : Finset I) (w p b : I → ℝ) (m : ℝ)
    (hw : ∑ i ∈ s, w i = 1) (hm : ∑ i ∈ s, w i * p i = m) :
    0 < ∑ i ∈ s, w i * (risk (p i) m - risk (p i) (b i)) ↔
    ∑ i ∈ s, w i * (b i - p i)^2 < ∑ i ∈ s, w i * (p i - m)^2 := by
  rw [refinement s w p b m m hw hm]
  simp [sub_pos]

theorem no_gain_if_sufficient (s : Finset I) (w b : I → ℝ) (m : ℝ)
    (hw : ∀ i ∈ s, 0 ≤ w i) :
    ∑ i ∈ s, w i * (risk m m - risk m (b i)) ≤ 0 := by
  apply sum_nonpos
  intro i hi
  apply mul_nonpos_of_nonneg_of_nonpos (hw i hi)
  linarith [excess m (b i), sq_nonneg (b i - m)]

def credit (p : ℝ) := p - 4 * (1 - p)
def pay (p q : ℝ) := if 4/5 ≤ q then credit p else 0

theorem threshold (p : ℝ) : 0 ≤ credit p ↔ 4/5 ≤ p := by
  unfold credit
  constructor <;> intro h <;> linarith

theorem optimal (p q : ℝ) : pay p q ≤ pay p p := by
  unfold pay credit
  split_ifs <;> linarith

theorem cost_of_error (p q : ℝ) :
    (pay p p - pay p q)^2 ≤ 25 * (risk p q - risk p p) := by
  rw [excess]
  unfold pay credit
  split_ifs
  · simp only [sub_self]
    nlinarith [sq_nonneg (q-p)]
  · have h' : 5*p-4 ≤ 5*(p-q) := by linarith
    nlinarith [mul_nonneg (sub_nonneg.mpr h') (show 0 ≤ 5*(p-q)+(5*p-4) by linarith)]
  · have h' : 4-5*p ≤ 5*(q-p) := by linarith
    nlinarith [mul_nonneg (sub_nonneg.mpr h') (show 0 ≤ 5*(q-p)+(4-5*p) by linarith)]
  · simp only [sub_self]
    nlinarith [sq_nonneg (q-p)]

/-- A closer prediction can still select the wrong action near the threshold. -/
theorem reversal :
    risk (79/100) (81/100) < risk (79/100) (7/10) ∧
      pay (79/100) (81/100) < pay (79/100) (7/10) := by
  norm_num [pay, risk, credit]

end EquiSymbol.InkConfidence
