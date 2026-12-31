import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Positivity

/-!
A fixed picture with two questions, whose accepted numerical replies are
disjoint. Let p,q be their respective probabilities of success, and let r
be the probability of the first answer to the second question. Accumulate
all routes to an accepted value before applying this statement.
-/

noncomputable section
namespace EquiSymbol.ReturnValue

variable {p q r d : ℝ}

theorem movedMass (disjoint : r + q ≤ 1) (movement : p - r ≤ d) :
    p + q ≤ 1 + d := by linarith

theorem valueProduct (hp : 0 ≤ p) (hq : 0 ≤ q)
    (disjoint : r + q ≤ 1) (movement : p - r ≤ d) :
    p * q ≤ ((1+d)/2)^2 := by
  have h := movedMass disjoint movement
  have pair : (p+q)^2 ≤ (1+d)^2 := by
    rw [pow_two, pow_two]
    exact mul_self_le_mul_self (add_nonneg hp hq) h
  nlinarith [sq_nonneg (p-q)]

theorem answerLoss (hp : 0 < p) (hq : 0 < q)
    (disjoint : r + q ≤ 1) (movement : p - r ≤ d) :
    2 * Real.log (2 / (1+d)) ≤ -Real.log p - Real.log q := by
  have hpos : 0 < 1+d := lt_of_lt_of_le (add_pos hp hq) (movedMass disjoint movement)
  have z := Real.log_le_log (mul_pos hp hq)
    (valueProduct hp.le hq.le disjoint movement)
  rw [Real.log_mul hp.ne' hq.ne', Real.log_pow,
    Real.log_div hpos.ne' (by positivity)] at z
  rw [Real.log_div (by positivity) hpos.ne']
  norm_num at z
  linarith

theorem blind (hp : 0 ≤ p) (hq : 0 ≤ q) (disjoint : p+q ≤ 1) :
    p*q ≤ 1/4 := by
  have z := valueProduct hp hq disjoint (show p-p ≤ 0 by linarith)
  norm_num at z
  linarith

theorem attainable (lo : 0 ≤ d) (hi : d ≤ 1) :
    let x := (1+d)/2
    let y := (1-d)/2
    0 ≤ x ∧ 0 ≤ y ∧ x+y=1 ∧ x-y=d ∧ x*x=((1+d)/2)^2 := by
  dsimp
  refine ⟨by linarith, by linarith, by ring, by ring, by ring⟩

theorem fixedMiss {α : Type} {a b : α} (different : a ≠ b) (prediction : α) :
    prediction ≠ a ∨ prediction ≠ b := by
  by_cases h : prediction = a
  · exact Or.inr (by rw [h]; exact different)
  · exact Or.inl h

end EquiSymbol.ReturnValue
