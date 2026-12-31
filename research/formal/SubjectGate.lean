import Mathlib.Algebra.BigOperators.Intervals
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith

/-!
# Routing a question by visual relations

A zero factor masks an unoccupied position. The sum over all ordered pairs of
locations requires no square array. Scores and utilities below are real numbers.
-/

noncomputable section
namespace EquiSymbol.SubjectGate

open Finset

def before (gap j : ℕ) (L : ℕ → ℝ) : ℝ :=
  ∑ i ∈ range (j + 1 - gap), L i

theorem indices {n j : ℕ} (hj : j < n) (gap : ℕ) :
    (range n).filter (fun i => i + gap ≤ j) = range (j + 1 - gap) := by
  ext i
  simp only [mem_filter, mem_range]
  omega

theorem advance (g j : ℕ) (ok : g ≤ j+1) (L : ℕ → ℝ) :
    before g (j+1) L = before g j L + L (j+1-g) := by
  unfold before
  rw [show j + 1 + 1 - g = j + 1 - g + 1 by omega, sum_range_succ]

def products (n gap : ℕ) (L R : ℕ → ℝ) : ℝ :=
  ∑ j ∈ range n, ∑ i ∈ (range n).filter (fun i => i + gap ≤ j), L i * R j

theorem scan (n gap : ℕ) (L R : ℕ → ℝ) :
    products n gap L R = ∑ j ∈ range n, before gap j L * R j := by
  refine sum_congr rfl ?_
  intro j hj
  rw [before, indices (mem_range.mp hj), sum_mul]

/-- The same scan with a binary mask in both factors counts the denominator. -/
theorem counted (n gap : ℕ) (active : ℕ → ℝ) :
    (∑ j ∈ range n, before gap j active * active j) =
      products n gap active active := (scan _ _ _ _).symm

theorem factor_sum (d n gap : ℕ) (L R : ℕ → ℕ → ℝ) :
    (∑ j ∈ range n, ∑ i ∈ (range n).filter (fun i => i + gap ≤ j),
      ∑ k ∈ range d, L k i * R k j) =
    ∑ k ∈ range d, ∑ j ∈ range n, before gap j (L k) * R k j := by
  calc
    _ = ∑ j ∈ range n, ∑ k ∈ range d, ∑ i ∈ (range n).filter (fun i => i + gap ≤ j),
          L k i * R k j := by
      refine sum_congr rfl ?_
      intro j _
      rw [sum_comm]
    _ = _ := by
      rw [sum_comm]
      refine sum_congr rfl ?_
      intro k _
      exact scan n gap (L k) (R k)

def choose (p : Bool) (a b : ℝ) : ℝ := if p then b else a

theorem missed (p : Bool) (a b : ℝ) :
    max a b - choose p a b =
      if p then max (a-b) 0 else max (b-a) 0 := by
  cases p <;> simp [choose] <;> rcases le_total a b with h|h
  · rw [max_eq_right h, max_eq_left (sub_nonneg.mpr h)]
  · rw [max_eq_left h, max_eq_right (sub_nonpos.mpr h), sub_self]
  · rw [max_eq_right h, max_eq_right (sub_nonpos.mpr h), sub_self]
  · rw [max_eq_left h, max_eq_left (sub_nonneg.mpr h)]

/-- Strict improvement over both fixed decisions needs enough switches to B
and also enough decisions that stay with A. -/
theorem both_better {α : Type} (S : Finset α) (P : α → Bool) (A B : α → ℝ) :
    max (∑ i ∈ S, A i) (∑ i ∈ S, B i) < (∑ i ∈ S, choose (P i) (A i) (B i)) ↔
      0 < (∑ i ∈ S, if P i then B i - A i else 0) ∧
      0 < (∑ i ∈ S, if P i then 0 else A i - B i) := by
  have hA (i : α) : choose (P i) (A i) (B i) - A i =
      if P i then B i - A i else 0 := by cases h : P i <;> simp [choose, h]
  have hB (i : α) : choose (P i) (A i) (B i) - B i =
      if P i then 0 else A i - B i := by cases h : P i <;> simp [choose, h]
  simp_rw [← hA, ← hB, sum_sub_distrib, sub_pos, max_lt_iff]

end EquiSymbol.SubjectGate
