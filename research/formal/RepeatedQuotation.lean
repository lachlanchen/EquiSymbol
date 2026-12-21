import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
A point reader consumes the first winning address and a probability at
each queried address. Its alphabet probabilities can be recovered after
the question arrives, without forming a soft average of all value vectors.
The statement concerns exact real arithmetic at one non-gap site.
-/

noncomputable section
namespace EquiSymbol.RepeatedQuotation

open Finset

variable {I : Type} [Fintype I]

def mass (s : Finset I) (x : I → ℝ) (h : ℝ) :=
  ∑ i ∈ s, Real.exp (x i - h)

def law (x : I → ℝ) (i : I) := Real.exp (x i) / mass univ x 0

theorem positive (x : I → ℝ) (i : I) : 0 < mass univ x 0 :=
  sum_pos (fun a _ => Real.exp_pos (x a - 0)) ⟨i, mem_univ i⟩

omit [Fintype I] in
theorem shift (s : Finset I) (x : I → ℝ) (a b : ℝ) :
    Real.exp (a-b) * mass s x a = mass s x b := by
  unfold mass
  rw [mul_sum]
  exact sum_congr rfl (fun i _ => by rw [← Real.exp_add]; congr 1; ring)

omit [Fintype I] in
/-- The old maximum a can change after every block. -/
theorem append [DecidableEq I] {s t : Finset I} (hd : Disjoint s t) (x : I → ℝ) (a b : ℝ) :
    Real.exp (a-b) * mass s x a + mass t x b = mass (s ∪ t) x b := by
  rw [shift]
  exact (sum_union hd).symm

theorem recover (x : I → ℝ) (i : I) (h : ℝ) :
    Real.exp (x i - h) / mass univ x h = law x i := by
  rw [← shift univ x 0 h, show x i-h = (0-h) + x i by ring, Real.exp_add]
  exact mul_div_mul_left _ _ (Real.exp_pos (0-h)).ne'

theorem confidence (x : I → ℝ) (i : I) : 1 / mass univ x (x i) = law x i := by
  simpa using recover x i (x i)

theorem log_odds (x : I → ℝ) (i j : I) :
    law x i / law x j = Real.exp (x i - x j) := by
  unfold law
  rw [div_div_div_cancel_right₀ (positive x i).ne',Real.exp_sub]

/-- Exactly which different score vectors are indistinguishable to all
possible singleton queries? The only freedom is one common offset. -/
theorem indistinguishable (x y : I → ℝ) (j : I) :
    (∀ i, law x i = law y i) ↔ ∃ b, ∀ i, x i = y i + b := by
  constructor
  · intro h
    refine ⟨x j-y j,fun i => ?_⟩
    have a : Real.exp (x i - x j) = Real.exp (y i - y j) := by
      rw [← log_odds,← log_odds,h i,h j]
    have b := Real.exp_injective a
    linarith
  · rintro ⟨b,h⟩ i
    rw [← recover x i b, ← recover y i 0]
    have p : mass univ x b = mass univ y 0 :=
      sum_congr rfl (fun k _ => by simp [h k])
    rw [p,h i]
    simp

theorem preserve_ties {x y : I → ℝ} (a : ∀ i, law x i = law y i) (i j : I) :
    x i ≤ x j ↔ y i ≤ y j := by
  obtain ⟨b,h⟩ := (indistinguishable x y j).mp a
  rw [h i,h j]
  exact add_le_add_iff_right b

variable {Question Answer : Type}

def exchange (ask : List Answer → Question) (read : Question → Answer) :
    ℕ → List Answer → List Answer
| 0, history => history
| n + 1, history => exchange ask read n (read (ask history) :: history)

/-- The question can depend on any of the replies already displayed.
All other inputs, including the image to be quoted, are fixed in decode. -/
theorem dialogue (x : I → ℝ) (h : ℝ)
    (ask : List Answer → Question) (decode : (I → ℝ) → Question → Answer)
    (n : ℕ) (before : List Answer) :
    exchange ask (decode (fun i => Real.exp (x i-h) / mass univ x h)) n before =
    exchange ask (decode (law x)) n before := by
  have e : (fun i => Real.exp (x i-h) / mass univ x h) = law x :=
    funext (fun i => recover x i h)
  rw [e]

end EquiSymbol.RepeatedQuotation
