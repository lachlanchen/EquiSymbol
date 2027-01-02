import Mathlib.Data.Real.Basic
import Mathlib.Algebra.BigOperators.Group.Finset
import Mathlib.Data.List.Basic

/-!
The two coordinates of a candidate are its first glyph and its length.
The interior coefficient can be any function of the length, in particular
the inverse square root used at inference. Indices in a reading never
refer to components of the proposal vocabulary.
-/
noncomputable section
namespace EquiSymbol.MixedIntervals
open Finset

def legal (n w i d : ℕ) : Prop := 0 < d ∧ d ≤ w ∧ i + d ≤ n

theorem in_grid (n w i j : ℕ) :
    legal n w i (j+1) ↔ i < n ∧ j < min n w ∧ i+j < n := by
  unfold legal
  omega

theorem unique_cell {n w i e : ℕ} (h : i < e) (a : e ≤ n) (b : e ≤ i+w) :
    ∃! j : ℕ, legal n w i (j+1) ∧ i+j+1=e := by
  refine ⟨e-i-1, ?_, ?_⟩
  · unfold legal
    omega
  · intro j hj
    omega

def running (h : ℕ → ℝ) (n : ℕ) := ∑ k ∈ range n, h k

def score (a b h c f : ℕ → ℝ) (i d : ℕ) :=
  a i + b (i+d-1) + f d * (running h (i+d) - running h i) + c d

theorem interior (h : ℕ → ℝ) (i d : ℕ) :
    running h (i+d) - running h i = ∑ k ∈ range d, h (i+k) := by
  unfold running
  rw [sum_range_add]
  exact add_sub_cancel_left _ _

theorem score_exact (a b h c f : ℕ → ℝ) (i d : ℕ) :
    score a b h c f i d = a i + b (i+d-1) +
      f d * (∑ k ∈ range d, h (i+k)) + c d := by
  rw [score, interior]

theorem singleton (a b h c f : ℕ → ℝ) (i : ℕ) :
    score a b h c f i 1 = a i + b i + f 1 * h i + c 1 := by
  simp [score_exact]

/-- The order of two possible ends cannot depend on the start
if the only evidence is an additive pair of boundary values. -/
theorem independent_endpoints (a b : ℕ → ℝ) (u v p q : ℕ)
    (first : a u + b p > a u + b q) :
    ¬ a v + b q > a v + b p := by
  intro second
  exact lt_asymm (lt_of_add_lt_add_left first) (lt_of_add_lt_add_left second)

def bonus (d : ℕ) : ℝ := if d = 3 then 1 else 0

/-- On four glyphs the two starts 0 and 1 strictly favour different
ends among 2 and 3. The same rule scores the four legal intervals. -/
theorem coupled_endpoints (f : ℕ → ℝ) :
    score 0 0 0 bonus f 0 3 > score 0 0 0 bonus f 0 4 ∧
    score 0 0 0 bonus f 1 3 > score 0 0 0 bonus f 1 2 := by
  simp [score_exact, bonus]

variable {G R : Type}

/-- Output remains the aligned original, even for a glyph with no name. -/
def piece (xs : List (G × R)) (i d : ℕ) := (xs.drop i).take d

theorem preserved (xs : List (G × R)) (i d : ℕ) :
    (piece xs i d).map Prod.fst = ((xs.map Prod.fst).drop i).take d ∧
    (piece xs i d).map Prod.snd = ((xs.map Prod.snd).drop i).take d := by
  simp [piece, List.map_take, List.map_drop]

theorem length_exact (xs : List (G × R)) {w i d : ℕ}
    (ok : legal xs.length w i d) : (piece xs i d).length = d := by
  unfold legal at ok
  simp [piece, Nat.min_eq_left (show d ≤ xs.length-i by omega)]

/-- A numerical transfer test. Each score is known up to its own radius.
Admissibility may impose any additional physical condition. -/
theorem stable {I : Type} (S : I → Prop) (x : I)
    (score₁ score₂ r : I → ℝ)
    (low : score₁ x - r x ≤ score₂ x)
    (high : ∀ y, S y → score₂ y ≤ score₁ y + r y)
    (gap : ∀ y, S y → y ≠ x → score₁ y + r y < score₁ x - r x) :
    ∀ y, S y → y ≠ x → score₂ y < score₂ x := by
  intro y h ne
  exact lt_of_le_of_lt (high y h) (lt_of_lt_of_le (gap y h ne) low)

end EquiSymbol.MixedIntervals
