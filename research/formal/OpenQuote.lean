import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Data.Nat.Find
import Mathlib.Tactic.LinearCombination
import Mathlib.Tactic.Ring

/-!
The unknown glyphs of the passage, then those of its question, form one
ordered stream. Fixed positions and the ordinary codes interleaved with
them are held fixed. No name or feature of an unknown drawing is given
to the transformer. Each statement is causal and applies to finite prefixes.
-/
namespace EquiSymbol.OpenQuote

noncomputable section
open Finset Real

variable {P Q : Type} [DecidableEq P] [DecidableEq Q]

def first (f : ℕ → P) (i : ℕ) : ℕ :=
  Nat.find (show ∃ j, f j = f i from ⟨i, rfl⟩)

theorem seen (f : ℕ → P) (i : ℕ) : f (first f i) = f i :=
  Nat.find_spec (show ∃ j, f j = f i from ⟨i, rfl⟩)

theorem earliest (f : ℕ → P) {i j : ℕ} (e : f j = f i) : first f i ≤ j :=
  Nat.find_min' (show ∃ k, f k = f i from ⟨i, rfl⟩) e

theorem first_same (f : ℕ → P) (i j : ℕ) :
    first f i = first f j ↔ f i = f j := by
  constructor
  · intro e
    exact (seen f i).symm.trans ((congrArg f e).trans (seen f j))
  · intro e
    exact le_antisymm (earliest f ((seen f j).trans e.symm))
      (earliest f ((seen f i).trans e))

def earlier (f : ℕ → P) (i : ℕ) : Finset ℕ :=
  (range i).filter (fun j => first f j = j)

def index (f : ℕ → P) (i : ℕ) : ℕ := (earlier f (first f i)).card

theorem grows (f : ℕ → P) {i j : ℕ} (h : first f i < first f j) :
    index f i < index f j := by
  apply card_lt_card
  constructor
  · intro k hk
    rcases mem_filter.mp hk with ⟨ha, hb⟩
    exact mem_filter.mpr ⟨mem_range.mpr (lt_trans (mem_range.mp ha) h), hb⟩
  · intro h'
    have m : first f i ∈ earlier f (first f j) :=
      mem_filter.mpr ⟨mem_range.mpr h, (first_same f _ _).mpr (seen f i)⟩
    exact (lt_irrefl _) (mem_range.mp (mem_filter.mp (h' m)).1)

theorem index_same (f : ℕ → P) (i j : ℕ) : index f i = index f j ↔ f i = f j := by
  rw [← first_same f i j]
  constructor
  · intro e
    exact le_antisymm (le_of_not_gt (fun h => (ne_of_lt (grows f h)) e.symm))
      (le_of_not_gt (fun h => (ne_of_lt (grows f h)) e))
  · intro e
    exact congrArg (fun n => (earlier f n).card) e

/-- The numerical addresses contain exactly the equality relation on the
anonymous glyphs up to the end of the request. -/
theorem complete (f : ℕ → P) (g : ℕ → Q) (n : ℕ) :
    (∀ i < n, index f i = index g i) ↔
      (∀ i < n, ∀ j < n, (f i = f j ↔ g i = g j)) := by
  constructor
  · intro h i hi j hj
    rw [← index_same f i j, ← index_same g i j, h i hi, h j hj]
  · intro h
    have bound (i : ℕ) (hi : i < n) : first f i < n :=
      lt_of_le_of_lt (earliest f rfl) hi
    have eq (i : ℕ) (hi : i < n) : first f i = first g i :=
      le_antisymm
        (earliest f ((h _ (lt_of_le_of_lt (earliest g rfl) hi) i hi).mpr (seen g i)))
        (earliest g ((h _ (bound i hi) i hi).mp (seen f i)))
    intro i hi
    have same : earlier f (first f i) = earlier g (first f i) := by
      ext j
      simp only [earlier, mem_filter, mem_range]
      by_cases p : j < first f i
      · rw [eq j (lt_trans p (bound i hi))]
      · simp [p]
    exact congrArg card (same.trans (congrArg (earlier g) (eq i hi)))

def masked (f : ℕ → P) (limit i : ℕ) : Option ℕ :=
  if index f i < limit then some (index f i) else none

/-- Any downstream calculation on the ordered slots, even a whole
decoding trajectory including its selected occurrence, commutes with renaming. -/
theorem replay {A : Type} (f : ℕ → P) (r : P → Q) (inj : Function.Injective r)
    (limit n : ℕ) (run : (Fin n → Option ℕ) → A) :
    run (fun i => masked (r ∘ f) limit i) = run (fun i => masked f limit i) := by
  have e := (complete (r ∘ f) f n).mpr (fun _ _ _ _ => inj.eq_iff)
  apply congrArg run
  funext i
  simp only [masked, e i i.isLt]

theorem distinct_or_overflow (f : ℕ → P) (limit i j : ℕ)
    (h : index f i < limit) :
    masked f limit i = masked f limit j ↔ f i = f j := by
  rw [← index_same f i j]
  unfold masked
  rw [if_pos h]
  split
  · exact ⟨Option.some.inj, congrArg some⟩
  · rename_i p
    simp [ne_of_lt (lt_of_lt_of_le h (le_of_not_gt p))]

/-! Hold the final hidden vector and all legal choices fixed. The shared
head scores each local address by a common additive term and a positive
scale multiplying its projection on a fixed direction. -/
variable {I : Type}

theorem ordering (x y b : ℝ) {a : ℝ} (pos : 0 < a) :
    b + a * x ≤ b + a * y ↔ x ≤ y := by
  rw [add_le_add_iff_left, mul_le_mul_left pos]

def partition (s : Finset I) (u : I → ℝ) (a b : ℝ) : ℝ :=
  ∑ i ∈ s, exp (b + a * u i)

theorem one_offset (s : Finset I) (u : I → ℝ) (a b : ℝ) :
    partition s u a b = exp b * partition s u a 0 := by
  simp only [partition, zero_add, exp_add, mul_sum]

def mass (z t : ℝ) : ℝ := t / (z + t)

/-- With fixed scale, any desired mass strictly between zero and one
has one finite offset, even after the candidate set is filtered. -/
theorem calibration (z t p b : ℝ) (hz : 0 < z) (ht : 0 < t)
    (hp : 0 < p) (hq : p < 1) :
    mass z (exp b * t) = p ↔ b = log (p * z / ((1-p)*t)) := by
  have h := mul_pos (sub_pos.mpr hq) ht
  have k := add_pos hz (mul_pos (exp_pos b) ht)
  have l := div_pos (mul_pos hp hz) h
  have r : b = log (p * z / ((1-p)*t)) ↔ exp b = exp (log (p * z / ((1-p)*t))) :=
    exp_injective.eq_iff.symm
  rw [mass, div_eq_iff k.ne', r,
    Real.exp_log l, eq_div_iff h.ne']
  constructor
  · intro e
    linear_combination e
  · intro e
    linear_combination e

end
end EquiSymbol.OpenQuote
