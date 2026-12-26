import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith

/-! Maximal disjoint matches for a note that may contain copying errors. -/
namespace EquiSymbol.GlyphConcordance

/-- Every pair in this family of half-open intervals is disjoint. -/
def Separate {I : Type*} (a b : I → ℕ) (s : Finset I) : Prop :=
  ∀ i ∈ s, ∀ j ∈ s, i ≠ j → b i ≤ a j ∨ b j ≤ a i

/-- A visible position can be charged to only one match. -/
theorem unique_at {I : Type*} {a b : I → ℕ} {s : Finset I}
    (h : Separate a b s) {x : ℕ} (i j : I) (hi : i ∈ s) (hj : j ∈ s)
    (ai : a i ≤ x) (bi : x < b i) (aj : a j ≤ x) (bj : x < b j) : i = j := by
  by_contra n
  rcases h i hi j hj n with u | u <;> omega

/-- At an insertion, a destroyed interval must straddle the insertion cut. -/
theorem unique_cut {I : Type*} {a b : I → ℕ} {s : Finset I}
    (h : Separate a b s) {x : ℕ} (i j : I) (hi : i ∈ s) (hj : j ∈ s)
    (ai : a i < x) (bi : x < b i) (aj : a j < x) (bj : x < b j) : i = j :=
  unique_at h i j hi hj ai.le bi aj.le bj

/-- Removing the affected interval leaves at least the original score minus
    its largest possible contribution. All other intervals can shift rigidly. -/
theorem remove_one {I : Type*} [DecidableEq I] (s : Finset I)
    (w : I → ℕ) (i : I) (hi : i ∈ s) (cap best : ℕ) (hw : w i ≤ cap)
    (fit : ∑ j ∈ s.erase i, w j ≤ best) :
    ∑ j ∈ s, w j ≤ best + cap := by
  have m := Finset.sum_erase_add _ w hi
  omega

/-- The interval ending last may be absent. Among present intervals its
    predecessor is an optimum of the prefix before that interval. -/
theorem one_step {T : Type*} (val : T → ℕ) (skip hit : ℕ)
    (unchanged : ∃ y, val y = skip) (witness : ∃ y, val y = hit)
    (split : ∀ y, val y ≤ skip ∨ val y ≤ hit) :
    (∃ y, val y = max skip hit) ∧ ∀ y, val y ≤ max skip hit := by
  constructor
  · rcases le_total hit skip with a | b
    · simpa [max_eq_left a] using unchanged
    · simpa [max_eq_right b] using witness
  · intro y
    rcases split y with h | h
    · exact h.trans (le_max_left _ _)
    · exact h.trans (le_max_right _ _)

/-- Reverse edits give the opposite inequality. A fixed visual score cancels. -/
theorem add_view (before after bonus cap : ℕ)
    (h : before ≤ after + cap) (g : after ≤ before + cap) :
    before + bonus ≤ after + bonus + cap ∧ after + bonus ≤ before + bonus + cap := by
  omega

/-- An additive bound for any number of successive symbol edits. -/
theorem compose_edits (f : ℕ → ℕ) (cap : ℕ) (h : ∀ i, f i ≤ f (i+1) + cap)
    (n : ℕ) : f 0 ≤ f n + n * cap := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [Nat.succ_mul]
    have hi := h n
    omega

/-- A strict margin even preserves a unique maximizer. -/
theorem stable {P : Type*} (u v : P → ℕ) (p : P) (cap : ℕ)
    (lower : u p ≤ v p + cap) (upper : ∀ r, v r ≤ u r + cap)
    (gap : ∀ r, r ≠ p → u r + 2 * cap < u p) :
    ∀ r, r ≠ p → v r < v p := by
  intro r hr
  have a := gap r hr
  have b := upper r
  omega

theorem at_boundary (cap : ℕ) :
    ∃ before rival after other : ℕ,
      rival + 2 * cap = before ∧ before = after + cap ∧
      other = rival + cap ∧ after = other := by
  exact ⟨2 * cap, 0, cap, cap, by omega⟩

end EquiSymbol.GlyphConcordance
