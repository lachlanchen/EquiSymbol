import Mathlib.Data.Real.Basic
import Mathlib.Data.Finset.Card
import Mathlib.Tactic.Linarith

/-!
A candidate character may require several language tokens. The score from
its first token upper-bounds the full score. We make no probabilistic
assumptions about the visual scores or about token independence. All
inequalities concern real-valued inputs. The implementation also checks
the tolerance of the parallel likelihood calculation separately.
-/

noncomputable section
namespace EquiSymbol.ContextBound

variable {I : Type}

def score (v l r : I → ℝ) (i : I) := v i + 3 / 4 * l i + 1 / 2 * r i

def bound (v f : I → ℝ) (i : I) := v i + 3 / 4 * f i

theorem suffix_nonpositive (v l r f : I → ℝ) (i : I)
    (more : l i ≤ f i) (right : r i ≤ 0) :
    score v l r i ≤ bound v f i := by
  unfold score bound
  linarith

/-- An omitted upper bound separated by a strict gap preserves every tie
in the retained set, with the full-alphabet ranking as the reference. -/
theorem preserve_modes (full : I → ℝ) (keep : I → Prop) (w : I) (u : ℝ)
    (present : keep w) (gap : u < full w)
    (outside : ∀ i, ¬keep i → full i ≤ u) (j : I) :
    (∀ i, full i ≤ full j) ↔ (keep j ∧ ∀ i, keep i → full i ≤ full j) := by
  constructor
  · intro h
    refine ⟨?_, fun i _ => h i⟩
    by_contra miss
    exact (not_lt_of_ge ((h w).trans (outside j miss))) gap
  · rintro ⟨_,h⟩ i
    by_cases ins : keep i
    · exact h i ins
    · exact (outside i ins).trans (gap.le.trans (h w present))

/-- A retained lower and omitted upper estimate can each be wrong.
An absolute error budget for each side gives a strict test. -/
theorem guarded_gap (fw fi uw ui e : ℝ)
    (observed : ui + 2 * e < uw)
    (one : uw - e ≤ fw) (two : fi ≤ ui + e) : fi < fw := by
  linarith

/-- Among all lists of the same or smaller capacity containing the mandatory
readings, filling by upper bound minimizes the largest excluded upper bound. -/
theorem smallest_omission (mandatory chosen alt : Finset I) (u : I → ℝ)
    (capacity : alt.card ≤ chosen.card) (fixed : mandatory ⊆ alt)
    (j : I) (omitted : j ∉ chosen)
    (ordered : ∀ i ∈ chosen, i ∉ mandatory → u j ≤ u i) :
    ∃ i, i ∉ alt ∧ u j ≤ u i := by
  by_cases hin : j ∈ alt
  · by_contra fail
    have sub : chosen ⊆ alt := by
      intro i hc
      by_contra ha
      exact fail ⟨i,ha,ordered i hc (fun hm => ha (fixed hm))⟩
    have eq : chosen = alt := Finset.eq_of_subset_of_card_le sub capacity
    exact omitted (eq.symm ▸ hin)
  · exact ⟨j,hin,le_rfl⟩

/-- Equal scores at the deletion threshold are insufficient to preserve all modes. -/
theorem strict_needed :
    ∃ (s : Bool → ℝ) (k : Bool → Prop),
      k true ∧ ¬ k false ∧ s false = s true ∧ (∀ i, s i ≤ s false) := by
  exact ⟨fun _ => 0, fun b => b = true, rfl, Bool.false_ne_true, rfl, fun _ => le_rfl⟩

end EquiSymbol.ContextBound
end
