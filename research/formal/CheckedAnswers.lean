import Mathlib.Data.Finset.Card
import Mathlib.Data.Finset.Lattice

/-!
A setting is a physical reading procedure, a view is a presentation of
the request. Vitally, a missing answer is never a witness.
-/
namespace EquiSymbol.CheckedAnswers

open Finset

variable {S A V : Type} [DecidableEq A]

/-- The settings that actually issued a particular visible reply. -/
def marks (s : Finset S) (f : S → Option A) (a : A) : Finset S :=
  s.filter (fun i => f i = some a)

theorem one_view (u : Finset S) (t : ℕ) :
    (∀ bad : Finset S, bad.card ≤ t → ∃ i ∈ u, i ∉ bad) ↔ t < u.card := by
  constructor
  · intro h
    by_contra! hn
    obtain ⟨_, hi, no⟩ := h u hn
    exact no hi
  · intro big bad small
    by_contra! none
    exact (not_lt_of_ge (le_trans (card_le_card (show u ⊆ bad from
      fun ⦃i⦄ hi => none i hi)) small)) big

/-- Any surviving presentation could be the only unspoiled presentation.
    The same excluded settings may be removed from every view. -/
def survives (u : V → Finset S) (t : ℕ) : Prop :=
  ∀ (good : V → Prop), (∃ v, good v) →
  ∀ bad : Finset S, bad.card ≤ t → ∃ v, good v ∧ ∃ i ∈ u v, i ∉ bad

theorem minimal_redundancy (u : V → Finset S) (t : ℕ) :
    survives u t ↔ ∀ v, t < (u v).card := by
  constructor
  · intro h v
    apply (one_view _ _).mp
    intro bad le
    obtain ⟨w, hwe, wit⟩ := h (fun w => w = v) ⟨v,rfl⟩ bad le
    change w = v at hwe
    exact hwe ▸ wit
  · intro h good hg bad le
    obtain ⟨v,hv⟩ := hg
    exact ⟨v,hv,(one_view _ _).mpr (h v) bad le⟩

theorem conditional_truth (s : Finset S) (f : V → S → Option A) (a : A) (t : ℕ)
    (supported : ∀ v, t < (marks s (f v) a).card)
    (good : V → Prop) (hg : ∃ v, good v) (bad : Finset S) (hb : bad.card ≤ t)
    (valid : A → Prop)
    (sound : ∀ v, good v → ∀ i ∈ s, i ∉ bad → ∀ b, f v i = some b → valid b) :
    valid a := by
  have safe := (minimal_redundancy (fun v => marks s (f v) a) t).mpr supported
  obtain ⟨v,hv,i,hi,clear⟩ := safe good hg bad hb
  obtain ⟨addr,yes⟩ := mem_filter.mp hi
  exact sound v hv i addr clear a yes

theorem disjoint_count [DecidableEq S] (s : Finset S) (f : S → Option A) (a b : A)
    (ne : a ≠ b) : (marks s f a).card + (marks s f b).card ≤ s.card := by
  have hd : Disjoint (marks s f a) (marks s f b) := by
    apply disjoint_left.mpr
    intro i ha hb
    exact ne (Option.some.inj ((mem_filter.mp ha).2.symm.trans (mem_filter.mp hb).2))
  rw [← card_union_of_disjoint hd]
  exact card_le_card (union_subset (filter_subset _ _) (filter_subset _ _))

/-- A majority is unique on every odd panel of size 2t+1. -/
theorem unique_reply [DecidableEq S] (s : Finset S) (f : S → Option A) (a b : A)
    (t : ℕ) (size : s.card ≤ 2*t+1) (ha : t < (marks s f a).card)
    (hb : t < (marks s f b).card) : a = b := by
  by_contra hn
  have := disjoint_count s f a b hn
  omega

theorem tally_completion [DecidableEq S] (s seen : Finset S) (inc : seen ⊆ s)
    (f : S → Option A) (a : A) :
    (marks seen f a).card ≤ (marks s f a).card ∧
    (marks s f a).card ≤ (marks seen f a).card + (s.card - seen.card) := by
  have low : marks seen f a ⊆ marks s f a := filter_subset_filter _ inc
  have above : marks s f a ⊆ marks seen f a ∪ (s \ seen) := by
    intro i hi
    obtain ⟨addr,yes⟩ := mem_filter.mp hi
    by_cases h : i ∈ seen
    · exact mem_union_left _ (mem_filter.mpr ⟨h,yes⟩)
    · exact mem_union_right _ (mem_sdiff.mpr ⟨addr,h⟩)
  refine ⟨card_le_card low, (card_le_card above).trans ?_⟩
  rw [← card_sdiff inc]
  exact card_union_le _ _

/-- A failed view alone can force review. A pass needs both views. -/
theorem early_reject [DecidableEq S] (s seen : Finset S) (inc : seen ⊆ s)
    (f : V → S → Option A) (a : A) (t : ℕ) (v : V)
    (short : (marks seen (f v) a).card + (s.card - seen.card) ≤ t) :
    ¬survives (fun v => marks s (f v) a) t := by
  intro yes
  have need := (minimal_redundancy _ _).mp yes v
  exact (not_lt_of_ge ((tally_completion _ _ inc (f v) a).2.trans short)) need

theorem early_accept [DecidableEq S] (s : Finset S) (seen : V → Finset S)
    (inc : ∀ v, seen v ⊆ s) (f : V → S → Option A) (a : A) (t : ℕ)
    (yes : ∀ v, t < (marks (seen v) (f v) a).card) :
    survives (fun v => marks s (f v) a) t := by
  apply (minimal_redundancy _ _).mpr
  intro v
  exact lt_of_lt_of_le (yes v) (tally_completion _ _ (inc v) (f v) a).1

/-- Among four or more matches the only rejection patterns are 3+1 and 1+3. -/
theorem lost_from_pool (p q : ℕ) (hp : p ≤ 3) (hq : q ≤ 3) :
    (4 ≤ p + q ∧ ¬(1 < p ∧ 1 < q)) ↔
      ((p = 1 ∧ q = 3) ∨ (p = 3 ∧ q = 1)) := by omega

/-- Scores are tenths of a credit. The change in utility, in tenths,
    depends only on what was withheld. -/
theorem value_gain (accepted removed sumKept sumRemoved : ℤ) :
    (5 * sumKept - 40 * accepted) -
      (5 * (sumKept + sumRemoved) - 40 * (accepted + removed))
      = 5 * (8 * removed - sumRemoved) := by omega

end EquiSymbol.CheckedAnswers
