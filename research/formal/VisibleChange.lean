import Mathlib.Data.Finset.Card
import Mathlib.Data.Finset.Union
import Mathlib.Algebra.Order.BigOperators.Group.Finset

/-!
Pixel evidence for a printed mark. D is the set of pixels which differ
between the original drawing and the one without letters. F i is the
footprint of candidate i. No assumptions on independence, ink polarity,
character names, fonts, or the distribution of errors. All counts are
finite. The question is which footprints every explanation must include.
-/

open Finset
namespace EquiSymbol.VisibleChange

variable {I P : Type} [DecidableEq I] [DecidableEq P]
variable (D : Finset P) (F : I → Finset P)

/-- Pixels with no possible owner in the proposed explanation. -/
def miss (A : Finset I) : Finset P :=
  D \ A.biUnion F

/-- Pixels only this candidate could have painted in the full scene. -/
def exclusive (C : Finset I) (i : I) : Finset P :=
  miss D F (C.erase i) ∩ F i

omit [DecidableEq I] in
theorem more (A B : Finset I) (h : A ⊆ B) :
    miss D F B ⊆ miss D F A := by
  intro p hp
  rw [miss, mem_sdiff] at hp ⊢
  refine ⟨hp.1, fun ha => hp.2 ?_⟩
  obtain ⟨i,hi,hp'⟩ := mem_biUnion.mp ha
  exact mem_biUnion.mpr ⟨i,h hi,hp'⟩

theorem price (C : Finset I) (i : I) (hi : i ∈ C) :
    (miss D F (C.erase i)).card =
      (miss D F C).card + (exclusive D F C i).card := by
  have erase : miss D F (C.erase i) \ F i = miss D F C := by
    ext p
    constructor
    · intro hp
      rcases mem_sdiff.mp hp with ⟨h1,h2⟩
      rcases mem_sdiff.mp h1 with ⟨h3,h4⟩
      refine mem_sdiff.mpr ⟨h3, ?_⟩
      intro hz
      obtain ⟨j,hj,hp'⟩ := mem_biUnion.mp hz
      by_cases he : j = i
      · subst j
        exact h2 hp'
      · exact h4 (mem_biUnion.mpr ⟨j,mem_erase.mpr ⟨he,hj⟩,hp'⟩)
    · intro hp
      refine mem_sdiff.mpr ⟨more D F _ C (erase_subset i C) hp, ?_⟩
      intro hx
      exact (mem_sdiff.mp hp).2 (mem_biUnion.mpr ⟨i,hi,hx⟩)
  have w := card_sdiff_add_card_inter (miss D F (C.erase i)) (F i)
  rw [erase] at w
  exact w.symm

/-- The cheapest explanation excluding i takes all other candidates.
This characterizes forced presence under a pixel error budget exactly. -/
theorem forced (C : Finset I) (i : I) (hi : i ∈ C) (budget : ℕ) :
    (∀ A ⊆ C, (miss D F A).card ≤ budget → i ∈ A) ↔
      budget < (miss D F C).card + (exclusive D F C i).card := by
  rw [← price D F C i hi]
  constructor
  · intro h
    apply Nat.lt_of_not_le
    intro hle
    exact not_mem_erase i C (h _ (erase_subset i C) hle)
  · intro h A hA ha
    by_contra hi'
    have hz : A ⊆ C.erase i := by
      intro j hj
      have hji : j ≠ i := fun e => hi' (e ▸ hj)
      exact mem_erase.mpr ⟨hji,hA hj⟩
    exact (not_le_of_gt h) ((card_le_card (more D F A _ hz)).trans ha)

theorem separate (C : Finset I) (i j : I) (ne : i ≠ j) (hj : j ∈ C) :
    Disjoint (exclusive D F C i) (exclusive D F C j) := by
  apply disjoint_left.mpr
  intro p h g
  exact (mem_sdiff.mp (mem_inter.mp h).1).2
    (mem_biUnion.mpr ⟨j,mem_erase.mpr ⟨Ne.symm ne,hj⟩,(mem_inter.mp g).2⟩)

/-- Charge false retained marks to distinct unexplained pixels. -/
theorem false_cost (C A selected : Finset I) (hA : A ⊆ C)
    (hS : selected ⊆ C) (threshold : ℕ)
    (rule : ∀ i ∈ selected, threshold ≤ (exclusive D F C i).card) :
    (selected \ A).card * threshold ≤ (miss D F A).card := by
  have sub : (selected \ A).biUnion (exclusive D F C) ⊆ miss D F A := by
    intro p hp
    obtain ⟨i,hi,he⟩ := mem_biUnion.mp hp
    have hi' := (mem_sdiff.mp hi).2
    have cut : A ⊆ C.erase i := by
      intro j hj
      have hji : j ≠ i := fun e => hi' (e ▸ hj)
      exact mem_erase.mpr ⟨hji,hA hj⟩
    exact more D F A _ cut (mem_inter.mp he).1
  have dis : (↑(selected \ A) : Set I).PairwiseDisjoint (exclusive D F C) := by
    intro i _ j hj hne
    have hj' : j ∈ selected \ A := hj
    exact separate D F C i j hne (hS (mem_sdiff.mp hj').1)
  have bound := card_le_card sub
  rw [card_biUnion dis] at bound
  calc
    (selected \ A).card * threshold =
        ∑ _i ∈ selected \ A, threshold := by simp
    _ ≤ ∑ i ∈ selected \ A, (exclusive D F C i).card :=
      sum_le_sum (fun i h => rule i (mem_sdiff.mp h).1)
    _ ≤ (miss D F A).card := bound

end EquiSymbol.VisibleChange
