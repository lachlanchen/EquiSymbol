import Mathlib.Data.Fintype.BigOperators
import Mathlib.Data.Fintype.Card

/-!
A renderer acts on visible units, which may be entire grapheme clusters.
The receiver gets an ordered frame of pixels, without reading font metadata.
A private side word is optional and may be encoded separately per frame.
-/

noncomputable section

namespace StreamHomographs

open scoped Classical BigOperators

variable {C P : Type*} (draw : C → P)

/-- A guess is safe if *every* original for which it commits is decoded correctly. -/
def Safe (read : P → Option C) : Prop :=
  ∀ a b, read (draw a) = some b → b = a

def Alone (a : C) : Prop := ∀ b, draw b = draw a → b = a

/-- This constraint applies equally to a dictionary and a learned guess. -/
theorem safe_only_singletons (read : P → Option C) (ok : Safe draw read)
    {a b : C} (answer : read (draw a) = some b) : Alone draw a := by
  intro c h
  have second : read (draw c) = some b := by rw [h, answer]
  exact (ok c b second).symm.trans (ok a b answer)

/-- Do not assume the input pixels occur anywhere in the alphabet. -/
def certain (p : P) : Option C :=
  if h : ∃! a, draw a = p then some (Classical.choose h) else none

theorem certain_safe : Safe draw (certain draw) := by
  intro a b h
  unfold certain at h
  split at h
  · rename_i hex
    have picked := Classical.choose_spec hex
    exact (Option.some.inj h).symm.trans (picked.2 a rfl).symm
  · cases h

theorem certain_exact (a : C) : certain draw (draw a) = some a ↔ Alone draw a := by
  constructor
  · exact safe_only_singletons draw _ (certain_safe draw)
  · intro alone
    have unique : ∃! b, draw b = draw a := ⟨a, rfl, alone⟩
    unfold certain
    rw [dif_pos unique]
    exact congrArg some ((Classical.choose_spec unique).2 a rfl).symm

theorem outside (p : P) (h : ∀ a, draw a ≠ p) : certain draw p = none := by
  have hm : ¬ ∃! a, draw a = p := fun u => h _ (Classical.choose_spec u).1
  simp [certain, hm]

/-- The pixel observation alone cannot establish that it came from typing
rather than from a photograph of exactly the same outline. -/
theorem origin_collision {A : Type*} (photo : A → P) (a : A) (b : C)
    (same : photo a = draw b) (read : P → Option C)
    (typed : read (draw b) = some b) : read (photo a) ≠ none := by
  rw [same, typed]
  exact Option.some_ne_none b

variable [Fintype C] [DecidableEq P]

/-- Mixed radix codes are conditional on the observed shape. Codes may be
reused across different frames. The decoder has to return the original. -/
def Encodes (A : Type*) (k : ℕ) : Prop :=
  ∃ (enc : A → Fin k) (dec : Fin k → Option A), ∀ a, dec (enc a) = some a

theorem exact_capacity (A : Type*) [Fintype A] (k : ℕ) :
    Encodes A k ↔ Fintype.card A ≤ k := by
  constructor
  · rintro ⟨enc, dec, h⟩
    have he : Function.Injective enc := by
      intro a b e
      apply Option.some.inj
      rw [← h a, ← h b, e]
    simpa using Fintype.card_le_of_injective enc he
  · intro h
    have hc : Fintype.card A ≤ Fintype.card (Fin k) := by simpa
    obtain ⟨f⟩ := Function.Embedding.nonempty_of_card_le hc
    let inv := fun i : Fin k =>
      if h : ∃ a, f a = i then some (Classical.choose h) else none
    refine ⟨f, inv, ?_⟩
    intro a
    have ha : ∃ x, f x = f a := ⟨a, rfl⟩
    dsimp [inv]
    rw [dif_pos ha]
    exact congrArg some (f.injective (Classical.choose_spec ha))

/-- Count all originals that agree with a particular displayed frame. -/
abbrev Fibre (p : P) := {c : C // draw c = p}

variable {I : Type*} [Fintype I] [DecidableEq I]

def see (s : I → C) (i : I) := draw (s i)

def split (frame : I → P) :
    Fibre (see draw) frame ≃ (∀ i, Fibre draw (frame i)) where
  toFun s i := ⟨s.val i, congrFun s.property i⟩
  invFun s := ⟨fun i => (s i).val, funext (fun i => (s i).property)⟩
  left_inv _ := rfl
  right_inv _ := rfl

theorem ambiguity_product (frame : I → P) :
    Fintype.card (Fibre (see draw) frame) = ∏ i, Fintype.card (Fibre draw (frame i)) := by
  rw [Fintype.card_congr (split draw frame), Fintype.card_pi]

theorem complete_frame (frame : I → P) (b : ℕ) :
    Encodes (Fibre (see draw) frame) (2^b) ↔
      (∏ i, Fintype.card (Fibre draw (frame i))) ≤ 2^b := by
  rw [exact_capacity, ambiguity_product]

/-- Even with arbitrarily good language priors, a deterministic decoder
correct on these particular originals can be right on at most k of them. -/
theorem correct_limit {A : Type*} (originals : Finset A) {k : ℕ}
    (enc : A → Fin k) (dec : Fin k → Option A)
    (ok : ∀ a ∈ originals, dec (enc a) = some a) : originals.card ≤ k := by
  have hi : Function.Injective (fun a : ↥originals => enc a.val) := by
    intro a b e
    apply Subtype.ext
    apply Option.some.inj
    rw [← ok a.val a.property, ← ok b.val b.property]
    exact congrArg dec e
  simpa using Fintype.card_le_of_injective _ hi

end StreamHomographs
