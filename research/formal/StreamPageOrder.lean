import Mathlib.Data.Fintype.Card
import Mathlib.Order.Monotone.Basic

/-!
There is no alphabet in the measurement of a visual stream. An edge
joins a reference position to an emitted picture, using only their
rectangles. An increasing assignment gives a lower bound on what
survives. A cover by piles gives the matching upper bound even if
many rectangles compete for the same slot.
-/

namespace EquiSymbol.PageOrder

abbrev Edge := ℕ × ℕ

def Before (u v : Edge) := u.1 < v.1 ∧ u.2 < v.2

def Chain {n : ℕ} (valid : Edge → Prop) (walk : Fin n → Edge) :=
  (∀ i, valid (walk i)) ∧ (∀ i j, i < j → Before (walk i) (walk j))

def Cover (valid : Edge → Prop) (level : Edge → ℕ) (k : ℕ) :=
  (∀ u, valid u → level u < k) ∧
  ∀ u v, valid u → valid v → Before u v → level u ≠ level v

/-- Integer test for IoU at least one half. Areas are in pixels. -/
theorem half (a b overlap : ℕ) (h : overlap ≤ a) :
    a + b - overlap ≤ 2 * overlap ↔ a + b ≤ 3 * overlap := by
  omega

/-- Index uniqueness is necessary even for coincident or unnamed pictures. -/
theorem uniquePositions {n} {valid : Edge → Prop} {walk : Fin n → Edge}
    (h : Chain valid walk) :
    Function.Injective (fun i => (walk i).1) ∧
    Function.Injective (fun i => (walk i).2) :=
  ⟨StrictMono.injective (fun _ _ hij => (h.2 _ _ hij).1),
   StrictMono.injective (fun _ _ hij => (h.2 _ _ hij).2)⟩

/-- Reversed order of the emitted positions in each pile is enough to
    check a cover. Equal reference indices can share a pile. -/
theorem pileCover {k} {valid : Edge → Prop} {level : Edge → ℕ}
    (range : ∀ u, valid u → level u < k)
    (mono : ∀ u v, valid u → valid v → level u = level v →
             u.1 < v.1 → v.2 ≤ u.2) :
    Cover valid level k := by
  refine ⟨range, ?_⟩
  intro u v hu hv h eq
  exact (not_lt_of_le (mono u v hu hv eq h.1)) h.2

/-- Every order-preserving selection uses distinct piles, even when
    the certificate was computed from a different selection. -/
theorem capacity {n k} {valid : Edge → Prop} {walk : Fin n → Edge}
    {level : Edge → ℕ} (h : Chain valid walk) (c : Cover valid level k) :
    n ≤ k := by
  let mark : Fin n → Fin k := fun i => ⟨level (walk i), c.1 _ (h.1 i)⟩
  have inj : Function.Injective mark := by
    intro i j eq
    have same : level (walk i) = level (walk j) := congrArg Fin.val eq
    rcases lt_trichotomy i j with hij | hij | hij
    · exact False.elim (c.2 _ _ (h.1 i) (h.1 j) (h.2 i j hij) same)
    · exact hij
    · exact False.elim (c.2 _ _ (h.1 j) (h.1 i) (h.2 j i hij) same.symm)
  simpa using Fintype.card_le_of_injective _ inj

/-- A primal witness and a cover of equal size decide the optimum. -/
theorem optimum {k} {valid : Edge → Prop} {level : Edge → ℕ}
    {chosen : Fin k → Edge} (w : Chain valid chosen) (c : Cover valid level k) :
    (∃ walk : Fin k → Edge, Chain valid walk) ∧
    ∀ n, (∃ walk : Fin n → Edge, Chain valid walk) → n ≤ k := by
  refine ⟨⟨chosen, w⟩, ?_⟩
  rintro n ⟨walk, h⟩
  exact capacity h c

/-- Better recognition alone cannot exceed the geometry certificate.
    This concerns readings bound to physical sites, not free generation. -/
theorem downstreamLimit {n k} {geom read : Edge → Prop} {walk : Fin n → Edge}
    {level : Edge → ℕ} (h : Chain read walk)
    (subset : ∀ u, read u → geom u) (c : Cover geom level k) :
    n ≤ k :=
  capacity (walk := walk) ⟨fun i => subset _ (h.1 i), h.2⟩ c

/-- A reverse traversal can have perfect unordered coverage while
    retaining at most one correctly ordered match. -/
theorem reversed {n t} {walk : Fin n → Edge}
    (h : Chain (fun u => u.1 + u.2 = t) walk) : n ≤ 1 := by
  let level : Edge → ℕ := fun _ => 0
  apply capacity h (level := level)
  apply pileCover (fun _ _ => Nat.zero_lt_succ 0)
  intro u v hu hv _ hlt
  change u.1 + u.2 = t at hu
  change v.1 + v.2 = t at hv
  omega

end EquiSymbol.PageOrder
