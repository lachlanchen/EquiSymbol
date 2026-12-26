import Mathlib.Tactic.Linarith

/-! A proposal and a residual are separately legible. The carrier never
needs a character identity. The optimisation is over a fixed tree of
possible cuts and an additive raw charge, not compressed file lengths. -/

namespace EquiSymbol.FragmentPage

namespace Reconstruction
variable {X C : Type*} (white : C)

def layer (owns : X → Prop) [DecidablePred owns] (image : X → C) (x : X) : C :=
  if owns x then image x else white

/-- A failed detector may miss every point. There is no lower bound on coverage. -/
theorem combine (owns : X → Prop) [DecidablePred owns] (image : X → C) :
    (fun x => if owns x then layer white owns image x
              else layer white (fun t => ¬ owns t) image x) = image := by
  funext x
  by_cases h : owns x <;> simp [h, layer]

/-- White positions need no mark. Overlap is harmless when every owner
returns the same original sample. -/
theorem render {I : Type*} (image : X → C) (selection : X → Option I)
    (ink : I → X → C)
    (copy : ∀ x i, selection x = some i → ink i x = image x)
    (miss : ∀ x, selection x = none → image x = white) :
    (fun x => (selection x).elim white (fun i => ink i x)) = image := by
  funext x
  cases e : selection x with
  | none => exact (miss x e).symm
  | some i => exact copy x i e

theorem injective_of_render {S : Type*} (pack : (X → C) → S)
    (receive : S → X → C) (law : ∀ p, receive (pack p) = p) :
    Function.Injective pack := by
  intro a b h
  rw [← law a, ← law b, h]

end Reconstruction

/-- An empty node can be represented by a leaf of charge zero. At an
internal node we can keep its minimal tight box or cut at the midpoint. -/
inductive Plan
  | leaf (raw : ℕ)
  | node (raw : ℕ) (a b : Plan)

def cost : Plan → ℕ
  | .leaf n => n
  | .node n a b => min n (cost a + cost b)

inductive Feasible : Plan → ℕ → Prop
  | leaf (n) : Feasible (.leaf n) n
  | direct (n a b) : Feasible (.node n a b) n
  | divided {a b x y} (n) : Feasible a x → Feasible b y →
      Feasible (.node n a b) (x+y)

theorem attained (p : Plan) : Feasible p (cost p) := by
  induction p with
  | leaf n => exact Feasible.leaf n
  | node n a b ha hb =>
    simp only [cost]
    rcases le_total n (cost a + cost b) with h|h
    · rw [min_eq_left h]
      exact Feasible.direct n a b
    · rw [min_eq_right h]
      exact Feasible.divided n ha hb

theorem minimal {p x} (f : Feasible p x) : cost p ≤ x := by
  induction f with
  | leaf n => exact le_rfl
  | direct n a b => exact min_le_left _ _
  | divided n _ _ hl hr =>
    exact le_trans (min_le_right _ _) (Nat.add_le_add hl hr)

theorem optimal_iff (p : Plan) (n : ℕ) :
    n = cost p ↔ Feasible p n ∧ ∀ y, Feasible p y → n ≤ y := by
  constructor
  · rintro rfl
    exact ⟨attained p, fun _ f => minimal f⟩
  · rintro ⟨h, lower⟩
    exact le_antisymm (lower _ (attained p)) (minimal h)

/-- A single tight box cannot be shortened by a chain of cuts ending
in just one nonempty box. For a strict gain two boxes or more have to
save at least five pixels in total. -/
theorem safe_prune (area occupied boxes total : ℕ)
    (many : 2 ≤ boxes) (cover : occupied ≤ total)
    (dense : area ≤ occupied + 4) :
    16 + 4 * area ≤ 16 * boxes + 4 * total := by omega

theorem pixels_per_cut (area boxes total : ℕ)
    (gain : 16 * boxes + 4 * total < 16 + 4 * area) :
    total + 4 * boxes < area + 4 := by omega

theorem prefer_whole (n : ℕ) (a b : Plan) :
    cost (.node n a b) = n ↔ n ≤ cost a + cost b := by
  simp only [cost, min_eq_left_iff]

end EquiSymbol.FragmentPage
