import Mathlib.Data.Real.Basic
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith

/-!
A strip has an index set I. A placement sends its indices to sites on a
page. The page can be much larger. A model may change its placement in
response to a change of glyph. All fixed-placement claims below concern
measured placements, not the training rule.
-/
noncomputable section
namespace EquiSymbol.UnnamedReading
open Finset
variable {I S G C : Type} [DecidableEq S]

def edit (x : S → G) (s : S) (g : G) : S → G := fun t => if t = s then g else x t

def readAt (p : I → S) (x : S → G) : I → G := fun i => x (p i)

theorem reversible (x : S → G) (s : S) (g : G) :
    edit (edit x s g) s (x s) = x := by
  funext t
  by_cases eq : t = s <;> simp [edit,eq]

theorem away (x : S → G) (s : S) (g : G) (p : I → S)
    (h : ∀ i, p i ≠ s) : readAt p (edit x s g) = readAt p x := by
  funext i
  simp [readAt, edit, h i]

/-- A single substitution crosses into the returned stream exactly on the
    sites that contain it, even if other glyphs are repeated. -/
theorem visible_iff (x : S → G) (s : S) (g h : G) (p : I → S) (neq : g ≠ h) :
    readAt p (edit x s g) ≠ readAt p (edit x s h) ↔ ∃ i, p i = s := by
  constructor
  · intro changed
    by_contra hn
    have missed : ∀ i, p i ≠ s := fun i hi => hn ⟨i,hi⟩
    exact changed ((away x s g p missed).trans (away x s h p missed).symm)
  · rintro ⟨i, hi⟩ eq
    have hit := congrFun eq i
    simp [readAt, edit, hi, neq] at hit

/-- Equal identity codes at the replaced mark imply equal full sign streams. -/
theorem collapse (x : S → G) (s : S) (g h : G) (p : I → S) (symbol : G → C)
    (hs : symbol g = symbol h) :
    symbol ∘ readAt p (edit x s g) = symbol ∘ readAt p (edit x s h) := by
  funext i
  by_cases eq : p i = s <;> simp [readAt, edit, eq, hs]

/-- Even the rest of the reply and the original page address cannot resolve
    an ambiguous cell when the same address is returned. -/
theorem cannot_restore (x : S → G) (s : S) (g h : G) (p : I → S)
    (symbol : G → C) (dec : (I → S) → (I → C) → I → G)
    (hs : symbol g = symbol h) (neq : g ≠ h) (hit : ∃ i, p i = s) :
    ¬ (dec p (symbol ∘ readAt p (edit x s g)) = readAt p (edit x s g) ∧
       dec p (symbol ∘ readAt p (edit x s h)) = readAt p (edit x s h)) := by
  rintro ⟨a,b⟩
  rw [collapse x s g h p symbol hs] at a
  exact (visible_iff x s g h p neq).mpr hit (a.symm.trans b)

/-- For the statistical statement allow different packet and output types.
    A conditional law assigns at most one unit of mass to two distinct
    exact answers. This suffices even for a countably infinite image space. -/
def collision (c d : C) (x y : G) : ℝ := by
  classical
  exact if c = d ∧ x ≠ y then 1 else 0

theorem pair_error (q : C → G → ℝ)
    (one : ∀ c x, q c x ≤ 1)
    (both : ∀ c x y, x ≠ y → q c x + q c y ≤ 1)
    (c d : C) (x y : G) :
    collision c d x y ≤ (1 - q c x) + (1 - q d y) := by
  classical
  unfold collision
  split
  · next h =>
      rcases h with ⟨rfl,ne⟩
      linarith [both c x y ne]
  · linarith [one c x,one d y]

/-- Count collisions against the full denominator without assuming that
    marks or trials are independent or that the gold answer is correct. -/
theorem workload_error (indices : Finset I) (q : C → G → ℝ)
    (one : ∀ c x, q c x ≤ 1)
    (both : ∀ c x y, x ≠ y → q c x + q c y ≤ 1)
    (c d : I → C) (x y : I → G) :
    (∑ i ∈ indices, collision (c i) (d i) (x i) (y i)) ≤
      ∑ i ∈ indices, ((1 - q (c i) (x i)) + (1 - q (d i) (y i))) := by
  exact sum_le_sum fun i _ => pair_error q one both (c i) (d i) (x i) (y i)

end EquiSymbol.UnnamedReading
