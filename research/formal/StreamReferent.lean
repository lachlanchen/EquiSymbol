import Mathlib.Data.Real.Basic
import Mathlib.Algebra.Order.Field.Basic
import Mathlib.Tactic.Linarith

/-!
A paired cue can isolate which drawing is wanted within a pair, even if
the full span classifier prefers a spurious third candidate. Scores below
are the logits in real arithmetic, with an explicit error per logit.
The common offset is diagnostic. The released reader uses zero offset.
-/

namespace EquiSymbol.Referent
noncomputable section

/-- A pairwise score, in row-major order. -/
def effect (a b c d : ℝ) := (a-b) - (c-d)

/-- Candidate frequency and question offsets have no influence on the
    training contrast, including the normalizers in rowwise log-softmax. -/
theorem offset (a b c d left right one two : ℝ) :
    effect (a+left+one) (b+right+one) (c+left+two) (d+right+two) =
      effect a b c d := by
  unfold effect
  linarith

/-- Exact cancellation does not guarantee both uncentered choices. -/
theorem insufficient : 0 < effect 9 0 3 0 ∧ ¬ (3:ℝ) < 0 := by
  unfold effect
  constructor <;> linarith

/-- For two orders, use the inferior signed margin of the first cue and
    superior signed margin of the second cue. Both differences use the
    same left-versus-right convention. -/
def worst (a b c d t : ℝ) : ℝ :=
  min (min (a+t) (c+t)) (min (-(b+t)) (-(d+t)))

def center (a b c d : ℝ) : ℝ := -(min a c + max b d)/2

def width (a b c d : ℝ) : ℝ := min a c - max b d

theorem target (a b c d t u : ℝ) :
    u ≤ worst a b c d t ↔
      u ≤ min a c + t ∧ u ≤ -(max b d + t) := by
  unfold worst
  simp only [le_min_iff]
  have lo : u ≤ min a c + t ↔ u-t ≤ min a c := by constructor <;> intro h <;> linarith
  have hi : u ≤ -(max b d + t) ↔ max b d ≤ -u-t := by constructor <;> intro h <;> linarith
  rw [lo, hi, le_min_iff, max_le_iff]
  constructor
  · rintro ⟨⟨x,y⟩,⟨z,w⟩⟩
    constructor <;> constructor <;> linarith
  · rintro ⟨⟨x,y⟩,⟨z,w⟩⟩
    constructor <;> constructor <;> linarith

theorem bound (a b c d t : ℝ) :
    worst a b c d t ≤ width a b c d / 2 := by
  have h := (target a b c d t _).mp (le_refl _)
  unfold width
  linarith [h.1, h.2]

theorem attain (a b c d : ℝ) :
    worst a b c d (center a b c d) = width a b c d / 2 := by
  apply le_antisymm (bound _ _ _ _ _)
  apply (target _ _ _ _ _ _).mpr
  unfold center width
  constructor <;> linarith

/-- The offset achieving the largest worst-case advantage is unique. -/
theorem unique (a b c d t : ℝ)
    (optimal : width a b c d / 2 ≤ worst a b c d t) :
    t = center a b c d := by
  have h := (target _ _ _ _ _ _).mp optimal
  unfold center
  unfold width at h
  linarith [h.1,h.2]

/-- Independent error on each of the two candidate logits, either sign.
    Only a lower error on the intended choice can hurt the margin. -/
def holds (m ε : ℝ) : Prop :=
  ∀ x y : ℝ, -ε ≤ x → x ≤ ε → -ε ≤ y → y ≤ ε → 0 < m+x-y

theorem radius (m ε : ℝ) (nonneg : 0 ≤ ε) :
    holds m ε ↔ 2*ε < m := by
  constructor
  · intro h
    linarith [h (-ε) ε (le_refl _) (by linarith) (by linarith) (le_refl _)]
  · intro h x y hx _ _ hy
    linarith

/-- The four comparisons with one position offset can tolerate all
    bounded logit errors iff the separation of the cue classes exceeds
    four times the error. Strict inequality keeps all ties out. -/
theorem robust (a b c d ε : ℝ) (nonneg : 0 ≤ ε) :
    (∃ t, holds (worst a b c d t) ε) ↔ 4*ε < width a b c d := by
  constructor
  · rintro ⟨t,h⟩
    linarith [(radius _ _ nonneg).mp h, bound a b c d t]
  · intro h
    refine ⟨center a b c d, (radius _ _ nonneg).mpr ?_⟩
    rw [attain]
    linarith

/-- Two positive pairwise training margins may still be insufficient
    when the unmodeled presentation-order effect is larger. -/
theorem separated_orders :
    0 < (4:ℝ)-3 ∧ 0 < (2:ℝ)-1 ∧ ¬ ∃ t, holds (worst 4 3 2 1 t) 0 := by
  rw [robust 4 3 2 1 0 (le_refl _)]
  unfold width
  rw [min_eq_right (by linarith : (2:ℝ) ≤ 4), max_eq_left (by linarith : (1:ℝ) ≤ 3)]
  constructor
  · linarith
  · constructor <;> linarith

end
end EquiSymbol.Referent
