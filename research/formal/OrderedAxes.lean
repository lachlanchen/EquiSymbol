import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! Predict the paper and the direction in one coordinate system. -/
namespace EquiSymbol.OrderedAxes
noncomputable section

/-- Given raw predictions for a page and its transpose, the legal pairs are
(g, d), (g, -d). A page and its transpose cannot both move. -/
def even (x y : ℝ) := (x+y)/2
def odd (x y : ℝ) := (x-y)/2
def move (a b c d : ℝ) : Prop := 0 < even a b ∧ 0 < odd c d

theorem reflect_paper (a b : ℝ) : even b a = even a b := by
  unfold even; ring

theorem reflect_order (a b : ℝ) : odd b a = -odd a b := by
  unfold odd; ring

theorem no_double_move {a b c d : ℝ} (h : move a b c d) :
    ¬ move b a d c := by
  intro other
  have hneg := other.2
  rw [reflect_order] at hneg
  linarith only [h.2, hneg]

theorem self_transpose (a c : ℝ) : ¬ move a a c c := by
  exact fun h => no_double_move h h

def error (a b c d g t : ℝ) :=
  (a-g)^2 + (b-g)^2 + (c-t)^2 + (d+t)^2

/-- Least change of the raw measurements and exact squared-error advantage
for every target with the given transformation law. -/
theorem error_decomposition (a b c d g t : ℝ) :
    error a b c d g t =
      2*((even a b-g)^2 + (odd c d-t)^2) +
      2*((odd a b)^2 + (even c d)^2) := by
  unfold error even odd
  ring

theorem unique_nearest (a b c d g t : ℝ) :
    error a b c d g t ≤ error a b c d (even a b) (odd c d) ↔
      g = even a b ∧ t = odd c d := by
  constructor
  · intro h
    rw [error_decomposition, error_decomposition] at h
    simp only [sub_self, zero_pow (by decide : 2 ≠ 0)] at h
    have hg : (even a b-g)^2 = 0 := by
      linarith only [h, sq_nonneg (even a b-g), sq_nonneg (odd c d-t)]
    have ht : (odd c d-t)^2 = 0 := by
      linarith only [h, sq_nonneg (even a b-g), sq_nonneg (odd c d-t)]
    exact ⟨by linarith only [sq_eq_zero_iff.mp hg],
           by linarith only [sq_eq_zero_iff.mp ht]⟩
  · rintro ⟨rfl,rfl⟩
    exact le_rfl

theorem brier_dominance (a b c d g t : ℝ) :
    2*((even a b-g)^2 + (odd c d-t)^2) ≤ error a b c d g t := by
  rw [error_decomposition]
  linarith only [sq_nonneg (odd a b), sq_nonneg (even c d)]

/-- Distance below one means that both projected signs are right.
The cut-off is sharp because zero does not authorise motion. -/
theorem signed_unit {x y : ℝ} (hy : y = 1 ∨ y = -1) (h : (x-y)^2 < 1) :
    0 < x ↔ 0 < y := by
  rcases hy with rfl | rfl
  · have : 0 < x := by nlinarith only [h, sq_nonneg x]
    exact iff_of_true this zero_lt_one
  · have : x < 0 := by nlinarith only [h, sq_nonneg x]
    exact iff_of_false (not_lt.mpr this.le) (by linarith)

theorem certified_move {a b c d g t : ℝ}
    (hg : g = 1 ∨ g = -1) (ht : t = 1 ∨ t = -1)
    (bound : error a b c d g t < 2 + 2*((odd a b)^2 + (even c d)^2)) :
    move a b c d ↔ 0 < g ∧ 0 < t := by
  rw [error_decomposition] at bound
  exact and_congr (signed_unit hg (by linarith only [bound, sq_nonneg (odd c d-t)]))
    (signed_unit ht (by linarith only [bound, sq_nonneg (even a b-g)]))

theorem sharp :
    error 1 1 0 0 1 1 = 2 ∧ ¬ move 1 1 0 0 := by
  exact ⟨by unfold error; ring, self_transpose 1 0⟩

/-- No change of sign is possible for an optical perturbation whose
two directed scores each move by at most the positive margin. -/
theorem stable {a b c d a' b' c' d' r : ℝ}
    (hp : r < even a b) (hd : r < odd c d)
    (h₁ : a-r ≤ a') (h₂ : b-r ≤ b')
    (h₃ : c-r ≤ c') (h₄ : d' ≤ d+r) :
    move a' b' c' d' := by
  unfold move even odd
  unfold even at hp
  unfold odd at hd
  constructor <;> linarith

end
end EquiSymbol.OrderedAxes
