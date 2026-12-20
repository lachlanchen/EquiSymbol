import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
A pair of cards is shown in either order and the reader is asked for either
direction. Subscripts in the code below run through 00, 01, 10, 11.

Scalar arguments can represent one coordinate of a hidden state, one legal
action score, or a difference of scores for two actions. None of these lemmas
assume that the gold answer can be inferred from the picture.
-/

namespace EquiSymbol.LinkedPages

noncomputable section

def center (a b c d : ℝ) : ℝ := (a+b+c+d)/4
def image (a b c d : ℝ) : ℝ := (a+b-c-d)/4
def request (a b c d : ℝ) : ℝ := (a-b+c-d)/4
def cross (a b c d : ℝ) : ℝ := (a-b-c+d)/4

/-- The crossed change annihilates every additive score. -/
theorem additive (w x y u v : ℝ) :
    cross (w+x+u) (w+x+v) (w+y+u) (w+y+v) = 0 := by
  unfold cross
  ring

/-- Conversely, no omitted interaction is possible in the kernel. -/
theorem characterize (a b c d : ℝ) (h : cross a b c d = 0) :
    ∃ x y u v : ℝ, a = x+u ∧ b = x+v ∧ c = y+u ∧ d = y+v := by
  unfold cross at h
  exact ⟨a,c,0,b-a,by ring,by ring,by ring,by linarith⟩

/-- One coordinate of the training objective. -/
theorem isolated_targets (x y : ℝ) : 2 * cross x y y x = x-y := by
  unfold cross
  ring

/-- What the predictive term misses. An orthogonal decomposition into the
four-way residual and the remaining three effects, coordinate by coordinate. -/
theorem residual_budget (a b c d x y : ℝ) :
    (a-x)^2 + (b-y)^2 + (c-y)^2 + (d-x)^2 =
    (2*cross a b c d - (x-y))^2 + (2*center a b c d - (x+y))^2 +
    (2*image a b c d)^2 + (2*request a b c d)^2 := by
  unfold cross center image request
  ring

theorem interaction_bound (a b c d x y : ℝ) :
    (2*cross a b c d - (x-y))^2 ≤
      (a-x)^2 + (b-y)^2 + (c-y)^2 + (d-x)^2 := by
  rw [residual_budget]
  linarith [sq_nonneg (2*center a b c d-(x+y)), sq_nonneg (2*image a b c d),
      sq_nonneg (2*request a b c d)]

/-- A vector head may select the correct first action only if that action
beats the other candidate. This condition refers to canonical paths. -/
def Four (a b c d r : ℝ) : Prop := r < a ∧ r < -b ∧ r < -c ∧ r < d

theorem necessary (a b c d r : ℝ) (h : Four a b c d r) :
    r < cross a b c d := by
  unfold Four at h
  unfold cross
  linarith [h.1,h.2.1,h.2.2.1,h.2.2.2]

theorem additive_obstruction (w x y u v : ℝ) :
    ¬ Four (w+x+u) (w+x+v) (w+y+u) (w+y+v) 0 := by
  intro h
  exact (lt_irrefl 0) ((additive w x y u v) ▸ necessary _ _ _ _ _ h)

/-- A sufficient strict certificate, allowing an arbitrary requested margin. -/
theorem sufficient (a b c d r : ℝ)
    (h : r + |center a b c d| + |image a b c d| + |request a b c d| < cross a b c d) :
    Four a b c d r := by
  have hp := le_abs_self (center a b c d)
  have hn := neg_le_abs (center a b c d)
  have ip := le_abs_self (image a b c d)
  have hi := neg_le_abs (image a b c d)
  have qp := le_abs_self (request a b c d)
  have hq := neg_le_abs (request a b c d)
  unfold center image request cross at *
  unfold Four
  exact ⟨by linarith,by linarith,by linarith,by linarith⟩

/-- Remove row and column bias without changing the mean first preference.
The two displayed orders requesting A now give identical logits, as do
the two requesting B. The relevant scores are for any single action. -/
theorem pooling (a b c d : ℝ) :
    center a b c d + cross a b c d = (a+d)/2 ∧
    center a b c d - cross a b c d = (b+c)/2 := by
  unfold center cross
  exact ⟨by ring,by ring⟩

theorem unique_projection (a b c d u v : ℝ) :
    (a-u)^2+(b-v)^2+(c-v)^2+(d-u)^2 =
    ((a-d)^2+(b-c)^2)/2 + 2*((a+d)/2-u)^2 + 2*((b+c)/2-v)^2 := by
  ring

/-- No alternative pair of invariant scores improves the squared error,
with equality only at the two means. -/
theorem optimal_projection (a b c d u v : ℝ) :
    ((a-d)^2+(b-c)^2)/2 ≤ (a-u)^2+(b-v)^2+(c-v)^2+(d-u)^2 := by
  rw [unique_projection]
  linarith [sq_nonneg ((a+d)/2-u),sq_nonneg ((b+c)/2-v)]

/-- A winner against every rival survives matching-view averaging.
Interpreting a or d as a vote against only one other action is insufficient. -/
theorem pooled_winner {I : Type} (a d : I → ℝ) (i : I)
    (h : ∀ j, j ≠ i → a j - a i < d i - d j) :
    ∀ j, j ≠ i → (a j + d j)/2 < (a i + d i)/2 := by
  intro j hj
  linarith [h j hj]

end
end EquiSymbol.LinkedPages
