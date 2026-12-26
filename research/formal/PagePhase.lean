import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! An exact certificate for the local order suggested by printed spacing.
Each of three centres can independently move by r on each axis. A gap
comparison for two distances has one common anchor. The two worst cases
below are simultaneous, so there is no looseness from the triangle bound.
This is a geometric claim only. A learned reader can follow a different cue. -/

namespace EquiSymbol.PagePhase

def inside (r x : ℝ) := -r ≤ x ∧ x ≤ r

def robust (x y r : ℝ) :=
  ∀ a b c d e f : ℝ, inside r a → inside r b → inside r c →
    inside r d → inside r e → inside r f →
    (x + c - a)^2 + (d - b)^2 < (e - a)^2 + (y + f - b)^2

def gap (x y r : ℝ) := (y - 2*r)^2 - ((x + 2*r)^2 + (2*r)^2)

theorem high_sq {u v : ℝ} (lo : -v ≤ u) (hi : u ≤ v) : u^2 ≤ v^2 := by
  nlinarith [mul_nonneg (sub_nonneg.mpr hi) (show 0 ≤ v+u by linarith)]

theorem upper {x r a b : ℝ} (hx : 0 ≤ x) (ha : inside r a) (hb : inside r b) :
    (x+b-a)^2 ≤ (x+2*r)^2 := by
  unfold inside at *
  apply high_sq <;> linarith

theorem lower {y r b f : ℝ} (hy : 2*r ≤ y) (hb : inside r b) (hf : inside r f) :
    (y-2*r)^2 ≤ (y+f-b)^2 := by
  unfold inside at *
  apply high_sq <;> linarith

theorem exact_gap {x y r : ℝ} (hx : 0 ≤ x) (hy : 2*r ≤ y) (hr : 0 ≤ r) :
    robust x y r ↔ 0 < gap x y r := by
  unfold robust gap
  constructor
  · intro h
    have lo : inside r (-r) := by unfold inside; constructor <;> linarith
    have hi : inside r r := by unfold inside; constructor <;> linarith
    have worst := h (-r) r r (-r) (-r) (-r) lo hi hi lo lo lo
    linarith
  · intro h a b c d e f ha hb hc hd _ hf
    linarith [upper hx ha hc, upper (le_refl (0 : ℝ)) hb hd, lower hy hb hf, sq_nonneg (e-a)]

theorem budget (x y r : ℝ) :
    gap x y r = (y-x-4*r)*(x+y)-4*r^2 := by
  unfold gap
  ring

theorem horizontal {x y r : ℝ} (hx : 0 ≤ x) (hy : 2*r ≤ y) (hr : 0 ≤ r)
    (h : robust x y r) : x + 4*r < y := by
  have g := (exact_gap hx hy hr).mp h
  rw [budget] at g
  by_contra hh
  have p := mul_nonpos_of_nonpos_of_nonneg
    (show y - x - 4*r ≤ 0 by linarith)
    (show 0 ≤ x+y by linarith)
  nlinarith [sq_nonneg r]

theorem square_tie (x : ℝ) (hx : 0 ≤ x) : ¬robust x x 0 := by
  intro h
  have u := horizontal hx (by linarith) (le_refl (0 : ℝ)) h
  linarith

theorem eight_extra :
    robust 32 40 1 ∧ ¬robust 32 40 2 := by
  rw [exact_gap (x:=32) (y:=40) (r:=1) (by norm_num) (by norm_num) (by norm_num),
    exact_gap (x:=32) (y:=40) (r:=2) (by norm_num) (by norm_num) (by norm_num)]
  norm_num [gap]

end EquiSymbol.PagePhase
