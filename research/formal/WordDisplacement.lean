import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.Ring

/-!
One frequency of one local head.  Coordinates below include the frequency.
Weights may be zero (an empty run or a mark without a physical address).
All sums are finite.  Neither ragged queries nor keys need any common length.
-/
noncomputable section
namespace EquiSymbol.WordDisplacement
open Finset Real
variable {I J : Type} [Fintype I] [Fintype J]

def C (p x : I → ℝ) : ℝ := ∑ i, p i * cos (x i)
def S (p x : I → ℝ) : ℝ := ∑ i, p i * sin (x i)
def bias (a b u : ℝ) : ℝ := a * cos u + b * sin u

/-- The two extra query coordinates dotted with the two extra key coordinates. -/
def two (a b x y u v : ℝ) : ℝ := (a*x - b*y)*u + (a*y + b*x)*v

theorem single (a b x y : ℝ) :
    two a b (cos x) (sin x) (cos y) (sin y) = bias a b (y-x) := by
  unfold two bias
  rw [cos_sub, sin_sub]
  ring

theorem reflected (a b x y : ℝ) :
    two a b (cos x) (-sin x) (cos y) (sin y) = bias a b (y+x) := by
  simpa only [cos_neg, sin_neg, sub_neg_eq_add] using single a b (-x) y

theorem common_motion (a b x y t : ℝ) :
    bias a b ((y+t)-(x+t)) = bias a b (y-x) := by
  rw [show y+t-(x+t) = y-x by ring]

theorem control_motion (a b x y t : ℝ) :
    bias a b ((y+t)+(x+t)) = bias a b ((y+x)+2*t) := by
  rw [show y+t+(x+t) = y+x+2*t by ring]

theorem keys (a b c s : ℝ) (q y : J → ℝ) :
    two a b c s (C q y) (S q y) =
      ∑ j, q j * two a b c s (cos (y j)) (sin (y j)) := by
  unfold two C S
  rw [mul_sum, mul_sum, ← sum_add_distrib]
  apply sum_congr rfl
  intro j _
  ring

theorem queries (a b c s : ℝ) (p x : I → ℝ) :
    two a b (C p x) (S p x) c s =
      ∑ i, p i * two a b (cos (x i)) (sin (x i)) c s := by
  unfold two C S
  rw [mul_sum, mul_sum, mul_sum, mul_sum,
      ← sum_sub_distrib, ← sum_add_distrib, sum_mul, sum_mul, ← sum_add_distrib]
  apply sum_congr rfl
  intro i _
  ring

/-- The exact additional logit can be computed before forming any mark pairs. -/
theorem all_pairs (a b : ℝ) (p x : I → ℝ) (q y : J → ℝ) :
    two a b (C p x) (S p x) (C q y) (S q y) =
    ∑ i, p i * ∑ j, q j * bias a b (y j - x i) := by
  rw [queries]
  apply sum_congr rfl
  intro i _
  rw [keys]
  simp only [single]

theorem translate (a b t : ℝ) (p x : I → ℝ) (q y : J → ℝ) :
    two a b (C p (fun i => x i + t)) (S p (fun i => x i + t))
      (C q (fun j => y j + t)) (S q (fun j => y j + t)) =
    two a b (C p x) (S p x) (C q y) (S q y) := by
  rw [all_pairs, all_pairs]
  simp only [common_motion]

theorem unlocated (a b x y : ℝ) : two a b 0 0 x y = 0 ∧ two a b x y 0 0 = 0 := by
  simp [two]

theorem content (d z x y u v : ℝ) :
    (z + d * two 0 0 x y u v) / d = z / d := by
  simp [two]

/-- Within a single frequency, these are all bilinear forms on the two
moments that survive a shared quarter turn. -/
def form (a b c d x y u v : ℝ) := a*x*u + b*x*v + c*y*u + d*y*v

theorem forced (a b c d : ℝ)
    (h : ∀ x y u v, form a b c d (-y) x (-v) u = form a b c d x y u v) :
    ∀ x y u v, form a b c d x y u v = two a b x y u v := by
  have hd : d = a := by simpa [form] using h 1 0 1 0
  have hc : -c = b := by simpa [form] using h 1 0 0 1
  have e : c = -b := by rw [← hc, neg_neg]
  intro x y u v
  rw [hd, e]
  unfold form two
  ring

theorem sufficient (a b x y u v c s : ℝ) (rot : c*c + s*s = 1) :
    two a b (x*c-y*s) (x*s+y*c) (u*c-v*s) (u*s+v*c) = two a b x y u v := by
  calc
    _ = two a b x y u v * (c*c+s*s) := by unfold two; ring
    _ = _ := by rw [rot, mul_one]

/-- Averaging two groups of marks preserves the bias before softmax. -/
theorem regroup (a b t x y w z u v : ℝ) :
    two a b (t*x+(1-t)*w) (t*y+(1-t)*z) u v =
    t * two a b x y u v + (1-t)*two a b w z u v := by
  unfold two
  ring

/-- A pair of endpoints and its center can have opposite effects. -/
theorem center_loss :
    let r := (cos (-Real.pi)+cos Real.pi)/2
    let s := (sin (-Real.pi)+sin Real.pi)/2
    two 1 0 r s 1 0 = -1 ∧ two 1 0 (cos 0) (sin 0) 1 0 = 1 := by
  simp [two]

end EquiSymbol.WordDisplacement
