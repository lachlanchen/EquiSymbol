import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-!
A bank row is learned from the real user-visible unanswerability word.
Several label sources also allow a unit rejection. The two routes have
identical pixels. Page addresses are distinct actions even at equal ink.
-/

noncomputable section
namespace EquiSymbol.SharedTurns
open Finset

variable {V A : Type} [Fintype V] [Fintype A]

def row (p b : V → ℝ) : ℝ := ∑ v, p v * b v

/-- Distribute the fixed mass to every view BEFORE combining the rows.
This works for a length-dependent partition with unequal view widths. -/
theorem lift_one (p b : V → ℝ) (hp : ∑ v, p v = 1) :
    row p (fun v => 1 + b v) = 1 + row p b := by
  unfold row
  simp_rw [mul_add, mul_one]
  rw [sum_add_distrib, hp]

theorem ownership (w : V → ℝ) (hw : 0 < ∑ v, w v) :
    ∑ v, w v / (∑ j, w j) = 1 := by
  rw [← sum_div, div_self hw.ne']

theorem lift_log (p g : V → ℝ) (hp : ∑ v, p v = 1) :
    row p (fun v => Real.exp (Real.log (1 + Real.exp (g v)))) =
    1 + row p (fun v => Real.exp (g v)) := by
  have h (v : V) : Real.exp (Real.log (1 + Real.exp (g v))) =
      1 + Real.exp (g v) := Real.exp_log (by positivity)
  simp_rw [h]
  exact lift_one _ _ hp

theorem full_mass (a : A → ℝ) (b : ℝ) (hb : 0 < b) (ha : ∀ j, 0 ≤ a j) :
    let Z := 1 + b + ∑ j, a j
    (1 + b)/Z + ∑ j, a j / Z = 1 := by
  have hv : 0 ≤ ∑ j, a j := sum_nonneg (fun i _ => ha i)
  have hm : 0 < 1 + b + ∑ j, a j := by linarith
  dsimp
  rw [← sum_div, ← add_div, div_self hm.ne']

/-- Choosing the more likely latent path can fail even when each weight is exact. -/
theorem reversal (b z : ℝ) (hl : 1 < z) (hr : b < z) (hs : z < 1 + b) :
    max 1 b < z ∧ z < 1 + b := ⟨max_lt hl hr, hs⟩

theorem crossing :
    max (1:ℝ) (3/4) < 3/2 ∧ (3:ℝ)/2 < 1 + 3/4 := by
  apply reversal <;> linarith

def nll (Z b : ℝ) := Real.log Z - Real.log b

/-- The excess cost of supervising one route instead of its image. -/
theorem tag_cost (Z r s : ℝ) (hr : 0 < r) (hs : 0 < s) :
    nll Z r - nll Z (r+s) = Real.log ((r+s)/r) := by
  unfold nll
  rw [Real.log_div (by positivity) hr.ne']
  ring

theorem strict_cost (Z r s : ℝ) (hr : 0 < r) (hs : 0 < s) :
    nll Z (r+s) < nll Z r := by
  have h := Real.log_lt_log hr (show r < r + s by linarith)
  unfold nll
  linarith

/-- On the same request with opposite tags, total excess loss is at least
two bits. Both systems use exactly the same probability for every other answer. -/
theorem twice (Z b : ℝ) (hb : 0 < b) :
    Real.log 4 ≤ (nll Z 1 - nll Z (1+b)) + (nll Z b - nll Z (1+b)) := by
  have h : 4 * b ≤ (1+b)*(1+b) := by nlinarith [sq_nonneg (b-1)]
  have hl := Real.log_le_log (show 0 < 4 * b by positivity) h
  rw [Real.log_mul (by positivity) hb.ne', Real.log_mul (by positivity) (by positivity)] at hl
  unfold nll
  rw [Real.log_one]
  linarith

theorem tight (Z : ℝ) :
    Real.log 4 = 2 * (nll Z 1 - nll Z (1+1)) := by
  have h := Real.log_mul (show (1:ℝ)+1 ≠ 0 by linarith) (show (1:ℝ)+1 ≠ 0 by linarith)
  rw [show ((1:ℝ)+1)*(1+1) = 4 by ring] at h
  unfold nll
  rw [Real.log_one]
  linarith

/-- For fixed non-rejection mass w, compare the two gradients on an
unanswerable example whose source label selected the unit path. -/
theorem tag_gradient (x w : ℝ) (h : 0 < w) :
    HasDerivAt (fun u => nll (Real.exp u + 1 + w) 1)
      (Real.exp x/(Real.exp x + 1 + w)) x :=
  (((((Real.hasDerivAt_exp x).add_const 1).add_const w).log (by positivity)).sub_const _)

theorem image_gradient (x w : ℝ) (h : 0 < w) :
    HasDerivAt (fun u => nll (Real.exp u + 1 + w) (Real.exp u + 1))
      (Real.exp x/(Real.exp x + 1 + w) - Real.exp x/(Real.exp x + 1)) x := by
  have h1 := (Real.hasDerivAt_exp x).add_const 1
  exact ((h1.add_const w).log (by positivity)).sub (h1.log (by positivity))

theorem opposite (x w : ℝ) (h : 0 < w) :
    0 < Real.exp x / (Real.exp x + 1 + w) ∧
    Real.exp x / (Real.exp x + 1 + w) - Real.exp x / (Real.exp x + 1) < 0 := by
  refine ⟨by positivity, sub_neg.mpr ?_⟩
  exact div_lt_div_of_pos_left (Real.exp_pos x) (by positivity) (by linarith)

end EquiSymbol.SharedTurns
