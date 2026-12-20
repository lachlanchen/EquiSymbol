import Mathlib.Data.Real.Basic
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! Adding visual context after a glyph. The first results bound the
orientation change before sequence mixing. The second separate the address
and appearance effects in paired conditional continuation costs. -/

noncomputable section
namespace EquiSymbol.VisualReturn

variable {J : Type} [Fintype J]

def dot (e v : J → ℝ) : ℝ := ∑ i, e i * v i
def energy (e : J → ℝ) : ℝ := dot e e
def add (e v : J → ℝ) (i : J) := e i + v i
def scale (k : ℝ) (v : J → ℝ) (i : J) := k*v i

theorem nonneg (e : J → ℝ) : 0 ≤ energy e :=
  Finset.sum_nonneg fun i _ => mul_self_nonneg (e i)

theorem scaled (v : J → ℝ) (k : ℝ) : energy (scale k v) = k^2 * energy v := by
  unfold energy dot scale
  rw [Finset.mul_sum]
  exact Finset.sum_congr rfl fun i _ => by ring

theorem half_energy (e v : J → ℝ) (r : ℝ) (hr : r*r = energy e)
    (h : energy v ≤ 1) : 4 * energy (scale (r / 2) v) ≤ energy e := by
  rw [scaled, ← hr]
  nlinarith [mul_le_mul_of_nonneg_left h (mul_self_nonneg r)]

theorem expanded (e v : J → ℝ) :
    energy (add e v) = energy e + 2 * dot e v + energy v := by
  unfold energy dot add
  rw [Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl fun i _ => by ring

theorem inner (e v : J → ℝ) :
    dot e (add e v) = energy e + dot e v := by
  unfold energy dot add
  simp only [mul_add, Finset.sum_add_distrib]

theorem same_side (e v : J → ℝ) (p : 0 < energy e)
    (h : 4 * energy v ≤ energy e) : 0 < dot e (add e v) := by
  have hz := nonneg (add e v)
  rw [expanded] at hz
  rw [inner]
  linarith

theorem energy_floor (e v : J → ℝ)
    (h : 4 * energy v ≤ energy e) : energy e ≤ 4 * energy (add e v) := by
  have hz := nonneg (add e (scale 2 v))
  rw [expanded, scaled] at hz
  have hx : dot e (scale 2 v) = 2 * dot e v := by
    unfold dot scale
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun i _ => by ring
  rw [hx] at hz
  rw [expanded]
  linarith

theorem angle_bound (e v : J → ℝ) (h : 4 * energy v ≤ energy e) :
    3 * energy e * energy (add e v) ≤ 4 * (dot e (add e v))^2 := by
  rw [inner, expanded]
  have hz := mul_nonneg (nonneg e) (sub_nonneg.mpr h)
  nlinarith [sq_nonneg (4*dot e v + energy e)]

def addr (x y z t : ℝ) := (x+y-z-t)/4
def appearance (x y z t : ℝ) := (x-y+z-t)/4
def interaction (x y z t : ℝ) := (x-y-z+t)/4

theorem aligned (x y z t : ℝ) :
    x-t = 2*(addr x y z t + appearance x y z t) := by
  unfold addr appearance
  ring

theorem conflicting (x y z t : ℝ) :
    y-z = 2*(addr x y z t - appearance x y z t) := by
  unfold addr appearance
  ring

theorem stronger (x y z t : ℝ) :
    y-z < 0 ↔ addr x y z t < appearance x y z t := by
  rw [conflicting]
  constructor <;> intro h <;> linarith

theorem identification (x y z t : ℝ) :
    (x = y ∧ z = t) ↔
      (appearance x y z t = 0 ∧ interaction x y z t = 0) := by
  unfold appearance interaction
  constructor <;> rintro ⟨a,b⟩ <;> constructor <;> linarith

theorem caption_bias (x y z t h : ℝ) :
    addr (x+h) (y+h) (z+h) (t+h) = addr x y z t ∧
    appearance (x+h) (y+h) (z+h) (t+h) = appearance x y z t ∧
    interaction (x+h) (y+h) (z+h) (t+h) = interaction x y z t := by
  unfold addr appearance interaction
  constructor
  · ring
  constructor <;> ring

theorem both_addresses (x y z t : ℝ) :
    (0 < x-y ∧ 0 < z-t) ↔ |interaction x y z t| < appearance x y z t := by
  rw [abs_lt]
  unfold interaction appearance
  constructor <;> rintro ⟨a,b⟩ <;> constructor <;> linarith

end EquiSymbol.VisualReturn
