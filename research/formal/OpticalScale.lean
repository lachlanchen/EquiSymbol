import Mathlib.Data.Real.Basic
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum

/-!
Changing units in the conditional mean computed by an optical classifier.
The exact expectation is unchanged. The second part addresses range in a
binary accumulator using an explicit model of rounded operations.
-/
noncomputable section
namespace EquiSymbol.OpticalScale
open Finset

variable {I : Type}

def numerator (s : Finset I) (p v : I → ℝ) : ℝ := ∑ i ∈ s, p i * v i

/-- The partition sum and all query probabilities remain in their original units. -/
theorem change_units (s : Finset I) (p v : I → ℝ) {b : ℝ} (hb : b ≠ 0) :
    numerator s (fun i => b * p i) v / b = numerator s p v := by
  apply (div_eq_iff hb).2
  unfold numerator
  rw [sum_mul]
  exact sum_congr rfl (fun _ _ => by ring)

/-- A running numerator need never be expressed in the temporary units. -/
theorem update (s : Finset I) (p v : I → ℝ) (old correction z : ℝ)
    {b : ℝ} (hb : b ≠ 0) :
    (old * correction + numerator s (fun i => b * p i) v / b) / z =
    (old * correction + numerator s p v) / z := by rw [change_units s p v hb]

def Grid (d x : ℝ) : Prop := ∃ k : ℤ, x = k * d

theorem grid_add {d x y : ℝ} (hx : Grid d x) (hy : Grid d y) : Grid d (x+y) := by
  obtain ⟨a, rfl⟩ := hx
  obtain ⟨b, rfl⟩ := hy
  exact ⟨a+b, by rw [Int.cast_add]; ring⟩

theorem grid_mul {a b x y : ℝ} (hx : Grid a x) (hy : Grid b y) :
    Grid (a*b) (x*y) := by
  obtain ⟨j, rfl⟩ := hx
  obtain ⟨k, rfl⟩ := hy
  exact ⟨j*k, by rw [Int.cast_mul]; ring⟩

theorem grid_nested {a b x : ℝ} (h : Grid a b) (hx : Grid b x) : Grid a x := by
  obtain ⟨j, rfl⟩ := hx
  obtain ⟨i, rfl⟩ := h
  exact ⟨j*i, by rw [Int.cast_mul]; ring⟩

theorem first_tick {d x : ℝ} (hd : 0 ≤ d) (hx : Grid d x) (hn : x ≠ 0) :
    d ≤ |x| := by
  obtain ⟨j, rfl⟩ := hx
  have nz : j ≠ 0 := by
    intro h
    simp [h] at hn
  have jk : 1 ≤ |j| := Int.add_one_le_of_lt (abs_pos.mpr nz)
  have cast : (1:ℝ) ≤ |(j:ℝ)| := by exact_mod_cast jk
  rw [abs_mul, abs_of_nonneg hd]
  exact le_mul_of_one_le_left hd cast

/-- At a binary spacing commensurable with the input grid, nearest
rounding preserves the grid. Ties may be resolved in either direction. -/
def Rounded (d x y : ℝ) : Prop := ∃ h : ℝ,
    (Grid h d ∨ Grid d h) ∧ Grid h y ∧
    (∀ z : ℝ, Grid h z → |x-y| ≤ |x-z|)

theorem round_grid {d x y : ℝ} (hx : Grid d x) (r : Rounded d x y) :
    Grid d y := by
  obtain ⟨h, either, out, nearest⟩ := r
  rcases either with a | b
  · have ne := nearest x (grid_nested a hx)
    rw [sub_self, abs_zero] at ne
    have same : x = y := sub_eq_zero.mp (abs_eq_zero.mp (le_antisymm ne (abs_nonneg _)))
    exact same ▸ hx
  · exact grid_nested b out

/-- Binary32 masses times binary16 values in units enlarged by 64 bits. -/
def unit : ℝ := 1 / 2^109
def lift : ℝ := 2^64
def u : ℝ := 1 / 2^24

theorem grid_product {p v : ℝ} (hp : Grid (1 / 2^149) p) (hv : Grid (1 / 2^24) v) :
    Grid unit (lift*p*v) := by
  have hl : Grid lift lift := ⟨1, by simp⟩
  have same : unit = (lift * (1 / 2^149)) * (1 / 2^24) := by norm_num [unit,lift]
  rw [same]
  exact grid_mul (grid_mul hl hp) hv

theorem least_factor (b : ℝ) :
    (1:ℝ)/2^126 ≤ b * (1/2^149) * (1/2^24) ↔ 2^47 ≤ b := by
  have pos : 0 < ((1:ℝ) / 2^149 * (1/2^24)) := by norm_num
  rw [mul_assoc, ← div_le_iff₀ pos]
  norm_num

/-- Leaf products, unrounded addition, and rounding are separate operations.
This covers multiply followed by add as well as a fused multiply-add. A
shorter path can be padded at no cost to its value. -/
inductive Eval : ℕ → ℕ → ℝ → Prop
  | zero : Eval 0 0 0
  | leaf (p v : ℝ) (pm : |p| ≤ 1) (vm : |v| ≤ 1)
      (pg : Grid (1/2^149) p) (vg : Grid (1/2^24) v) : Eval 1 0 (lift*p*v)
  | plus {m n d : ℕ} {x y : ℝ} : Eval m d x → Eval n d y → Eval (m+n) d (x+y)
  | round {m d : ℕ} {x y : ℝ} : Eval m d x → Rounded unit x y →
      |y| ≤ (1+u)*|x| → Eval m (d+1) y
  | pad {m d : ℕ} {x : ℝ} : Eval m d x → Eval m (d+1) x

theorem eval_grid {m d : ℕ} {x : ℝ} (e : Eval m d x) : Grid unit x := by
  induction e with
  | zero => exact ⟨0, by simp⟩
  | leaf _ _ _ _ pg vg => exact grid_product pg vg
  | plus _ _ h k => exact grid_add h k
  | round _ hr _ h => exact round_grid h hr
  | pad _ h => exact h

theorem normal_or_zero {m d : ℕ} {x : ℝ} (e : Eval m d x) (hn : x ≠ 0) :
    (1:ℝ)/2^126 ≤ |x| := by
  have small : (1:ℝ)/2^126 ≤ unit := by norm_num [unit]
  exact small.trans (first_tick (by norm_num [unit]) (eval_grid e) hn)

theorem scale_pos : 0 < lift := by norm_num [lift]
theorem u_pos : 0 < u := by norm_num [u]

def cap (d : ℕ) := 1 + 2*(d:ℝ)*u

theorem cap_step {d : ℕ} (hd : d + 1 ≤ 2048) :
    (1+u)*cap d ≤ cap (d+1) := by
  have h : (d:ℝ) ≤ 2048 := by exact_mod_cast (Nat.le_of_succ_le hd)
  have hs : 2*(d:ℝ)*u ≤ 1 :=
    (mul_le_mul_of_nonneg_right
      (mul_le_mul_of_nonneg_left h (by norm_num : (0:ℝ) ≤ 2)) u_pos.le).trans
      (by norm_num [u])
  unfold cap
  push_cast
  linarith only [mul_le_mul_of_nonneg_right hs u_pos.le]

/-- Conditional on the stated local rounding budget, any reduction tree of
the indicated size stays well inside the large end of the normal range. -/
theorem eval_bound {m d : ℕ} {x : ℝ} (e : Eval m d x) (hd : d ≤ 2048) :
    |x| ≤ m * lift * cap d := by
  induction e with
  | zero => simp
  | leaf p v pm vm _ _ =>
    rw [abs_mul, abs_mul, abs_of_pos scale_pos]
    simp only [cap, Nat.cast_one, Nat.cast_zero, mul_zero, zero_mul, add_zero, mul_one, one_mul]
    exact (mul_le_of_le_one_right (mul_nonneg scale_pos.le (abs_nonneg _)) vm).trans
      (mul_le_of_le_one_right scale_pos.le pm)
  | plus _ _ h k =>
    rw [Nat.cast_add, add_mul, add_mul]
    exact (abs_add_le _ _).trans (add_le_add (h hd) (k hd))
  | @round m d x y _ _ hy ih =>
    calc
      |y| ≤ (1+u)*|x| := hy
      _ ≤ (1+u)*(m * lift * cap d) := mul_le_mul_of_nonneg_left
        (ih (Nat.le_of_succ_le hd)) (add_nonneg zero_le_one u_pos.le)
      _ = m * lift * ((1+u)*cap d) := by ring
      _ ≤ m * lift * cap (d+1) := mul_le_mul_of_nonneg_left (cap_step hd)
        (mul_nonneg (Nat.cast_nonneg _) scale_pos.le)
  | pad _ ih =>
    apply (ih (Nat.le_of_succ_le hd)).trans
    apply mul_le_mul_of_nonneg_left _ (mul_nonneg (Nat.cast_nonneg _) scale_pos.le)
    unfold cap
    push_cast
    linarith only [u_pos]

theorem headroom {m d : ℕ} {x : ℝ} (e : Eval m d x) (hm : m ≤ 1024) (hd : d ≤ 2048) :
    |x| ≤ (2:ℝ)^75 := by
  have h : (m:ℝ) ≤ 1024 := by exact_mod_cast hm
  have k : (d:ℝ) ≤ 2048 := by exact_mod_cast hd
  have c : cap d ≤ 2 := by
    have b := mul_le_mul_of_nonneg_right
      (mul_le_mul_of_nonneg_left k (by norm_num : (0:ℝ) ≤ 2)) u_pos.le
    unfold cap
    exact (add_le_add_left b 1).trans (by norm_num [u])
  calc
    |x| ≤ m * lift * cap d := eval_bound e hd
    _ ≤ m * lift * 2 := mul_le_mul_of_nonneg_left c
      (mul_nonneg (Nat.cast_nonneg _) scale_pos.le)
    _ ≤ 1024 * lift * 2 := mul_le_mul_of_nonneg_right
      (mul_le_mul_of_nonneg_right h scale_pos.le) (by norm_num)
    _ = 2^75 := by norm_num [lift]

end EquiSymbol.OpticalScale
