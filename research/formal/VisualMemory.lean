import Mathlib.Data.Real.Archimedean
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum

/-!
Each displacement band has constant preference. After summation by parts,
only the internal cuts, weighted by jumps in preference, carry CDF error.
Statements are over the reals. No assumption that the learned attention is
a correct explanation or that the next question has an extractive answer.
-/
noncomputable section
open Finset

namespace EquiSymbol.VisualMemory

def grid (k x : ℝ) : ℝ := (⌊k*x+1/2⌋ : ℤ) / k

theorem precision {k : ℝ} (hk : 0 < k) (x : ℝ) :
    |grid k x - x| ≤ (1/2)/k := by
  have a : (⌊k*x+1/2⌋ : ℤ) ≤ k*x+1/2 := Int.floor_le _
  have b : k*x+1/2 < (⌊k*x+1/2⌋ : ℤ) + (1:ℝ) := Int.lt_floor_add_one _
  unfold grid
  rw [abs_le, neg_le_sub_iff_le_add, sub_le_iff_le_add]
  constructor
  · have h : x - (1/2)/k ≤ (⌊k*x+1/2⌋ : ℤ) / k := by
      apply (le_div_iff₀ hk).mpr
      rw [sub_mul, div_mul_cancel₀ _ hk.ne']
      linarith
    linarith
  · apply (div_le_iff₀ hk).mpr
    rw [add_mul, div_mul_cancel₀ _ hk.ne']
    linarith

theorem ordered {k x y : ℝ} (hk : 0 < k) (h : x ≤ y) : grid k x ≤ grid k y := by
  apply div_le_div_of_nonneg_right _ hk.le
  exact Int.cast_le.mpr (Int.floor_mono (add_le_add_right (mul_le_mul_of_nonneg_left h hk.le) _))

theorem first {k : ℝ} : grid k 0 = 0 := by
  have a : ⌊(1/2:ℝ)⌋ = 0 := Int.floor_eq_iff.mpr (by norm_num)
  unfold grid
  rw [mul_zero, zero_add, a, Int.cast_zero,zero_div]

theorem last (k : ℕ) (hk : 0 < k) : grid k 1 = 1 := by
  have a : ⌊(k:ℝ)+1/2⌋ = (k:ℤ) := by
    apply Int.floor_eq_iff.mpr
    rw [Int.cast_natCast]
    constructor <;> linarith
  have p : (0:ℝ) < k := Nat.cast_pos.mpr hk
  unfold grid
  rw [mul_one, a, Int.cast_natCast, div_self p.ne']

def mass (n : ℕ) (F w : ℕ → ℝ) :=
  ∑ i ∈ range (n+1), (F (i+1) - F i) * w i

theorem by_parts (n : ℕ) (F w : ℕ → ℝ) :
    mass n F w =
    F (n+1)*w n - F 0*w 0 +
    ∑ i ∈ range n, F (i+1) * (w i - w (i+1)) := by
  unfold mass
  induction n with
  | zero => simp [sub_mul]
  | succ n ih =>
    rw [sum_range_succ, ih, sum_range_succ]
    ring

theorem total (n : ℕ) (F : ℕ → ℝ) (h : F 0 = 0) (e : F (n+1) = 1) :
    mass n F (fun _ => 1) = 1 := by
  simp [by_parts, h, e]

def variation (n : ℕ) (w : ℕ → ℝ) := ∑ i ∈ range n, |w i - w (i+1)|

theorem envelope (n : ℕ) (F G w : ℕ → ℝ) {b : ℝ}
    (left : F 0 = G 0) (right : F (n+1) = G (n+1))
    (h : ∀ i ∈ range n, |F (i+1)-G (i+1)| ≤ b) :
    |mass n F w - mass n G w| ≤ b * variation n w := by
  rw [by_parts, by_parts, left, right, add_sub_add_left_eq_sub, ← sum_sub_distrib]
  refine (abs_sum_le_sum_abs _ _).trans ?_
  unfold variation
  rw [mul_sum]
  refine sum_le_sum (fun i hi => ?_)
  rw [← sub_mul, abs_mul]
  exact mul_le_mul_of_nonneg_right (h i hi) (abs_nonneg _)

theorem rounded_envelope (n : ℕ) (F w : ℕ → ℝ) {k : ℝ} (hk : 0 < k)
    (left : grid k (F 0) = F 0) (right : grid k (F (n+1)) = F (n+1)) :
    |mass n (grid k ∘ F) w - mass n F w| ≤ ((1/2)/k) * variation n w :=
  envelope n _ _ _ left right (fun _ _ => precision hk _)

theorem scale {x y b w : ℝ} (h : |x-y| ≤ b) (hw : 0 ≤ w) :
    |w*x - w*y| ≤ w*b := by
  rw [← mul_sub, abs_mul, abs_of_nonneg hw]
  exact mul_le_mul_of_nonneg_left h hw

theorem wins {α : Type} {s t radius : α → ℝ} {a : α}
    (bounded : ∀ i, |s i - t i| ≤ radius i)
    (gap : ∀ j, j ≠ a → t j + radius j < t a - radius a) :
    ∀ j, j ≠ a → s j < s a := by
  intro j h
  linarith [(abs_le.mp (bounded a)).1, (abs_le.mp (bounded j)).2, gap j h]

/-- The emitted answer can depend on the previous focus. The new focus
    in this architecture depends instead on the last two inquiries. -/
def update {Q F A : Type} (focus : Q → Q → F) (act : Q → Q → F → A)
    (prior : Q × F) (q : Q) : A × (Q × F) :=
  (act prior.1 q prior.2, q, focus prior.1 q)

theorem two_questions {Q F A : Type} (focus : Q → Q → F) (act : Q → Q → F → A)
    (p r : Q × F) (q v : Q) :
    (update focus act (update focus act p q).2 v).2 =
    (update focus act (update focus act r q).2 v).2 := rfl

end EquiSymbol.VisualMemory
