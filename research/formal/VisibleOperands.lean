import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.FieldSimp

/-!
An operand is what the previous speaker actually made visible. The errors
below are absolute, and include any conversion and rounding in the display.
The results are conditional on choosing the intended operation and positions.
-/
namespace EquiSymbol.VisibleOperands

theorem printed_sum (x y a b z e f g : ℝ)
    (ha : |a-x| ≤ e) (hb : |b-y| ≤ f) (hz : |z-(a+b)| ≤ g) :
    |z-(x+y)| ≤ g + (e+f) := by
  rw [abs_le] at ha hb hz ⊢
  constructor <;> linarith

theorem printed_product (x y a b z e f g : ℝ)
    (ha : |a-x| ≤ e) (hb : |b-y| ≤ f) (hz : |z-a*b| ≤ g) :
    |z-x*y| ≤ g + (|b| * e+|x| * f) := by
  have h1 : |b*(a-x)| ≤ |b| * e := by
    rw [abs_mul]; exact mul_le_mul_of_nonneg_left ha (abs_nonneg _)
  have h2 : |x*(b-y)| ≤ |x| * f := by
    rw [abs_mul]; exact mul_le_mul_of_nonneg_left hb (abs_nonneg _)
  rw [abs_le] at h1 h2 hz ⊢
  constructor <;> linarith

/-- Use the displayed denominator, the usable quantity at answer time. -/
theorem usable_denom (b y f : ℝ) (hb : |b-y| ≤ f) (hf : f < |b|) :
    0 < |b|-f ∧ |b|-f ≤ |y| := by
  have h := abs_add_le (b-y) y
  rw [sub_add_cancel] at h
  constructor <;> linarith

/-- Subtract the same offset for a ratio (0) or relative change (1). -/
theorem printed_ratio (x y a b z e f g offset : ℝ)
    (ha : |a-x| ≤ e) (hb : |b-y| ≤ f) (hf : f < |b|)
    (hz : |z-(a/b-offset)| ≤ g) :
    |z-(x/y-offset)| ≤ g + (e + |a/b| * f) / (|b|-f) := by
  obtain ⟨hp,hl⟩ := usable_denom b y f hb hf
  have hyn : y ≠ 0 := abs_pos.mp (lt_of_lt_of_le hp hl)
  have hbn : b ≠ 0 := abs_pos.mp (lt_of_le_of_lt (le_trans (abs_nonneg _) hb) hf)
  have q : (a/b-x/y)*y = (a-x)-(a/b)*(b-y) := by
    field_simp
    ring
  have u : |(a/b)*(b-y)| ≤ |a/b| * f := by
    rw [abs_mul]; exact mul_le_mul_of_nonneg_left hb (abs_nonneg _)
  have v : |a/b-x/y| ≤ (e+|a/b| * f)/(|b|-f) := by
    rw [le_div_iff₀ hp]
    refine le_trans (mul_le_mul_of_nonneg_left hl (abs_nonneg _)) ?_
    rw [←abs_mul,q]
    exact le_trans (abs_sub _ _) (add_le_add ha u)
  rw [abs_le] at v hz ⊢
  constructor <;> linarith

/-- A sufficient local certificate, with the predicted ratio expressed in
the same units as the grader. It assumes separate guarantees on the inputs. -/
theorem ratio_certificate (x y a b z e f g offset tol : ℝ)
    (ha : |a-x| ≤ e) (hb : |b-y| ≤ f) (hf : f < |b|)
    (hz : |z-(a/b-offset)| ≤ g)
    (budget : e + |a/b| * f ≤ (tol-g) * (|b|-f)) :
    |z-(x/y-offset)| ≤ tol := by
  refine le_trans (printed_ratio x y a b z e f g offset ha hb hf hz) ?_
  have h := (div_le_iff₀ (usable_denom b y f hb hf).1).mpr budget
  linarith

/-- Each input may pass the five-place test and still give a wrong sum. -/
theorem tolerance_not_closed :
    ∃ a b x y : ℝ, |a-x| ≤ 1/100000 ∧ |b-y| ≤ 1/100000 ∧
      1/100000 < |(a+b)-(x+y)| := by
  refine ⟨1/100000,1/100000,0,0,?_,?_,?_⟩ <;> norm_num [abs_le, lt_abs]

/-- When two disjoint groups m and t give the same visible answer,
for any allocation of their total the probability excludes exactly the other mass. -/
theorem hidden_routes (m t bad : ℝ) (hm : 0 ≤ m) (ht : 0 ≤ t)
    (hb : 0 ≤ bad) (hz : 0 < m+t+bad) :
    m/(m+t+bad) + t/(m+t+bad) = 1-bad/(m+t+bad) ∧
    m/(m+t+bad) ≤ 1-bad/(m+t+bad) ∧
    0 ≤ 1-bad/(m+t+bad) ∧ 1-bad/(m+t+bad) ≤ 1 := by
  have h : m/(m+t+bad) + t/(m+t+bad) = 1-bad/(m+t+bad) := by
    field_simp
  have m0 := div_nonneg hm (le_of_lt hz)
  have t0 := div_nonneg ht (le_of_lt hz)
  have b0 := div_nonneg hb (le_of_lt hz)
  exact ⟨h,by linarith,by linarith,by linarith⟩

end EquiSymbol.VisibleOperands
