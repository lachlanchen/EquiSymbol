import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Algebra.BigOperators.Ring
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
# Selecting a second visual reading

A request i receives review with probability x i. Its cost c i includes its
frequency. Its gain rate g i is the change in expected score per unit of
review cost. The cost of the native reader is common to all policies.
-/
namespace SecondReader

variable {I : Type*} [Fintype I]

def spend (c x : I → ℝ) := ∑ i, c i * x i
def gain (c g x : I → ℝ) := ∑ i, c i * x i * g i
def legal (x : I → ℝ) := ∀ i, 0 ≤ x i ∧ x i ≤ 1

/-- Both sides of a tie at the cutoff may be split. -/
def cutoff (s x : I → ℝ) (t : ℝ) := ∀ i,
    (t < s i → x i = 1) ∧ (s i < t → x i = 0)

/-- A price comparison, with the changed gain expressed by pairs of pages. -/
theorem pairs (c g x y : I → ℝ) :
    ∑ i, ∑ j, ((c i * x i) * (c j * y j) * (g i - g j)) =
      gain c g x * spend c y - spend c x * gain c g y := by
  unfold gain spend
  simp_rw [Finset.sum_mul, Finset.mul_sum, ← Finset.sum_sub_distrib]
  exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by ring

/-- Relative to a lottery with the same expected cost, the advantage
    consists precisely of gain-rate differences across the selected boundary. -/
theorem lottery (c g x : I → ℝ) (q : ℝ)
    (budget : spend c x = spend c (fun _ => q)) :
    (∑ i, c i) * (gain c g x - gain c g (fun _ => q)) =
      ∑ i, ∑ j, ((c i * x i) * (c j * (1 - x j)) * (g i - g j)) := by
  rw [pairs]
  have a : spend c (fun j => 1 - x j) = (∑ i, c i) - spend c x := by
    unfold spend
    simp_rw [mul_sub, mul_one, Finset.sum_sub_distrib]
  have b : gain c g (fun j => 1 - x j) = (∑ i, c i * g i) - gain c g x := by
    unfold gain
    simp_rw [mul_sub, mul_one, sub_mul, Finset.sum_sub_distrib]
  have h : spend c x = (∑ i, c i) * q := by
    rw [budget]
    exact (Finset.sum_mul _ _ _).symm
  have d : gain c g (fun _ => q) = (∑ i, c i * g i) * q := by
    unfold gain
    rw [Finset.sum_mul]
    exact Finset.sum_congr rfl fun i _ => by ring
  rw [a, b, d, h]
  ring

omit [Fintype I] in
/-- Predicted gain minus the price of review is maximized separately
    for each question. No independence of the questions is needed. -/
theorem marginal {s x y : I → ℝ} {t : ℝ}
    (cut : cutoff s x t) (v : legal y) (i : I) :
    (y i - x i) * (s i - t) ≤ 0 := by
  rcases lt_trichotomy (s i) t with a|a|a
  · rw [(cut i).2 a, sub_zero]
    exact mul_nonpos_of_nonneg_of_nonpos (v i).1 (sub_nonpos.mpr a.le)
  · rw [a, sub_self, mul_zero]
  · rw [(cut i).1 a]
    exact mul_nonpos_of_nonpos_of_nonneg (sub_nonpos.mpr (v i).2) (sub_nonneg.mpr a.le)

/-- Exact regret decomposes into estimation error and the price margin,
    weighted by the probabilities of changing which pages receive review. -/
theorem decompose {c x y : I → ℝ} (g s : I → ℝ) (t : ℝ)
    (budget : spend c x = spend c y) :
    gain c g y - gain c g x =
      ∑ i, c i * ((y i - x i) * (s i - t) + (y i - x i) * (g i - s i)) := by
  calc
    _ = gain c g y - gain c g x - (spend c y - spend c x) * t := by
      rw [budget, sub_self, zero_mul, sub_zero]
    _ = _ := by
      unfold spend gain
      rw [sub_mul, Finset.sum_mul, Finset.sum_mul]
      simp_rw [← Finset.sum_sub_distrib]
      exact Finset.sum_congr rfl fun i _ => by ring

/-- The price rule with exact rates dominates every randomized allocation
    using the same budget. -/
theorem best {c g x y : I → ℝ} {t : ℝ} (pos : ∀ i, 0 ≤ c i)
    (cut : cutoff g x t) (v : legal y) (budget : spend c x = spend c y) :
    gain c g y ≤ gain c g x := by
  rw [← sub_nonpos, decompose g g t budget]
  refine Finset.sum_nonpos fun i _ => mul_nonpos_of_nonneg_of_nonpos (pos i) ?_
  rw [sub_self, mul_zero, add_zero]
  exact marginal cut v i

/-- Local errors matter only at requests whose dispatch changes. -/
theorem regret {c g s x y e : I → ℝ} {t : ℝ} (pos : ∀ i, 0 ≤ c i)
    (cut : cutoff s x t) (v : legal y) (budget : spend c x = spend c y)
    (err : ∀ i, |g i - s i| ≤ e i) :
    gain c g y - gain c g x ≤ ∑ i, c i * (|y i - x i| * e i) := by
  rw [decompose g s t budget]
  refine Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left ?_ (pos i)
  have h := marginal cut v i
  have hb := le_abs_self ((y i - x i) * (g i - s i))
  rw [abs_mul] at hb
  exact (add_le_of_nonpos_left h).trans
    (hb.trans (mul_le_mul_of_nonneg_left (err i) (abs_nonneg _)))

/-- The margin at a request pays for exactly this much error. -/
theorem margin_regret {c g s x y e : I → ℝ} {t : ℝ} (pos : ∀ i, 0 ≤ c i)
    (cut : cutoff s x t) (v : legal y) (budget : spend c x = spend c y)
    (err : ∀ i, |g i - s i| ≤ e i) :
    gain c g y - gain c g x ≤ ∑ i, c i * (|y i - x i| * (e i - |s i - t|)) := by
  rw [decompose g s t budget]
  refine Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left ?_ (pos i)
  have h := abs_of_nonpos (marginal cut v i)
  rw [abs_mul] at h
  have hb := le_abs_self ((y i - x i) * (g i - s i))
  rw [abs_mul] at hb
  have hc := hb.trans (mul_le_mul_of_nonneg_left (err i) (abs_nonneg _))
  rw [mul_sub |y i - x i| (e i) |s i - t|, h]
  linarith

/-- When all errors fit the local margins, paying for any other
    combination of readings at this cost cannot help. -/
theorem certified {c g s x y : I → ℝ} {t : ℝ} (pos : ∀ i, 0 ≤ c i)
    (cut : cutoff s x t) (v : legal y) (budget : spend c x = spend c y)
    (err : ∀ i, |g i - s i| ≤ |s i - t|) :
    gain c g y ≤ gain c g x := by
  have h := margin_regret (e := fun i => |s i - t|) pos cut v budget err
  simp only [sub_self, mul_zero, Finset.sum_const_zero] at h
  exact sub_nonpos.mp h

theorem moved {c x y : I → ℝ} (pos : ∀ i, 0 ≤ c i) (u : legal x)
    (v : legal y) (budget : spend c x = spend c y) :
    (∑ i, c i * |y i - x i|) ≤ 2 * min (spend c x) ((∑ i, c i) - spend c x) := by
  have left : (∑ i, c i * |y i - x i|) ≤ spend c x + spend c y := by
    unfold spend
    rw [← Finset.sum_add_distrib]
    refine Finset.sum_le_sum fun i _ => ?_
    rw [← mul_add]
    exact mul_le_mul_of_nonneg_left (abs_le.mpr (by constructor <;> linarith [(u i).1, (v i).1])) (pos i)
  have right : (∑ i, c i * |y i - x i|) ≤ 2 * (∑ i, c i) - (spend c x + spend c y) := by
    unfold spend
    rw [Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
    refine Finset.sum_le_sum fun i _ => ?_
    rw [mul_comm (2 : ℝ), ← mul_add, ← mul_sub]
    exact mul_le_mul_of_nonneg_left (abs_le.mpr (by constructor <;> linarith [(u i).2, (v i).2])) (pos i)
  rcases le_total (spend c x) ((∑ i, c i) - spend c x) with h|h
  · rw [min_eq_left h]
    linarith
  · rw [min_eq_right h]
    linarith

/-- Spending almost none or almost all of the review budget limits the
    largest possible loss from uniform error in the estimated gain rate. -/
theorem uniform {c g s x y : I → ℝ} {t d : ℝ} (pos : ∀ i, 0 ≤ c i)
    (cut : cutoff s x t) (u : legal x) (v : legal y)
    (budget : spend c x = spend c y) (hd : 0 ≤ d) (err : ∀ i, |g i - s i| ≤ d) :
    gain c g y - gain c g x ≤ 2 * min (spend c x) ((∑ i, c i) - spend c x) * d := by
  refine (regret (e := fun _ => d) pos cut v budget err).trans ?_
  simp_rw [← mul_assoc, ← Finset.sum_mul]
  exact mul_le_mul_of_nonneg_right (moved pos u v budget) hd

end SecondReader
