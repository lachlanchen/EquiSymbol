import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.LinearCombination
import Mathlib.Tactic.Ring

/-!
For one coordinate of a shared vector, which part of a desired update
can be represented by the existing addresses? No optimizer is assumed.
The statements add over coordinates and over disjoint address classes.
-/

namespace EquiSymbol.SharedCenters
noncomputable section

variable {I : Type*}

def loss (s : Finset I) (g : I → ℝ) (v : ℝ) : ℝ :=
  ∑ i ∈ s, (g i - v)^2

def centre (s : Finset I) (g : I → ℝ) : ℝ :=
  (∑ i ∈ s, g i) / s.card

theorem balanced (s : Finset I) (g : I → ℝ) :
    (∑ i ∈ s, g i) = s.card * centre s g := by
  by_cases e : s = ∅
  · simp [e]
  · unfold centre
    have hn : (s.card : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (Finset.card_ne_zero.mpr (Finset.nonempty_iff_ne_empty.mpr e))
    exact (mul_div_cancel₀ _ hn).symm

/-- Exact excess from choosing a different shared update. -/
theorem projection (s : Finset I) (g : I → ℝ) (v : ℝ) :
    loss s g v = loss s g (centre s g) + s.card * (centre s g - v)^2 := by
  set m := centre s g
  have zero : ∑ i ∈ s, (g i - m) = 0 := by
    rw [Finset.sum_sub_distrib, Finset.sum_const, nsmul_eq_mul, balanced s g, sub_self]
  calc
    _ = ∑ i ∈ s, ((g i - m)^2 + (m - v)^2 + 2*(m-v)*(g i - m)) := by
      exact Finset.sum_congr rfl fun i _ => by ring
    _ = _ := by
      rw [Finset.sum_add_distrib, Finset.sum_add_distrib, ← Finset.mul_sum, zero,
        mul_zero, add_zero, Finset.sum_const, nsmul_eq_mul]
      rfl

theorem minimum (s : Finset I) (g : I → ℝ) (v : ℝ) :
    loss s g (centre s g) ≤ loss s g v := by
  rw [projection s g v]
  exact le_add_of_nonneg_right (mul_nonneg (Nat.cast_nonneg _) (sq_nonneg _))

theorem retained (s : Finset I) (g : I → ℝ) :
    (∑ i ∈ s, (g i)^2) = loss s g (centre s g) + s.card * (centre s g)^2 := by
  simpa only [loss, sub_zero] using projection s g 0

theorem exact_iff (s : Finset I) (g : I → ℝ) :
    loss s g (centre s g) = 0 ↔ ∀ i ∈ s, g i = centre s g := by
  unfold loss
  rw [Finset.sum_eq_zero_iff_of_nonneg (fun i _ => sq_nonneg _)]
  simp only [sq_eq_zero_iff, sub_eq_zero]

/-- If only k of n entries are active, the projected squared norm is at
    most k/n of the full squared norm. Products keep empty classes legal. -/
theorem sparse (s t : Finset I) (g : I → ℝ) (part : t ⊆ s)
    (idle : ∀ i ∈ s, i ∉ t → g i = 0) :
    (s.card : ℝ) * (s.card * (centre s g)^2) ≤
    t.card * (∑ i ∈ s, (g i)^2) := by
  have e : (∑ i ∈ s, g i) = ∑ i ∈ t, g i := (Finset.sum_subset part idle).symm
  have f : (∑ i ∈ s, (g i)^2) = ∑ i ∈ t, (g i)^2 :=
    (Finset.sum_subset part (fun i hi out => by rw [idle i hi out, sq, zero_mul])).symm
  have nn : 0 ≤ loss t g (centre t g) := Finset.sum_nonneg fun _ _ => sq_nonneg _
  calc
    _ = ((∑ i ∈ s, g i))^2 := by rw [balanced s g]; ring
    _ = ((t.card : ℝ) * centre t g)^2 := by rw [e, balanced t g]
    _ = (t.card : ℝ) * (t.card * (centre t g)^2) := by ring
    _ ≤ _ := by
      rw [f, retained t g]
      exact mul_le_mul_of_nonneg_left (le_add_of_nonneg_left nn) (Nat.cast_nonneg _)

/-- Splitting a class frees exactly this much squared adjustment error.
    The two proposed child classes need not have equal population. -/
theorem split_gain [DecidableEq I] (s t : Finset I) (g : I → ℝ) (h : Disjoint s t) :
    ((s.card : ℝ) + t.card) * (loss (s ∪ t) g (centre (s ∪ t) g)
      - (loss s g (centre s g) + loss t g (centre t g))) =
    s.card * (t.card : ℝ) * (centre s g - centre t g)^2 := by
  have hsum := balanced (s ∪ t) g
  rw [Finset.sum_union h, Finset.card_union_of_disjoint h, Nat.cast_add,
    balanced s g, balanced t g] at hsum
  have decomp : ∀ v, loss (s ∪ t) g v = loss s g v + loss t g v :=
    fun _ => Finset.sum_union h
  rw [decomp, projection s g (centre (s ∪ t) g), projection t g (centre (s ∪ t) g)]
  have z2 := congrArg (fun v : ℝ => v^2) (sub_eq_zero.mpr hsum)
  dsimp only at z2
  linear_combination z2

end
end EquiSymbol.SharedCenters
