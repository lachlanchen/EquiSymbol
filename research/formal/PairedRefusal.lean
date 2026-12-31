import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Data.Real.Basic

/-!
A pair contributes on a half-open interval of score thresholds.
The counts allow different weights for different passages.
-/

namespace PairedRefusal

variable {ι : Type*}

noncomputable def reward (a b w t : ℝ) : ℝ := if b < t ∧ t ≤ a then w else 0

noncomputable def after (x w t : ℝ) : ℝ := if x < t then w else 0

theorem one (a b w t : ℝ) :
    reward a b w t =
      if b < a then after b w t - after a w t else 0 := by
  by_cases h : b < a
  · by_cases l : b < t
    · by_cases r : a < t
      · simp [reward, after, h, l, r, not_le.mpr r]
      · simp [reward, after, h, l, r, le_of_not_gt r]
    · have r : ¬ a < t := fun q => l (h.trans q)
      simp [reward, after, h, l, r]
  · have e : ¬ (b < t ∧ t ≤ a) := fun z => h (lt_of_lt_of_le z.1 z.2)
    simp [reward, h, e]

theorem sweep (I : Finset ι) (a b w : ι → ℝ) (t : ℝ) :
    ∑ i ∈ I, reward (a i) (b i) (w i) t =
    (∑ i ∈ I, if b i < a i then after (b i) (w i) t else 0) -
    (∑ i ∈ I, if b i < a i then after (a i) (w i) t else 0) := by
  rw [← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [one]
  by_cases hi : b i < a i <;> simp [hi]

theorem same_cell (I : Finset ι) (a b w : ι → ℝ) (x y : ℝ)
    (ha : ∀ i ∈ I, a i < x ↔ a i < y)
    (hb : ∀ i ∈ I, b i < x ↔ b i < y) :
    ∑ i ∈ I, reward (a i) (b i) (w i) x =
    ∑ i ∈ I, reward (a i) (b i) (w i) y := by
  refine Finset.sum_congr rfl fun i hi => ?_
  simp only [one, after, ha i hi, hb i hi]

theorem global (I : Finset ι) (a b w : ι → ℝ) (cuts : Finset ℝ) (floor best : ℝ)
    (hn : ∀ i ∈ I, 0 ≤ w i)
    (opt : ∀ y ∈ cuts, ∑ i ∈ I, reward (a i) (b i) (w i) y ≤
                         ∑ i ∈ I, reward (a i) (b i) (w i) best)
    (cover : ∀ x, floor ≤ x → (∃ i ∈ I, x ≤ a i) → ∃ y ∈ cuts,
      (∀ i ∈ I, a i < x ↔ a i < y) ∧ (∀ i ∈ I, b i < x ↔ b i < y))
    {x : ℝ} (hx : floor ≤ x) :
    ∑ i ∈ I, reward (a i) (b i) (w i) x ≤
    ∑ i ∈ I, reward (a i) (b i) (w i) best := by
  by_cases h : ∃ i ∈ I, x ≤ a i
  · obtain ⟨y, iy, pa, pb⟩ := cover x hx h
    rw [same_cell I a b w x y pa pb]
    exact opt y iy
  · refine Finset.sum_le_sum fun i hi => ?_
    have q : ¬ x ≤ a i := fun hz => h ⟨i, hi, hz⟩
    simp only [reward, q, and_false, if_false]
    split
    · exact hn i hi
    · exact le_rfl

noncomputable def keep {α : Type*} (t score : ℝ) (answer : α) : Option α :=
  if score < t then none else some answer

theorem retain {α : Type*} {x y score : ℝ} (h : x ≤ y) (answer : α) :
    keep y score answer = none ∨ keep y score answer = keep x score answer := by
  by_cases q : score < y
  · exact Or.inl (by simp [keep, q])
  · have p : ¬ score < x := fun e => q (lt_of_lt_of_le e h)
    exact Or.inr (by simp [keep, q, p])

end PairedRefusal
