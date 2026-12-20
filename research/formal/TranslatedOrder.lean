import Mathlib.Data.Fintype.BigOperators
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Algebra.BigOperators.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp

/- Predicting a translation as contextualized ink. The signed and common
   components are separated before estimating a pair of softmax scores.
   Positive factors w i and r i allow arbitrary content and order logits
   a i and b i by taking w i = exp(a i) and r i = exp(b i). -/
noncomputable section
namespace EquiSymbol.TranslatedOrder
open Finset

namespace Read
variable {I : Type} [Fintype I]

def moment (s z : I → ℝ) : ℝ := (∑ i, s i * z i) / (Fintype.card I : ℝ)

/-- The permutation acts on the already contextualized rows. -/
theorem preserves (flip : I ≃ I) (z : I → ℝ) :
    moment (fun _ => 1) (z ∘ flip) = moment (fun _ => 1) z := by
  simp only [moment, Function.comp_apply, one_mul]
  rw [Equiv.sum_comp flip z]

/-- Reindexing a signed statistic by any permutation exchanging its two sides.
    A fixed point of the permutation can only have weight zero. -/
theorem exchanges (flip : I ≃ I) (s z : I → ℝ) (h : ∀ i, s (flip i) = -s i) :
    moment s (z ∘ flip) = -moment s z := by
  unfold moment
  rw [← neg_div]
  congr 1
  rw [← Equiv.sum_comp flip (fun i => s i * z i), ← sum_neg_distrib]
  exact sum_congr rfl (fun i _ => by simp [h])

omit [Fintype I] in
theorem middle (flip : I ≃ I) (s : I → ℝ) (h : ∀ i, s (flip i) = -s i)
    (i : I) (fixed : flip i = i) : s i = 0 := by
  have a := h i
  rw [fixed] at a
  linarith

theorem halves (s z : I → ℝ) :
    moment (fun i => 1 + s i) z = moment (fun _ => 1) z + moment s z ∧
    moment (fun i => 1 - s i) z = moment (fun _ => 1) z - moment s z := by
  simp only [moment, add_mul, sub_mul, sum_add_distrib, sum_sub_distrib, add_div, sub_div,
    and_self]

end Read

namespace Law
variable {I : Type} [Fintype I]

/-- Weight for marginalizing both orientations, divided by two. -/
def adjust (r : ℝ) := (r + r⁻¹) / 2

theorem fee {s : ℝ} (hs : 0 < s) :
    adjust s - 1 = (s - 1)^2 / (2 * s) := by
  unfold adjust
  field_simp
  ring

theorem cost {s : ℝ} (hs : 0 < s) : 1 ≤ adjust s := by
  apply sub_nonneg.mp
  rw [fee hs]
  exact div_nonneg (sq_nonneg _) (mul_pos (by norm_num) hs).le

theorem strictly {s : ℝ} (hs : 0 < s) (ne : s ≠ 1) : 1 < adjust s := by
  apply sub_pos.mp
  rw [fee hs]
  exact div_pos (sq_pos_of_ne_zero (sub_ne_zero.mpr ne)) (mul_pos (by norm_num) hs)

def mass (w : I → ℝ) := ∑ i, w i

def tilted (w r : I → ℝ) := ∑ i, w i * adjust (r i)

def positive (w r : I → ℝ) (i : I) := w i * r i / (2 * tilted w r)
def negative (w r : I → ℝ) (i : I) := w i * (r i)⁻¹ / (2 * tilted w r)
def marginal (w r : I → ℝ) (i : I) := positive w r i + negative w r i
def ordinary (w : I → ℝ) (i : I) := w i / mass w

theorem extra (w r : I → ℝ) (hr : ∀ i, 0 < r i) :
    tilted w r - mass w = ∑ i, w i * ((r i - 1)^2 / (2 * r i)) := by
  unfold tilted mass
  rw [← sum_sub_distrib]
  exact sum_congr rfl (fun i _ => by rw [← fee (hr i)]; ring)

theorem larger (w r : I → ℝ) (hw : ∀ i, 0 < w i) (hr : ∀ i, 0 < r i) :
    mass w ≤ tilted w r := by
  apply sum_le_sum
  intro i _
  exact le_mul_of_one_le_right (hw i).le (cost (hr i))

theorem no_free_detail (w r : I → ℝ) (hw : ∀ i, 0 < w i)
    (hr : ∀ i, 0 < r i) (j : I) (hne : r j ≠ 1) : mass w < tilted w r := by
  apply sum_lt_sum (fun i _ => le_mul_of_one_le_right (hw i).le (cost (hr i)))
  exact ⟨j, mem_univ j, lt_mul_of_one_lt_right (hw j) (strictly (hr j) hne)⟩

theorem content (w r : I → ℝ) (i : I) :
    marginal w r i = w i * adjust (r i) / tilted w r := by
  unfold marginal positive negative adjust
  rw [← add_div, ← mul_add, ← mul_div_assoc]
  simp only [div_div_eq_mul_div, div_eq_mul_inv, mul_inv_rev]
  ring

theorem positive_mass (w : I → ℝ) (hw : ∀ i, 0 < w i) (j : I) :
    0 < mass w := sum_pos (fun i _ => hw i) ⟨j, mem_univ j⟩

theorem normalized (w r : I → ℝ) (hw : ∀ i, 0 < w i) (hr : ∀ i, 0 < r i)
    (j : I) : ∑ i, marginal w r i = 1 := by
  simp only [content, ← sum_div]
  exact div_self (ne_of_gt (lt_of_lt_of_le (positive_mass w hw j) (larger w r hw hr)))

/-- A correct joint score must pay the order cost on every alternative. -/
theorem joint_gain (w r : I → ℝ) (hw : ∀ i, 0 < w i) (hr : ∀ i, 0 < r i) (j : I) :
    ordinary w j / 2 < positive w r j ↔ tilted w r / mass w < r j := by
  have a := positive_mass w hw j
  have b := lt_of_lt_of_le a (larger w r hw hr)
  unfold ordinary positive
  rw [div_div, div_lt_div_iff (mul_pos a (by norm_num)) (mul_pos (by norm_num) b), div_lt_iff a]
  rw [show w j * (2 * tilted w r) = 2 * w j * tilted w r by ring,
      show w j * r j * (mass w * 2) = 2 * w j * (r j * mass w) by ring]
  exact mul_lt_mul_iff_of_pos_left (mul_pos (by norm_num) (hw j))

/-- The equivalent test for translation identity marginalizes orientation first. -/
theorem identity_gain (w r : I → ℝ) (hw : ∀ i, 0 < w i) (hr : ∀ i, 0 < r i) (j : I) :
    ordinary w j < marginal w r j ↔ tilted w r / mass w < adjust (r j) := by
  have a := positive_mass w hw j
  have b := lt_of_lt_of_le a (larger w r hw hr)
  rw [content, ordinary, div_lt_div_iff a b, div_lt_iff a, mul_assoc]
  exact mul_lt_mul_iff_of_pos_left (hw j)

/-- Identity is invariant on every candidate exactly when the average
    orientation factors agree. Equal sign biases are a special case. -/
theorem unchanged (w r : I → ℝ) (hw : ∀ i, 0 < w i) (hr : ∀ i, 0 < r i) :
    (∀ j, marginal w r j = ordinary w j) ↔
    ∀ j, adjust (r j) = tilted w r / mass w := by
  apply forall_congr'
  intro j
  have a := positive_mass w hw j
  have b := lt_of_lt_of_le a (larger w r hw hr)
  rw [content, ordinary, div_eq_div_iff b.ne' a.ne', eq_div_iff a.ne', mul_assoc]
  exact mul_right_inj' (hw j).ne'

theorem uniform (w : I → ℝ) (hw : ∀ i, 0 < w i) (s : ℝ) (hs : 0 < s) :
    ∀ j, marginal w (fun _ => s) j = ordinary w j := by
  rw [unchanged w _ hw (fun _ => hs)]
  intro j
  have a := positive_mass w hw j
  rw [eq_div_iff a.ne', mul_comm]
  exact sum_mul univ w _

/-- An orientation bonus can improve every directed label while failing
    entirely to improve translation identity. -/
theorem signal_only (w : I → ℝ) (hw : ∀ i, 0 < w i) (j : I) :
    ordinary w j / 2 < positive w (fun _ => 2) j ∧
    marginal w (fun _ => 2) j = ordinary w j := by
  have hu := uniform w hw 2 (by norm_num)
  have h := (unchanged w (fun _ => 2) hw (fun _ => by norm_num)).mp hu j
  refine ⟨?_, hu j⟩
  rw [joint_gain w _ hw (fun _ => by norm_num), ← h]
  norm_num [adjust]

/-- Under a fair unknown orientation, expected log success cannot benefit
    from signed scores. The product compares the two equiprobable outcomes. -/
theorem unknown_order (w r : I → ℝ) (hw : ∀ i, 0 < w i) (hr : ∀ i, 0 < r i)
    (j : I) : positive w r j * negative w r j ≤ (ordinary w j / 2)^2 := by
  have a := positive_mass w hw j
  have b := larger w r hw hr
  have g : 0 < 2 * mass w := mul_pos (by norm_num) a
  unfold positive negative ordinary
  rw [div_mul_div_comm, show w j * r j * (w j * (r j)⁻¹) = w j * w j by
    rw [mul_mul_mul_comm, mul_inv_cancel₀ (hr j).ne', mul_one]]
  rw [div_div, mul_comm (mass w) 2, sq, div_mul_div_comm]
  have e := mul_le_mul_of_nonneg_left b (show (0:ℝ) ≤ 2 by norm_num)
  exact div_le_div_of_nonneg_left (mul_self_nonneg _) (mul_pos g g)
    (mul_self_le_mul_self g.le e)

end Law
end EquiSymbol.TranslatedOrder
