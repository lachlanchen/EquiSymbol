import Mathlib.Data.Real.Basic
import Mathlib.Algebra.Order.Field.Basic
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
A paired output is a digit referring to a visible row or the original ink.
All other actions, including both stops and digits without a row, stand alone.
Each result compares two normalizations at the *same* state.  No assertion
of a common state after the models have emitted different marks is needed.
-/

noncomputable section
namespace EquiSymbol.InlineMarks

open Finset

/-- g is the picture fraction, i.e. the sigmoid of the switch logit. -/
def typed (g p : ℝ) : ℝ := (1 - g) * p
def image (g p : ℝ) : ℝ := g * p

/-- Proportion a of the original probability belongs to eligible digits. -/
def z (g a : ℝ) : ℝ := (1 - g) * (1 - a) + a

theorem siblings (g p : ℝ) : typed g p + image g p = p := by
  unfold typed image
  ring

/-- The split is the only way to keep both the total and the local odds. -/
theorem forced (g p x y : ℝ) (total : x + y = p)
    (odds : (1 - g) * y = g * x) : x = typed g p ∧ y = image g p := by
  subst p
  unfold typed image
  constructor <;> linarith

theorem split_total {D R : Type} (d : Finset D) (r : Finset R)
    (p : D → ℝ) (q : R → ℝ) (g : ℝ)
    (tot : ∑ i ∈ d, p i + ∑ j ∈ r, q j = 1) :
    ∑ i ∈ d, (typed g (p i) + image g (p i)) + ∑ j ∈ r, q j = 1 := by
  simpa only [siblings] using tot

theorem z_range (g a : ℝ) (g0 : 0 < g) (g1 : g < 1)
    (a0 : 0 < a) (a1 : a < 1) : 0 < 1 - g ∧ 1 - g < z g a ∧ z g a < 1 := by
  unfold z
  refine ⟨sub_pos.mpr g1, ?_, ?_⟩
  · linarith [mul_pos g0 a0]
  · linarith [mul_pos g0 (sub_pos.mpr a1)]

/-- Multiply every raw Flat weight by 1-g to compare the two systems.
    This equation verifies the resulting partition sum, including stop. -/
theorem flat_partition {D R : Type} (d : Finset D) (r : Finset R)
    (p : D → ℝ) (q : R → ℝ) (g : ℝ)
    (tot : ∑ i ∈ d, p i + ∑ j ∈ r, q j = 1) :
    (∑ i ∈ d, (typed g (p i) + image g (p i))) +
      ∑ j ∈ r, (1 - g) * q j = z g (∑ i ∈ d, p i) := by
  simp only [siblings, ← Finset.mul_sum]
  have hr : ∑ j ∈ r, q j = 1 - ∑ i ∈ d, p i := by linarith
  rw [hr]
  unfold z
  ring

theorem unscaled (g p : ℝ) (h : g < 1) :
    typed g p / (1 - g) = p ∧ image g p / (1 - g) = g / (1 - g) * p := by
  unfold typed image
  constructor
  · exact mul_div_cancel_left₀ p (ne_of_gt (sub_pos.mpr h))
  · ring

/-- Only two sufficient statistics govern normalization. -/
def flat (g a x : ℝ) (paired : Bool) : ℝ :=
  (if paired then x else (1 - g) * x) / z g a

theorem flat_normalized (g a : ℝ) (hz : 0 < z g a) :
    flat g a a true + flat g a (1 - a) false = 1 := by
  simp only [flat, Bool.false_eq_true, ↓reduceIte, ← add_div]
  rw [add_comm, ← show z g a = _ from rfl]
  exact div_self (ne_of_gt hz)

/-- Stop is in the unpaired part. Its exact probability strictly decreases. -/
theorem unpaired_lower (g a x : ℝ) (g0 : 0 < g) (g1 : g < 1)
    (a0 : 0 < a) (a1 : a < 1) (hx : 0 < x) :
    flat g a x false < x := by
  obtain ⟨hp,h,_⟩ := z_range g a g0 g1 a0 a1
  apply (div_lt_iff (hp.trans h)).mpr
  rw [mul_comm x]
  exact mul_lt_mul_of_pos_right h hx

theorem paired_higher (g a x : ℝ) (g0 : 0 < g) (g1 : g < 1)
    (a0 : 0 < a) (a1 : a < 1) (hx : 0 < x) :
    x < flat g a x true := by
  obtain ⟨hp,h,lt⟩ := z_range g a g0 g1 a0 a1
  apply (lt_div_iff (hp.trans h)).mpr
  exact mul_lt_of_lt_one_right hx lt

/-- The paired group gains exactly what the unpaired group loses. -/
theorem mass_moved (g a : ℝ) (hz : 0 < z g a) :
    flat g a a true - a = g * a * (1 - a) / z g a ∧
    (1 - a) - flat g a (1 - a) false = g * a * (1 - a) / z g a := by
  have first : flat g a a true - a = g * a * (1 - a) / z g a := by
    change a / z g a - a = _
    field_simp [ne_of_gt hz]
    unfold z
    ring
  exact ⟨first, by linarith [flat_normalized g a hz]⟩

/-- The signed shift changes the two group probabilities by this exact L1 amount. -/
theorem absolute_change (g a : ℝ) (g0 : 0 < g) (g1 : g < 1)
    (a0 : 0 < a) (a1 : a < 1) :
    |flat g a a true - a| + |flat g a (1 - a) false - (1 - a)| =
      2 * (g * a * (1 - a) / z g a) := by
  obtain ⟨hp,h,_⟩ := z_range g a g0 g1 a0 a1
  obtain ⟨u,v⟩ := mass_moved g a (hp.trans h)
  rw [abs_of_pos (sub_pos.mpr (paired_higher g a a g0 g1 a0 a1 a0)),
      abs_of_neg (sub_neg.mpr (unpaired_lower g a (1 - a) g0 g1 a0 a1 (sub_pos.mpr a1)))]
  linarith

/-- When an ordinary word wins under Split, the cross-group ratio alone
    determines whether the decision changes. No second vocabulary scan. -/
theorem flips (g a r p : ℝ) (h : 0 < z g a) :
    flat g a r false < flat g a p true ↔ (1 - g) * r < p :=
  div_lt_div_right h

theorem monotone_group (g a x y : ℝ) (k : Bool) (h : 0 < z g a) (hg : g < 1) :
    flat g a x k < flat g a y k ↔ x < y := by
  unfold flat
  rw [div_lt_div_right h]
  cases k
  · exact mul_lt_mul_left (sub_pos.mpr hg)
  · exact Iff.rfl

/-- If Split already prefers a digit or a picture to any other event, Flat
    cannot reverse its strict preference. Both systems include stop. -/
theorem preserves_paired (g a x y : ℝ) (k : Bool) (hz : 0 < z g a)
    (hg : 0 ≤ g) (hg1 : g < 1) (x0 : 0 ≤ x) (lt : x < y) :
    flat g a x k < flat g a y true := by
  cases k
  · apply (flips g a x y hz).mpr
    linarith [mul_nonneg hg x0]
  · exact (monotone_group g a x y true hz hg1).mpr lt

/-- Exact ratio for a complete teacher-clamped trace, including stop.
    The input x is its Split probability per decision. It can depend on the
    entire earlier visual history. The cross-multiplied form admits zeros. -/
theorem trace_ratio {A : Type} (terms : Finset A) (g a x : A → ℝ) (k : A → Bool)
    (hz : ∀ i ∈ terms, 0 < z (g i) (a i)) :
    (∏ i ∈ terms, flat (g i) (a i) (x i) (k i)) * (∏ i ∈ terms, z (g i) (a i)) =
    (∏ i ∈ terms, x i) * (∏ i ∈ terms, if k i then 1 else (1 - g i)) := by
  rw [← Finset.prod_mul_distrib, ← Finset.prod_mul_distrib]
  apply Finset.prod_congr rfl
  intro i hi
  unfold flat
  rw [div_mul_cancel₀ _ (ne_of_gt (hz i hi))]
  cases k i <;> simp [mul_comm]

end EquiSymbol.InlineMarks
