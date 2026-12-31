import Mathlib.Algebra.BigOperators.Intervals
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum

/-!
Choose one continuous quotation by its posterior mean F1 of ink positions.
Positions distinguish identical shapes at different addresses. The finite
index sets allow a bank of candidate lengths and a separate bank of starts.
An invalid combination may have any padding span and must receive zero mass.
-/

noncomputable section
open Finset
namespace EquiSymbol.InkOverlap

def gain (a b : Finset ℕ) : ℝ :=
  (∑ x ∈ a, if x ∈ b then (1 : ℝ) else 0) * (2 / (a.card + (b.card : ℝ)))

theorem count_common (a b : Finset ℕ) :
    (∑ x ∈ a, if x ∈ b then (1 : ℝ) else 0) = ((a ∩ b).card : ℝ) := by
  rw [← sum_filter]
  have he : a.filter (· ∈ b) = a ∩ b := by ext; simp
  simp [he]

theorem bounds (a b : Finset ℕ) : 0 ≤ gain a b ∧ gain a b ≤ 1 := by
  rw [gain, count_common, ← mul_div_assoc]
  have hl : ((a ∩ b).card : ℝ) ≤ a.card := by
    exact_mod_cast card_le_card inter_subset_left
  have hr : ((a ∩ b).card : ℝ) ≤ b.card := by
    exact_mod_cast card_le_card inter_subset_right
  have hn : 0 ≤ ((a ∩ b).card : ℝ) := Nat.cast_nonneg _
  have hd : 0 ≤ (a.card : ℝ) + b.card := by linarith
  refine ⟨div_nonneg (mul_nonneg hn (by norm_num)) hd, ?_⟩
  rcases hd.eq_or_lt with h | h
  · simp [← h]
  · rw [div_le_iff₀ h]
    linarith

variable {S H : Type} [Fintype S] [Fintype H]
variable (B : S → H → Finset ℕ) (p : S → H → ℝ) (d : H → ℕ)

def score (a : Finset ℕ) : ℝ := ∑ h, ∑ s, p s h * gain a (B s h)
def cover (h : H) (x : ℕ) : ℝ :=
  ∑ s, p s h * (if x ∈ B s h then (1 : ℝ) else 0)
def cell (k x : ℕ) : ℝ := ∑ h, cover B p h x * (2 / (k + (d h : ℝ)))

/-- The length-specific position marginals are sufficient. -/
theorem decompose (hlen : ∀ s h, p s h ≠ 0 → (B s h).card = d h)
    (a : Finset ℕ) :
    score B p a = ∑ x ∈ a, cell B p d a.card x := by
  unfold score cell
  rw [sum_comm (s := a)]
  refine sum_congr rfl fun h _ => ?_
  unfold cover
  simp_rw [sum_mul]
  rw [sum_comm (s := a)]
  refine sum_congr rfl fun s _ => ?_
  by_cases h0 : p s h = 0
  · simp [h0]
  · rw [gain, hlen s h h0, ← mul_assoc, mul_sum, sum_mul]

/-- Two prefix reads suffice for any interval of this output length. -/
theorem prefix_reads (hlen : ∀ s h, p s h ≠ 0 → (B s h).card = d h)
    {l r : ℕ} (hlr : l ≤ r) :
    score B p (Ico l r) =
      (∑ x ∈ range r, cell B p d (r-l) x) -
      ∑ x ∈ range l, cell B p d (r-l) x := by
  rw [decompose B p d hlen, Nat.card_Ico, sum_Ico_eq_sub _ hlr]

/-- Choosing an interval cannot lower posterior positional F1 relative
    to any other allowed action, including the interval of largest mass. -/
theorem dominates (hlen : ∀ s h, p s h ≠ 0 → (B s h).card = d h)
    (a b : Finset ℕ)
    (hle : (∑ x ∈ b, cell B p d b.card x) ≤ ∑ x ∈ a, cell B p d a.card x) :
    score B p b ≤ score B p a := by
  rwa [decompose B p d hlen, decompose B p d hlen]

/-- A checkable perturbation bound. The L1 radius is over the *joint*
    interval masses. The estimate applies simultaneously to every action. -/
theorem shift (q : S → H → ℝ) (a : Finset ℕ) :
    score B q a ≤ score B p a + ∑ h, ∑ s, |q s h - p s h| := by
  unfold score
  rw [← sum_add_distrib]
  refine sum_le_sum fun h _ => ?_
  rw [← sum_add_distrib]
  refine sum_le_sum fun s _ => ?_
  obtain ⟨hl, hr⟩ := bounds a (B s h)
  have hu := mul_le_mul_of_nonneg_right (le_abs_self (q s h - p s h)) hl
  have hv := mul_le_mul_of_nonneg_left hr (abs_nonneg (q s h - p s h))
  linarith

theorem preserve (q : S → H → ℝ) (a b : Finset ℕ)
    (gap : score B p b + 2 * (∑ h, ∑ s, |q s h - p s h|) < score B p a) :
    score B q b < score B q a := by
  have h := shift B q p a
  simp_rw [abs_sub_comm (p _ _) (q _ _)] at h
  linarith [shift B p q b]

/-- A strict gain can come from a contiguous interval with no posterior
    mass, here from two adjacent alternatives at probabilities 3/5 and 2/5. -/
theorem strict_gain :
    let u (a : Finset ℕ) := (3 : ℝ)/5 * gain a {0} + 2/5 * gain a {1}
    u {1} < u {0} ∧ u {0} < u {0,1} := by
  norm_num [gain, sum_insert]

end EquiSymbol.InkOverlap
