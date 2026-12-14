import Mathlib.Data.Real.Basic
import Mathlib.Order.Interval.Finset.Nat
import Mathlib.Algebra.BigOperators.Ring
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.Linarith

/-!
What can the model's first-token law tell us about an address?

An event here refers to one complete dictionary entry. A sequence crossing
two output tokens can have positive probability when its event here has none.
The following statements concern the separate, one-token measurement.
-/
namespace EquiSymbol.FirstToken

variable {K : Type}
open Finset

def weight (p : K → ℝ) (u : Finset K) : ℝ := ∑ i ∈ u, p i

theorem exact_le_prefix (p : K → ℝ) (nonneg : ∀ i, 0 ≤ p i)
    (exact pref : Finset K) (h : exact ⊆ pref) :
    weight p exact ≤ weight p pref :=
  sum_le_sum_of_subset_of_nonneg h (fun i _ _ => nonneg i)

variable [DecidableEq K]

/-- Prefix probabilities at different depths are nested, so adding them
double counts. A difference isolates the first divergent or finished token. -/
theorem stopped_mass (p : K → ℝ) (next pref : Finset K) (h : next ⊆ pref) :
    weight p (pref \ next) = weight p pref - weight p next := by
  exact eq_sub_of_add_eq (sum_sdiff h)

/-- A certificate for reducing a prefix event to two cumulative reads.
The catalogue permutation need not include controls. -/
theorem prefix_reads (p : ℕ → ℝ) (lo hi : ℕ) (h : lo ≤ hi) :
    weight p (Ico lo hi) =
      (∑ j ∈ range hi, p j) - (∑ j ∈ range lo, p j) := by
  have cover : Ico lo hi = range hi \ range lo := by
    ext k
    simp only [mem_Ico, mem_sdiff, mem_range, not_lt]
    exact and_comm
  rw [cover]
  exact stopped_mass p _ _ (range_mono h)

omit [DecidableEq K] in
theorem has_alias (p : K → ℝ) (nonneg : ∀ i, 0 ≤ p i)
    (u : Finset K) (j : K) (hj : j ∈ u) : p j ≤ weight p u := by
  simpa [weight] using exact_le_prefix p nonneg {j} u (singleton_subset_iff.mpr hj)

theorem alias_reversal (p : K → ℝ) (nonneg : ∀ i, 0 ≤ p i) (u : Finset K)
    (a b rival : K) (h : a ≠ b) (ha : a ∈ u) (hb : b ∈ u)
    (loss : p rival < p a + p b) :
    p rival < weight p u := by
  have g : ({a,b} : Finset K) ⊆ u := insert_subset ha (singleton_subset_iff.mpr hb)
  have e := exact_le_prefix p nonneg _ _ g
  simp [weight,h] at e
  exact lt_of_lt_of_le loss e

/-- A glyph spanning two dictionary entries gives one vote per byte.
A shift common to the states is carried to the image without rescaling. -/
theorem translate_bytes {K : Type} (s : Finset K) (count x : K → ℝ) (dx : ℝ)
    (alive : 0 < ∑ i ∈ s, count i) :
    (∑ i ∈ s, count i * (x i + dx)) / (∑ i ∈ s, count i) =
      (∑ i ∈ s, count i * x i) / (∑ i ∈ s, count i) + dx := by
  simp_rw [mul_add, sum_add_distrib, ← sum_mul]
  rw [add_div, mul_comm _ dx, mul_div_cancel_right₀ _ (ne_of_gt alive)]

variable {A T : Type}

/-- Within a single prompt, any deterministic function of one local event
row ties at addresses with identical keys. This includes quantized scores. -/
theorem repeated_suffix (key : A → T) (observe : T → ℝ) (i j : A) (h : key i = key j) :
    observe (key i) = observe (key j) :=
  congrArg observe h

theorem cannot_prefer_later (key : ℕ → T) (observe : T → ℝ)
    (i j : ℕ) (h : key i = key j) (earlier : i < j)
    (first : ∀ k, k < j → observe (key k) < observe (key j)) : False := by
  exact (ne_of_lt (first i earlier)) (repeated_suffix key observe i j h)

/-- Error in each cumulative read contributes separately to an event
probability. The absolute allowance cannot be read as a log guarantee. -/
theorem cumulative_error (L H l h ε : ℝ)
    (a : L - ε ≤ l) (b : l ≤ L + ε)
    (c : H - ε ≤ h) (d : h ≤ H + ε) :
    H - L - 2 * ε ≤ h - l ∧ h - l ≤ H - L + 2 * ε := by
  constructor <;> linarith

end EquiSymbol.FirstToken
