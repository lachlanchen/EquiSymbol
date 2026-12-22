import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Data.Real.Basic
import Mathlib.Data.Fintype.Card
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp

/-!
For a fixed opened page, missing captions have one common reply. Compare
selecting the best reply with selecting the best single caption. Scores
are arbitrary nonnegative finite masses. The probability bound applies to
a specified distribution of requests, not to arbitrary uncalibrated logits.
-/

noncomputable section
open scoped Classical
open Finset

namespace EquiSymbol.UnavailableForms

variable {I : Type} [Fintype I]

def render (missing : Finset I) (i : I) : Option I :=
  if i ∈ missing then none else some i

def value (p : I → ℝ) (missing : Finset I) (a : Option I) : ℝ :=
  ∑ i, if render missing i = a then p i else 0

def veto (best : I) (x y : ℝ) : Option I :=
  if y < x then some best else none

theorem missing_mass (p : I → ℝ) (M : Finset I) :
    value p M none = ∑ i ∈ M, p i := by
  simp only [value, render]
  have e : ∀ i, (if (if i ∈ M then none else some i) = (none : Option I) then p i else 0) =
      (if i ∈ M then p i else 0) := by
    intro i
    by_cases h : i ∈ M <;> simp [h]
  simp_rw [e]
  rw [← sum_filter]
  simp

theorem picture_mass (p : I → ℝ) (M : Finset I) (b : I) :
    value p M (some b) = if b ∈ M then 0 else p b := by
  unfold value
  rw [sum_eq_single b]
  · by_cases h : b ∈ M <;> simp [render, h]
  · intro i _ hi
    by_cases h : i ∈ M <;> simp [render, h, hi]
  · simp

theorem no_pictures (p : I → ℝ) (h : ∀ i, 0 ≤ p i) (a : Option I) :
    value p univ a ≤ value p univ none := by
  cases a with
  | none => exact le_rfl
  | some b =>
    rw [picture_mass, missing_mass, if_pos (mem_univ _)]
    exact sum_nonneg (fun i _ => h i)

theorem veto_value (p : I → ℝ) (M : Finset I) (b : I) (hb : b ∉ M) (z : ℝ) :
    value p M (veto b (p b) z) = if z < p b then p b else ∑ i ∈ M, p i := by
  unfold veto
  split <;> simp [picture_mass, hb, missing_mass]

theorem pooled_value (p : I → ℝ) (M : Finset I) (b : I) (hb : b ∉ M) :
    value p M (veto b (p b) (∑ i ∈ M, p i)) = max (p b) (∑ i ∈ M, p i) := by
  rw [veto_value p M b hb]
  split
  · rename_i h
    exact (max_eq_left h.le).symm
  · rename_i h
    exact (max_eq_right (not_lt.mp h)).symm

theorem optimal (p : I → ℝ) (M : Finset I) (b : I) (hb : b ∉ M)
    (h : ∀ i, 0 ≤ p i) (best : ∀ i, i ∉ M → p i ≤ p b) (a : Option I) :
    value p M a ≤ value p M (veto b (p b) (∑ i ∈ M, p i)) := by
  rw [pooled_value _ _ _ hb]
  cases a with
  | none => rw [missing_mass]; exact le_max_right _ _
  | some i =>
    apply le_trans _ (le_max_left _ _)
    rw [picture_mass]
    split
    · exact h _
    · apply best; assumption

omit [Fintype I] in
theorem no_added_attribution (p : I → ℝ) (M : Finset I) (b r : I)
    (hr : r ∈ M) (h : ∀ i, 0 ≤ p i)
    (kept : veto b (p b) (∑ i ∈ M, p i) = some b) :
    veto b (p b) (p r) = some b := by
  have e := single_le_sum (fun i (_ : i ∈ M) => h i) hr
  have e' : ∑ i ∈ M, p i < p b := by simpa [veto] using kept
  exact if_pos (e.trans_lt e')

def credit (x y z : ℝ) : ℝ := if z < x then x else y

theorem gap_bound (x y z k : ℝ)
    (hk : 1 ≤ k) (ht : x + y ≤ 1) (hz : z ≤ y) (hy : y ≤ k * z) :
    max x y - credit x y z ≤ (k-1) / (k+1) := by
  have hkp : 0 < k+1 := by linarith
  apply (le_div_iff₀ hkp).mpr
  unfold credit
  by_cases h : z < x
  · rw [if_pos h]
    rcases le_total y x with h₁|h₁
    · rw [max_eq_left h₁, sub_self, zero_mul]
      linarith
    · rw [max_eq_right h₁]
      have ha := mul_nonneg (sub_nonneg.mpr hk) (sub_nonneg.mpr ht)
      have hb := mul_le_mul_of_nonneg_left h.le (by linarith : (0:ℝ) ≤ k)
      nlinarith
  · rw [if_neg h, max_eq_right ((not_lt.mp h).trans hz), sub_self, zero_mul]
    linarith

theorem regret (p : I → ℝ) (M : Finset I) (b r : I)
    (hb : b ∉ M) (hr : r ∈ M) (h : ∀ i, 0 ≤ p i)
    (hz : ∀ i ∈ M, p i ≤ p r) (hn : ∑ i, p i = 1) :
    value p M (veto b (p b) (∑ i ∈ M, p i)) - value p M (veto b (p b) (p r))
        ≤ ((M.card : ℝ)-1) / (M.card + 1 : ℝ) := by
  rw [pooled_value _ _ _ hb, veto_value _ _ _ hb]
  apply gap_bound
  · exact_mod_cast (show 1 ≤ M.card from card_pos.mpr ⟨r,hr⟩)
  · rw [← sum_insert hb, ← hn]
    exact sum_le_sum_of_subset_of_nonneg (subset_univ _) (fun i _ _ => h i)
  · exact single_le_sum (fun i _ => h i) hr
  · simpa using (sum_le_sum hz : (∑ i ∈ M, p i) ≤ ∑ _i ∈ M, p r)

-- One present caption of mass x and k absent captions of mass z.
-- The present caption is the unique most probable caption.
theorem sharp (k ε : ℝ) (hk : 1 ≤ k) (he : 0 < ε) :
    ∃ x z : ℝ, 0 < z ∧ z < x ∧ x + k*z = 1 ∧
      (k-1)/(k+1) - ε < max x (k*z) - credit x (k*z) z := by
  let d := min (1/2 : ℝ) (ε/4)
  have hd : 0 < d := lt_min (by linarith) (by linarith)
  have hu : d ≤ (1/2 : ℝ) := min_le_left _ _
  have hl : d ≤ ε/4 := min_le_right _ _
  have hp : 0 < k+1 := by linarith
  let z := (1 - d)/(k+1)
  have hz : 0 < z := div_pos (by linarith) hp
  have eq : z*(k+1) = 1-d := div_mul_cancel₀ _ hp.ne'
  refine ⟨z+d,z,hz,by linarith,by nlinarith,?_⟩
  rw [credit, if_pos (show z < z + d by linarith)]
  apply lt_of_lt_of_le _ (sub_le_sub_right (le_max_right (z+d) (k*z)) _)
  rw [sub_lt_iff_lt_add]
  apply (mul_lt_mul_right hp).mp
  rw [div_mul_cancel₀ _ hp.ne']
  have small := mul_le_mul_of_nonneg_right hl (by linarith : 0 ≤ k)
  nlinarith

theorem step_bound (a b : Option I) (M : Finset I) (p q : I → ℝ) :
    value p M a - value p M b ≤ value q M a - value q M b + ∑ i, |p i - q i| := by
  unfold value
  rw [← sum_sub_distrib, ← sum_sub_distrib, ← sum_add_distrib]
  apply sum_le_sum
  intro i _
  have x := le_abs_self (p i - q i)
  have y := neg_le_abs (p i - q i)
  by_cases ha : render M i = a
  · rw [if_pos ha, if_pos ha]
    by_cases hb : render M i = b
    · rw [if_pos hb, if_pos hb]
      linarith
    · rw [if_neg hb, if_neg hb]
      linarith
  · rw [if_neg ha, if_neg ha]
    by_cases hb : render M i = b
    · rw [if_pos hb, if_pos hb]
      linarith
    · rw [if_neg hb, if_neg hb]
      linarith

theorem misspecified (p q : I → ℝ) (M : Finset I) (b : I) (hb : b ∉ M)
    (h : ∀ i, 0 ≤ q i) (best : ∀ i, i ∉ M → q i ≤ q b) (a : Option I) :
    value p M a - value p M (veto b (q b) (∑ i ∈ M, q i)) ≤ ∑ i, |p i - q i| := by
  have e := optimal q M b hb h best a
  linarith [step_bound a (veto b (q b) (∑ i ∈ M, q i)) M p q]

end EquiSymbol.UnavailableForms
