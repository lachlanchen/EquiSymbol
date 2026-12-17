import Mathlib.Algebra.BigOperators.Ring
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
# A null decision in a field of visible intervals

Use positive weights such as exp(score). The unnormalized weight of a missing
answer is the number of legal sites. The common denominator is positive.
A positive class may be a set of equivalent quotations. Bayes utility below
assumes a partition of possible outcomes and one unit of credit per class.
This assumption does not identify semantic equivalence from training labels.
-/

namespace EquiSymbol.Evidence
open Finset
noncomputable section

variable {I : Type*} [Fintype I] [Nonempty I]

def absent (w : I → ℝ) : ℝ :=
  (Fintype.card I : ℝ) / (Fintype.card I + ∑ i, w i)

def mass (w : I → ℝ) (s : Finset I) : ℝ :=
  (∑ i ∈ s, w i) / (Fintype.card I + ∑ i, w i)

def conditional (w : I → ℝ) (s : Finset I) : ℝ :=
  (∑ i ∈ s, w i) / ∑ i, w i

variable (w : I → ℝ) (hw : ∀ i, 0 < w i)

include hw in
lemma total_pos : 0 < ∑ i, w i :=
  sum_pos (fun i _ => hw i) univ_nonempty

include hw in
lemma denom_pos : 0 < (Fintype.card I : ℝ) + ∑ i, w i := by
  exact add_pos_of_nonneg_of_pos (Nat.cast_nonneg _) (total_pos w hw)

include hw in
theorem normalized : absent w + mass w univ = 1 := by
  unfold absent mass
  rw [← add_div, div_self (denom_pos w hw).ne']

include hw in
theorem positive_loss_factors (s : Finset I) :
    mass w s = (1 - absent w) * conditional w s := by
  rw [sub_eq_iff_eq_add.mpr ((add_comm (mass w univ) _).trans (normalized w hw)).symm]
  unfold mass conditional
  have hn := (total_pos w hw).ne'
  rw [div_mul_div_comm, mul_comm (∑ i, w i), mul_div_mul_right _ _ hn]

omit [Nonempty I] in
/-- The answer-only loss cannot identify a common offset in the scores. -/
theorem common_shift (s : Finset I) {a : ℝ} (ha : 0 < a) :
    conditional (fun i => a * w i) s = conditional w s := by
  unfold conditional
  rw [← mul_sum, ← mul_sum, mul_div_mul_left _ _ ha.ne']

include hw in
/-- The same offset changes the answerability signal strictly. -/
theorem shift_visible {a b : ℝ} (ha : 0 < a) (hab : a < b) :
    absent (fun i => b * w i) < absent (fun i => a * w i) := by
  unfold absent
  rw [← mul_sum, ← mul_sum]
  have hn : 0 < (Fintype.card I : ℝ) := by exact_mod_cast Fintype.card_pos
  exact div_lt_div_of_pos_left hn (add_pos hn (mul_pos ha (total_pos w hw)))
    (add_lt_add_left (mul_lt_mul_of_pos_right hab (total_pos w hw)) _)

include hw in
/-- A balanced metric compares weighted credit for the chosen quotation
with weighted credit for refusal. It need not compare total presence. -/
theorem quote_iff (s : Finset I) {hit miss : ℝ} :
    miss * absent w ≤ hit * mass w s ↔
    miss * Fintype.card I ≤ hit * ∑ i ∈ s, w i := by
  unfold absent mass
  rw [← mul_div_assoc, ← mul_div_assoc, div_le_div_right (denom_pos w hw)]

include hw in
theorem best_group {J : Type*} (classes : J → Finset I) (j : J)
    (best : ∀ k, ∑ i ∈ classes k, w i ≤ ∑ i ∈ classes j, w i)
    {hit miss : ℝ} (hh : 0 < hit) :
    (∃ k, miss * absent w ≤ hit * mass w (classes k)) ↔
      miss * Fintype.card I ≤ hit * ∑ i ∈ classes j, w i := by
  constructor
  · rintro ⟨k, hk⟩
    exact ((quote_iff w hw (hit:=hit) (miss:=miss) _).mp hk).trans (mul_le_mul_of_nonneg_left (best k) hh.le)
  · intro h
    exact ⟨j, (quote_iff w hw (hit:=hit) (miss:=miss) _).mpr h⟩

omit [Nonempty I] in
/-- The number of legal sites cancels if a tessellation duplicates
every interval m times. This covers literal duplicates only. -/
theorem replicate {D : Type*} [Fintype D] [Nonempty D] :
    absent (fun p : D × I => w p.2) = absent w := by
  unfold absent
  rw [Fintype.card_prod, Nat.cast_mul, Fintype.sum_prod_type]
  change _ / (_ + ∑ _ : D, ∑ i, w i) = _
  rw [sum_const, card_univ,
    nsmul_eq_mul, ← mul_add, mul_div_mul_left]
  exact_mod_cast Fintype.card_ne_zero

/-- Covers the inclusive threshold used by the serving policy. The
strict separation is necessary for a correct mixed-passage pair. -/
theorem mixed_iff (pos neg : ℝ) :
    (∃ t : ℝ, t ≤ pos ∧ ¬ t ≤ neg) ↔ neg < pos := by
  constructor
  · rintro ⟨_, h, g⟩
    exact lt_of_lt_of_le (lt_of_not_ge g) h
  · intro h
    exact ⟨pos, le_rfl, not_le_of_lt h⟩

end
end EquiSymbol.Evidence
