import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! Choosing a second image by the expected log of sampling density.
The sites can be any finite set. Rectangles are only a search restriction. -/
namespace EquiSymbol.ViewBudget

variable {I : Type} [Fintype I] [DecidableEq I]

noncomputable def boost (t : ℝ) (S : Finset I) : ℝ :=
  1 + t * (Fintype.card I : ℝ) / S.card

noncomputable def scale (t : ℝ) (I : Type) [Fintype I] : ℝ :=
  (Fintype.card I : ℝ) * (1+t)

noncomputable def proposal (t : ℝ) (S : Finset I) (i : I) : ℝ :=
  (if i ∈ S then boost t S else 1) / scale t I

noncomputable def gain (t : ℝ) (p : I → ℝ) (S : Finset I) : ℝ :=
  (∑ i ∈ S, p i) * Real.log (boost t S)

noncomputable def divergence (p q : I → ℝ) : ℝ :=
  ∑ i, p i * (Real.log (p i) - Real.log (q i))

variable [Nonempty I]

omit [DecidableEq I] in
theorem positive (t : ℝ) (ht : 0 < t) (S : Finset I) (hs : S.Nonempty) :
    1 < boost t S := by
  have hn : 0 < Fintype.card I := Fintype.card_pos
  have hk := Finset.card_pos.mpr hs
  unfold boost
  exact lt_add_of_pos_right _ (by positivity)

theorem valid (t : ℝ) (ht : 0 < t) (S : Finset I) (i : I) :
    0 < proposal t S i := by
  have hn : 0 < Fintype.card I := Fintype.card_pos
  unfold proposal scale boost
  split <;> positivity

theorem normalized (t : ℝ) (ht : 0 < t) (S : Finset I) (hs : S.Nonempty) :
    ∑ i, proposal t S i = 1 := by
  have hn : 0 < Fintype.card I := Fintype.card_pos
  have hk : (S.card : ℝ) ≠ 0 := by
    have := Finset.card_pos.mpr hs
    positivity
  have ee (i : I) : proposal t S i =
      (1 + (if i ∈ S then t * (Fintype.card I : ℝ) / S.card else 0)) / scale t I := by
    by_cases h : i ∈ S <;> simp [proposal, boost, h]
  simp_rw [ee]
  rw [← Finset.sum_div, Finset.sum_add_distrib, ← Finset.sum_filter]
  have filt : Finset.univ.filter (fun i : I => i ∈ S) = S := by ext; simp
  rw [filt, Finset.sum_const, Finset.sum_const, Finset.card_univ]
  simp only [nsmul_eq_mul, mul_one]
  have hd : scale t I ≠ 0 := by unfold scale; positivity
  rw [div_eq_iff hd, one_mul]
  unfold scale
  field_simp
  ring

theorem identity (t : ℝ) (ht : 0 < t) (p : I → ℝ)
    (hp : ∑ i, p i = 1) (S : Finset I) :
    divergence p (proposal t S) + gain t p S =
      (∑ i, p i * Real.log (p i)) + Real.log (scale t I) := by
  have hn : 0 < Fintype.card I := Fintype.card_pos
  have hd : scale t I ≠ 0 := by unfold scale; positivity
  have hb : boost t S ≠ 0 := by unfold boost; positivity
  have point (i : I) :
      p i * (Real.log (p i) - Real.log (proposal t S i)) =
      p i * Real.log (p i) + p i * Real.log (scale t I) -
      (if i ∈ S then p i * Real.log (boost t S) else 0) := by
    by_cases h : i ∈ S
    · simp only [proposal, if_pos h, Real.log_div hb hd]
      ring
    · simp only [proposal, if_neg h, Real.log_div one_ne_zero hd, Real.log_one]
      ring
  unfold divergence gain
  simp_rw [point]
  rw [Finset.sum_sub_distrib, Finset.sum_add_distrib, ← Finset.sum_filter]
  have filt : Finset.univ.filter (fun i : I => i ∈ S) = S := by ext; simp
  rw [filt, ← Finset.sum_mul, ← Finset.sum_mul, hp, one_mul, sub_add_cancel]

/-- No independence assumption on which positions carry evidence. -/
theorem compare (t : ℝ) (ht : 0 < t) (p : I → ℝ)
    (hp : ∑ i, p i = 1) (S T : Finset I) :
    gain t p T ≤ gain t p S ↔
      divergence p (proposal t S) ≤ divergence p (proposal t T) := by
  constructor <;> intro h <;> linarith [identity t ht p hp S, identity t ht p hp T]

omit [DecidableEq I] in
theorem fixed_area (t : ℝ) (ht : 0 < t) (p : I → ℝ)
    (S T : Finset I) (hs : S.Nonempty) (he : T.card = S.card) :
    gain t p T ≤ gain t p S ↔ ∑ i ∈ T, p i ≤ ∑ i ∈ S, p i := by
  have h : boost t T = boost t S := by rw [boost, boost, he]
  rw [gain, gain, h]
  exact mul_le_mul_right (Real.log_pos (positive t ht S hs))

/-- A constant log budget bounds the effect of both fixed-point roundings. -/
theorem product_error (p q a b δ η M : ℝ)
    (h : |p-q| ≤ δ) (e : |a-b| ≤ η) (u : |a| ≤ M) (v : |q| ≤ 1) :
    |p*a-q*b| ≤ δ*M+η := by
  have h1 := mul_le_mul h u (abs_nonneg _) (le_trans (abs_nonneg _) h)
  have h2 := mul_le_mul v e (abs_nonneg _) zero_le_one
  rw [← abs_mul] at h1 h2
  rw [show p*a-q*b = (p-q)*a+q*(a-b) by ring]
  exact (abs_add_le _ _).trans (add_le_add h1 (by simpa using h2))

theorem rounded_choice {A : Type} (u approx : A → ℝ) (e : ℝ)
    (h : ∀ j, |u j-approx j| ≤ e) (j : A) (best : ∀ k, approx k ≤ approx j) (k : A) :
    u k ≤ u j + 2*e := by
  linarith [(abs_le.mp (h j)).1, (abs_le.mp (h k)).2, best k]

omit [Nonempty I] [Fintype I] [DecidableEq I] in
/-- Errors in a whole rectangle are limited by the sum of site errors. -/
theorem mass_error (S : Finset I) (p q : I → ℝ) (ε : ℝ)
    (h : ∀ i, |p i - q i| ≤ ε) :
    |(∑ i ∈ S, p i) - ∑ i ∈ S, q i| ≤ (S.card : ℝ) * ε := by
  rw [← Finset.sum_sub_distrib]
  apply (Finset.abs_sum_le_sum_abs _ _).trans
  simpa only [Finset.sum_const, nsmul_eq_mul] using
    (Finset.sum_le_sum (s := S) (fun i _ => h i))

/-- A strict score gap certifies the same winning address. -/
theorem keep_choice {A : Type} (u approx : A → ℝ) (e : ℝ)
    (h : ∀ j, |u j-approx j| ≤ e) (j : A)
    (best : ∀ k, k ≠ j → approx k + 2*e < approx j) (k : A) (hk : k ≠ j) :
    u k < u j := by
  linarith [(abs_le.mp (h j)).1, (abs_le.mp (h k)).2, best k hk]

end EquiSymbol.ViewBudget
