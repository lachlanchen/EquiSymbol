import Mathlib.Algebra.BigOperators.Ring
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! A sharp eventwise robustness guarantee for the intact-question posterior. -/
namespace EquiSymbol.QuestionQuarter

noncomputable def score (p q : ℝ) := p ^ 2 / (p + q)

lemma tangent {p q : ℝ} (a : ℝ) (hp : 0 < p) (hq : 0 ≤ q) :
    2*a*p - a^2*(p+q) ≤ score p q := by
  unfold score
  rw [le_div_iff₀ (by linarith : 0 < p+q)]
  nlinarith [sq_nonneg (p-a*(p+q))]

variable {I : Type}

lemma eventLower (s : Finset I) (p q : I → ℝ) (hp : ∀ i, 0 < p i)
    (hq : ∀ i, 0 ≤ q i) (bound : (∑ i ∈ s, q i) ≤ 1) :
    (∑ i ∈ s, p i)^2 ≤ (1 + ∑ i ∈ s, p i) * ∑ i ∈ s, score (p i) (q i) := by
  let b := ∑ i ∈ s, p i
  have h : 0 < 1 + b :=
    add_pos_of_pos_of_nonneg one_pos (Finset.sum_nonneg (fun i _ => (hp i).le))
  let a := b/(1+b)
  have e := Finset.sum_le_sum (s:=s) (fun i _ => tangent a (hp i) (hq i))
  rw [Finset.sum_sub_distrib, ← Finset.mul_sum, ← Finset.mul_sum,
    Finset.sum_add_distrib] at e
  have small : 2*a*b - a^2*(1+b) ≤ ∑ i ∈ s, score (p i) (q i) := by
    exact le_trans (sub_le_sub_left (mul_le_mul_of_nonneg_left (by linarith : b + (∑ i ∈ s, q i) ≤ 1+b)
      (sq_nonneg a)) _) e
  have eq : 2*a*b - a^2*(1+b) = b^2/(1+b) := by
    dsimp [a]
    field_simp
    ring
  rw [eq, div_le_iff₀ h, mul_comm] at small
  exact small

lemma normalize {b s t : ℝ} (hb' : b ≤ 1)
    (mass : 0 < s+t) (low : b^2 ≤ (1+b)*s) (high : t ≤ 1-b) :
    b^2 ≤ s/(s+t) := by
  rw [le_div_iff₀ mass]
  nlinarith [mul_le_mul_of_nonneg_left low (sub_nonneg.mpr hb'),
             mul_le_mul_of_nonneg_left high (sq_nonneg b)]

variable [Fintype I] [DecidableEq I]

theorem lower (s : Finset I) (p q : I → ℝ) (hp : ∀ i, 0 < p i)
    (hq : ∀ i, 0 ≤ q i) (ap : (∑ i, p i) = 1) (aq : (∑ i, q i) = 1)
    (positive : 0 < (∑ i, score (p i) (q i))) :
    (∑ i ∈ s, p i)^2 ≤ (∑ i ∈ s, score (p i) (q i))/(∑ i, score (p i) (q i)) := by
  have comp := Finset.sum_add_sum_compl s p
  rw [ap] at comp
  have compQ := Finset.sum_add_sum_compl s q
  rw [aq] at compQ
  have compZ := Finset.sum_add_sum_compl s (fun i => score (p i) (q i))
  have a : 0 ≤ ∑ i ∈ sᶜ, p i := Finset.sum_nonneg fun i _ => (hp i).le
  have b : 0 ≤ ∑ i ∈ sᶜ, q i := Finset.sum_nonneg fun i _ => hq i
  rw [← compZ] at positive ⊢
  apply normalize (by linarith) positive
  · exact eventLower s p q hp hq (by linarith)
  · have hi (i : I) (_ : i ∈ sᶜ) : score (p i) (q i) ≤ p i := by
      unfold score
      rw [div_le_iff₀ (add_pos_of_pos_of_nonneg (hp i) (hq i))]
      nlinarith [mul_nonneg (hp i).le (hq i)]
    exact le_trans (Finset.sum_le_sum hi) (by linarith)

theorem quarter (s : Finset I) (p q : I → ℝ) (hp : ∀ i, 0 < p i)
    (hq : ∀ i, 0 ≤ q i) (ap : (∑ i, p i) = 1) (aq : (∑ i, q i) = 1)
    (positive : 0 < (∑ i, score (p i) (q i))) :
    let z := ∑ i, score (p i) (q i)
    let u := (∑ i ∈ s, score (p i) (q i))/z
    let b := ∑ i ∈ s, p i
    b^2 ≤ u ∧ u ≤ 1 - (1-b)^2 ∧ |u-b| ≤ 1/4 := by
  intro z u b
  have lo : b^2 ≤ u := lower s p q hp hq ap aq positive
  have hi := lower (sᶜ) p q hp hq ap aq positive
  have comp := Finset.sum_add_sum_compl s p
  rw [ap] at comp
  have dz := Finset.sum_add_sum_compl s (fun i => score (p i) (q i))
  have eq : u + (∑ i ∈ sᶜ, score (p i) (q i))/z = 1 := by
    dsimp [u]
    rw [← add_div, dz]
    exact div_self positive.ne'
  have diff : (∑ i ∈ sᶜ, p i) = 1-b := by dsimp [b]; linarith
  rw [diff] at hi
  have h : u ≤ 1 - (1-b)^2 := by linarith
  refine ⟨lo, h, abs_le.mpr ⟨?_, ?_⟩⟩ <;> nlinarith [sq_nonneg (b-1/2)]

theorem tight :
    (1/2:ℝ) - score (1/2) 1/(score (1/2) 1 + score (1/2) 0) = 1/4 := by
  unfold score
  norm_num

end EquiSymbol.QuestionQuarter
