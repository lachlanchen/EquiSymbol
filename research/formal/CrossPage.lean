import Mathlib.Data.Real.Basic
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum

/-!
Loss of an independent within-page proposal followed by comparison.
A sample space may have multiple correct pages for the same utterance.
The objective in deployment is the probability that the returned interval
is correct. These results do not assume independence, disjoint successes or
calibrated logistic outputs. Calibration is an explicit extra hypothesis.
-/

noncomputable section
namespace EquiSymbol.CrossPage
open Finset
variable {I S A : Type*}

def hit (B : Finset A) (w : A → ℝ) (y : I → A → ℝ) (i : I) :=
  ∑ a ∈ B, w a * y i a

def earned (P : Finset I) (B : Finset A) (w : A → ℝ)
    (y : I → A → ℝ) (q : I → ℝ) :=
  ∑ a ∈ B, w a * ∑ i ∈ P, q i * y i a

/-- A decision that sees the bundle but not the unknown answer draws a
page independently of the remaining label uncertainty. -/
theorem disintegrate (P : Finset I) (B : Finset A) (w : A → ℝ)
    (y : I → A → ℝ) (q : I → ℝ) :
    earned P B w y q = ∑ i ∈ P, q i * hit B w y i := by
  unfold earned hit
  simp_rw [mul_sum]
  rw [sum_comm]
  refine sum_congr rfl (fun i _ => sum_congr rfl (fun a _ => ?_))
  ring

/-- The decision is by probability of a correct proposal, not page
membership alone. Even a randomized page selector cannot do better. -/
theorem best (P : Finset I) (B : Finset A) (w : A → ℝ) (y : I → A → ℝ)
    (q : I → ℝ) (j : I) (positive : ∀ i ∈ P, 0 ≤ q i)
    (unit : ∑ i ∈ P, q i = 1)
    (top : ∀ i ∈ P, hit B w y i ≤ hit B w y j) :
    earned P B w y q ≤ hit B w y j := by
  rw [disintegrate]
  calc
    _ ≤ ∑ i ∈ P, q i * hit B w y j :=
      sum_le_sum fun i hi => mul_le_mul_of_nonneg_left (top i hi) (positive i hi)
    _ = _ := by rw [← sum_mul, unit, one_mul]

/-- An explicit source for the gap between a selector and a clairvoyant
choice with access to the actual reference. -/
theorem oracle_gap (B : Finset A) (w : A → ℝ) (y : I → A → ℝ)
    (j : I) (available : A → ℝ) :
    (∑ a ∈ B, w a * available a) - hit B w y j =
      ∑ a ∈ B, w a * (available a - y j a) := by
  unfold hit
  simp_rw [mul_sub, sum_sub_distrib]

/-- Replacing the between-page score alone preserves every local tie. -/
theorem local_order (a b z : ℝ) :
    (a + z ≤ b + z ↔ a ≤ b) ∧ (a + z = b + z ↔ a = b) := by
  constructor <;> simp

/-- Composition of the two decisions. The resulting score could be
unnormalized. An additive correction is shared within each page. -/
theorem route (P : Finset I) (R : I → Finset S)
    (u : I → S → ℝ) (offset : I → ℝ) (localBest : I → S) (j : I)
    (bestOnPage : ∀ i ∈ P, ∀ k ∈ R i, u i k ≤ u i (localBest i))
    (highest : ∀ i ∈ P, u i (localBest i) + offset i ≤ u j (localBest j) + offset j) :
    ∀ i ∈ P, ∀ k ∈ R i, u i k + offset i ≤ u j (localBest j) + offset j := by
  intro i hi k hk
  exact le_trans (add_le_add (bestOnPage i hi k hk) (le_refl (offset i))) (highest i hi)

/-- Uniform probability error incurs twice that error at worst on the
selected proposal. The withholding threshold needs its own error check. -/
theorem estimated (p f : I → ℝ) (i j : I) (ε t : ℝ)
    (h₁ : p i - f i ≤ ε) (h₂ : f j - p j ≤ ε)
    (order : f i ≤ f j) (accept : t ≤ f j) :
    p i - p j ≤ 2*ε ∧ t - ε ≤ p j := by
  constructor <;> linarith

/-- Sharp square-loss certificate on a wrong winner. T is a nonempty
set of successful pages, x the selected (wrong) probability. If it beats
each of the successes by d, charge the miss to the squared prediction
errors for those pages plus the error at this one wrong page. -/
theorem wrong (T : Finset I) (p : I → ℝ) (x d : ℝ)
    (hx : x ≤ 1) (hd : 0 ≤ d) (gaps : ∀ i ∈ T, p i + d ≤ x) :
    (T.card : ℝ) * (1+d)^2 ≤ ((T.card : ℝ)+1) *
      (x^2 + ∑ i ∈ T, (p i - 1)^2) := by
  have h : (T.card : ℝ) * (x - (1+d))^2 ≤ ∑ i ∈ T, (p i - 1)^2 := by
    have lower : ∑ _i ∈ T, (x - (1+d))^2 ≤ ∑ i ∈ T, (p i - 1)^2 := by
      refine sum_le_sum ?_
      intro i hi
      have q := gaps i hi
      have pos := mul_nonneg (show 0 ≤ x - d - p i by linarith)
        (show 0 ≤ 2+d-x-p i by linarith)
      linarith
    simpa only [sum_const, nsmul_eq_mul] using lower
  calc
    _ ≤ ((T.card : ℝ)+1) * (x^2 + (T.card : ℝ)*(x - (1+d))^2) := by
      nlinarith only [sq_nonneg (((T.card : ℝ)+1)*x - (T.card : ℝ)*(1+d))]
    _ ≤ _ := mul_le_mul_of_nonneg_left (add_le_add (le_refl (x^2)) h) (by linarith)

/-- The bound is attained for tied predictions at m/(m+1). -/
theorem sharp (m x : ℝ) (tie : (m+1)*x=m) :
    m = (m+1)*(x^2 + m*(x-1)^2) := by
  have z : ((m+1)*x - m)^2 = 0 := by rw [tie]; norm_num
  linarith

theorem one_miss (p q d : ℝ) (gp : p+d ≤ q) (hd : 0 ≤ d) :
    (1+d)^2 ≤ 2*((p-1)^2 + q^2) := by
  have rel := mul_nonneg (show 0 ≤ q-p-d by linarith)
      (show 0 ≤ 2+q-p+d by linarith)
  nlinarith [sq_nonneg (p+q-1)]

/-- A confidence cut must keep equal-score blocks together. -/
theorem nested (P : Finset I) (p : I → ℝ) (a b : ℝ) (h : a ≤ b) :
    P.filter (fun i => b ≤ p i) ⊆ P.filter (fun i => a ≤ p i) := by
  intro i hi
  obtain ⟨hi,bi⟩ := mem_filter.mp hi
  exact mem_filter.mpr ⟨hi,le_trans h bi⟩

end EquiSymbol.CrossPage
