import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! A pathwise criterion for a writer with unrestricted actions. Each index is
one prescribed history, up to and including a chosen ending. The probabilities
in this file are evaluated on those histories only. The decoder is free to
continue on its own marks. Everything here is over the reals. -/
noncomputable section
open Finset
namespace EquiSymbol.CompletePath

variable {I : Type}

def excess (s : Finset I) (p : I → ℝ) := ∑ i ∈ s, (1 / p i - 1)
def meanInv (s : Finset I) (p : I → ℝ) :=
  (∑ i ∈ s, 1 / p i) / s.card

theorem accounting (s : Finset I) (p : I → ℝ) :
    excess s p = (∑ i ∈ s, 1 / p i) - s.card := by
  simp [excess, sum_sub_distrib]

theorem threshold (s : Finset I) (p : I → ℝ) (h : 0 < (s.card : ℝ)) :
    excess s p < 1 ↔ meanInv s p < 1 + 1 / (s.card : ℝ) := by
  rw [accounting, meanInv, div_lt_iff h, add_mul, div_mul_cancel₀ _ h.ne']
  constructor <;> intro hm <;> linarith

theorem oneSite (s : Finset I) (p : I → ℝ)
    (pos : ∀ i ∈ s, 0 < p i) (unit : ∀ i ∈ s, p i ≤ 1)
    {j : I} (hj : j ∈ s) : 1 / p j - 1 ≤ excess s p := by
  apply single_le_sum (f := fun i => 1 / p i - 1) _ hj
  intro i hi
  apply sub_nonneg.mpr
  rw [le_div_iff₀ (pos i hi), one_mul]
  exact unit i hi

theorem competitor (s : Finset I) (p : I → ℝ)
    (pos : ∀ i ∈ s, 0 < p i) (unit : ∀ i ∈ s, p i ≤ 1)
    (small : excess s p < 1) {j : I} (hj : j ∈ s)
    {q : ℝ} (rest : q + p j ≤ 1) : q < p j := by
  have z := lt_of_le_of_lt (oneSite s p pos unit hj) small
  have w : 1 / p j < 2 := by linarith
  have v := (div_lt_iff (pos j hj)).mp w
  linarith

theorem exposed (s : Finset I) (p : I → ℝ)
    (pos : ∀ i ∈ s, 0 < p i) (unit : ∀ i ∈ s, p i ≤ 1)
    (t : Finset I) (sub : t ⊆ s)
    (atRisk : ∀ i ∈ t, p i ≤ 1 / 2) :
    (t.card : ℝ) ≤ excess s p := by
  calc
    (t.card : ℝ) = ∑ _i ∈ t, (1 : ℝ) := by simp
    _ ≤ ∑ i ∈ t, (1 / p i - 1) := by
      apply sum_le_sum
      intro i hi
      have h : (2:ℝ) ≤ 1 / p i := by
        rw [le_div_iff₀ (pos i (sub hi))]
        linarith [atRisk i hi]
      linarith
    _ ≤ excess s p := by
      apply sum_le_sum_of_subset_of_nonneg sub
      intro i hi _
      apply sub_nonneg.mpr
      rw [le_div_iff₀ (pos i hi), one_mul]
      exact unit i hi

theorem robust (s : Finset I) (p p' : I → ℝ) (K : ℝ)
    (scale : ∀ i ∈ s, 1 / p' i - 1 ≤ K * (1 / p i - 1))
    (small : K * excess s p < 1) : excess s p' < 1 := by
  have h := sum_le_sum scale
  rw [← mul_sum] at h
  exact lt_of_le_of_lt h small

theorem freePath {A : Type} (target actual : ℕ → A) (n : ℕ) (p rival : ℕ → ℝ)
    (pos : ∀ i ∈ range n, 0 < p i) (unit : ∀ i ∈ range n, p i ≤ 1)
    (small : excess (range n) p < 1)
    (step : ∀ j < n, (∀ i < j, actual i = target i) →
      actual j ≠ target j → rival j + p j ≤ 1 ∧ p j ≤ rival j) :
    ∀ j < n, actual j = target j := by
  intro j
  induction j using Nat.strong_induction_on with
  | h j ih =>
    intro hj
    by_contra bad
    obtain ⟨competing, winning⟩ := step j hj
      (fun i hi => ih i hi (lt_trans hi hj)) bad
    exact (not_lt_of_ge winning)
      (competitor _ p pos unit small (mem_range.mpr hj) competing)

theorem weightSum (s : Finset I) (p : I → ℝ) (h : (∑ i ∈ s, 1 / p i) ≠ 0) :
    (∑ i ∈ s, (1 / p i) / (∑ j ∈ s, 1 / p j)) = 1 := by
  rw [← sum_div, div_self h]

theorem equalityDanger (q : ℝ) (h : q = 1 / 2) :
    1 / q - 1 = 1 ∧ 1 - q = q := by
  rw [h]
  constructor <;> ring

end EquiSymbol.CompletePath
