import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
Admissible document families and reading conventions.

A question is fixed throughout the log-loss experiment. The document may be
replaced even conditionally on which convention the user meant. Nothing here
assumes actual documents are adversarial, or that log loss measures answer F1.
-/
namespace EquiSymbol.QuestionPolicy

open Real
noncomputable section

variable {P K : Type*}

def loss (p yes no : ℝ) : ℝ :=
  -(p * log yes + (1-p) * log (1-no))

theorem local_strict {p z : ℝ} (hp : 0 < p) (hl : p < 1)
    (hz : 0 < z) (hu : z < 1) (h : z ≠ p) :
    loss p p p < loss p z z := by
  have a := mul_lt_mul_of_pos_left
    (log_lt_sub_one_of_pos (div_pos hz hp) (fun e => h ((div_eq_one_iff_eq hp.ne').mp e))) hp
  have v := sub_pos.mpr hl
  have w := sub_pos.mpr hu
  have b := mul_le_mul_of_nonneg_left (log_le_sub_one_of_pos (div_pos w v)) v.le
  rw [mul_sub, mul_div_cancel₀ _ hp.ne', mul_one, log_div hz.ne' hp.ne'] at a
  rw [mul_sub, mul_div_cancel₀ _ v.ne', mul_one, log_div w.ne' v.ne'] at b
  unfold loss
  linarith

/-- Matching the constant convention risk for every possible document shift is
equivalent to ignoring the document and using the conditional frequency. -/
theorem robust_iff {p : ℝ} (hp : 0 < p) (hl : p < 1) (q : P → ℝ)
    (inside : ∀ i, 0 < q i ∧ q i < 1) :
    (∀ a b : P, loss p (q a) (q b) ≤ loss p p p) ↔ ∀ a, q a = p := by
  constructor
  · intro ok a
    by_contra h
    exact (local_strict hp hl (inside a).1 (inside a).2 h).not_le (ok a a)
  · intro agree a b
    rw [agree a,agree b]

/-- The minimum worst-case risk is attained, including the case of just one
available document. This uses the order definition and needs no compactness. -/
theorem minimax {p t : ℝ} (page : P) (hp : 0 < p) (hl : p < 1) :
    (∃ q : P → ℝ, (∀ a, 0 < q a ∧ q a < 1) ∧
      ∀ a b, loss p (q a) (q b) ≤ t) ↔ loss p p p ≤ t := by
  constructor
  · rintro ⟨q,hq,h⟩
    apply le_trans _ (h page page)
    by_cases fix : q page = p
    · rw [fix]
    exact (local_strict hp hl (hq page).1 (hq page).2 fix).le
  · exact fun bound => ⟨fun _ => p,fun _ => ⟨hp,hl⟩,fun _ _ => bound⟩

def credit (yes no : ℕ) (take : Bool) : ℕ := if take then yes else no

theorem per_symbol (yes no : ℕ) (take : Bool) :
    credit yes no take ≤ max yes no := by
  cases take
  · exact le_max_right _ _
  · exact le_max_left _ _

/-- Ties choose the retrieval path. One deterministic choice per question
fingerprint can match this many source labels, and no more. -/
theorem ceiling (keys : Finset K) (yes no : K → ℕ) :
    (∀ f : K → Bool, ∑ i ∈ keys, credit (yes i) (no i) (f i) ≤
        ∑ i ∈ keys, max (yes i) (no i)) ∧
    (∑ i ∈ keys, credit (yes i) (no i) (decide (no i < yes i))) =
        ∑ i ∈ keys, max (yes i) (no i) := by
  constructor
  · exact fun f => Finset.sum_le_sum fun i _ => per_symbol _ _ _
  · apply Finset.sum_congr rfl
    intro i _
    by_cases win : no i < yes i
    · simp [credit,win,max_eq_left win.le]
    · simp [credit,win,max_eq_right (le_of_not_gt win)]

/-- Scores based on the question alone commute with arbitrary, even adaptive,
document substitution up to a common restart. -/
theorem same_prefix (score : P → K → ℝ)
    (inv : ∀ p p' k, score p k = score p' k)
    (turns : Finset ℕ) (q : ℕ → K) (a b : ℕ → P) :
    (0 < ∑ i ∈ turns, score (a i) (q i)) ↔
       0 < ∑ i ∈ turns, score (b i) (q i) := by
  have h : (∑ i ∈ turns, score (a i) (q i)) =
         ∑ i ∈ turns, score (b i) (q i) :=
    Finset.sum_congr rfl fun i _ => inv _ _ _
  rw [h]

/-- A memorization bound on one question is not a bound on the history rule.
The identical final input can lead to both decisions. -/
theorem distinct_histories {cue earlier other : ℝ}
    (left : -cue < earlier) (right : other ≤ -cue) :
    (0 < earlier + cue) ∧ ¬ (0 < other + cue) := by
  constructor <;> linarith

end
end EquiSymbol.QuestionPolicy
