import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.Linarith

/-!
Quoting a pictured interval with a five-bit contribution from a language model.
No constraint on the alphabet or on the number of spellings of a picture.
-/

namespace EquiSymbol.StoppedChoice
open Real Finset
noncomputable section

variable {I : Type}

def bonus (p : ℝ) := log (1 + 31 * p)

theorem bonus_in_band {p : ℝ} (a : 0 ≤ p) (b : p ≤ 1) :
    0 ≤ bonus p ∧ bonus p ≤ log 32 := by
  unfold bonus
  constructor
  · exact log_nonneg (by linarith)
  · exact log_le_log (by linarith) (by linarith)

theorem same_reading {s t p : ℝ} :
    s + bonus p ≤ t + bonus p ↔ s ≤ t := by
  exact add_le_add_iff_right _

theorem sharp : bonus 1 - bonus 0 = log 32 := by
  unfold bonus
  norm_num

/-- Both truncated and full scores must respect the same band. -/
def MaxAt (f : I → ℝ) (i : I) := ∀ j, f j ≤ f i

def Band (v f : I → ℝ) := ∀ i, v i ≤ f i ∧ f i ≤ v i + log 32

theorem evidence_bound (v p : I → ℝ) (a : ∀ i, 0 ≤ p i) (b : ∀ i, p i ≤ 1) :
    Band v (fun i => v i + bonus (p i)) := by
  intro i
  have h := bonus_in_band (a i) (b i)
  dsimp
  constructor <;> linarith

theorem keep_winners {v f : I → ℝ} (h : Band v f) (anchor i : I) (w : MaxAt f i) :
    v anchor ≤ v i + log 32 :=
  le_trans (h anchor).1 (le_trans (w anchor) (h i).2)

theorem move_winner {v f g : I → ℝ} {anchor : I}
    (hf : Band v f) (hg : Band v g)
    (agree : ∀ k, v anchor ≤ v k + log 32 → f k = g k) (i : I) (w : MaxAt f i) :
    MaxAt g i := by
  intro j
  rw [← agree i (keep_winners hf anchor i w)]
  by_cases h : v anchor ≤ v j + log 32
  · rw [← agree j h]
    exact w j
  · exact le_trans (hg j).2 (le_trans (le_of_not_ge h) (le_trans (hf anchor).1 (w anchor)))

/-- Agreement at all retained addresses preserves the entire set of modes,
    including ties. This requires no score at any omitted address. -/
theorem same_winners {v f g : I → ℝ} {anchor : I}
    (hf : Band v f) (hg : Band v g)
    (agree : ∀ k, v anchor ≤ v k + log 32 → f k = g k) (i : I) :
    MaxAt f i ↔ MaxAt g i :=
  ⟨move_winner hf hg agree i, move_winner hg hf (fun k h => (agree k h).symm) i⟩

/-- If the probability of one stopped string increases by at most a factor exp e,
    the adjusted logit increases by at most e. Includes the zero case. -/
theorem path_error {p q e : ℝ} (hp : 0 ≤ p) (hq : 0 ≤ q)
    (he : 0 ≤ e) (h : q ≤ p * exp e) :
    bonus q ≤ bonus p + e := by
  have a : 1 ≤ exp e := one_le_exp he
  have b : 0 < 1 + 31 * p := by linarith
  have c : 1 + 31 * q ≤ (1 + 31 * p) * exp e := by linarith
  have d := log_le_log (by linarith : 0 < 1 + 31 * q) c
  rw [log_mul b.ne' (exp_pos e).ne', log_exp] at d
  exact d

theorem chain_error {J : Type} [Fintype J] (x y d : J → ℝ)
    (a : ∀ i, 0 ≤ d i) (h : ∀ i, y i ≤ x i + d i) :
    bonus (exp (∑ i, y i)) ≤ bonus (exp (∑ i, x i)) + ∑ i, d i := by
  apply path_error (exp_pos _).le (exp_pos _).le (sum_nonneg (fun i _ => a i))
  rw [← exp_add, ← sum_add_distrib]
  exact exp_le_exp.mpr (sum_le_sum (fun i _ => h i))

theorem stable {best rival revised competitor u v : ℝ}
    (a : best ≤ revised + u) (b : competitor ≤ rival + v)
    (gap : rival + u + v < best) : competitor < revised := by
  linarith

theorem probability_interval {mass denom tail extra : ℝ}
    (m : 0 ≤ mass) (d : 0 < denom) (a : 0 ≤ extra) (b : extra ≤ 31 * tail) :
    mass / (denom + 31 * tail) ≤ mass / (denom + extra) ∧
    mass / (denom + extra) ≤ mass / denom := by
  constructor
  · exact div_le_div_of_nonneg_left m (by linarith) (by linarith)
  · exact div_le_div_of_nonneg_left m d (by linarith)

end
end EquiSymbol.StoppedChoice
