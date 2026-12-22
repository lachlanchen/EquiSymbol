import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Data.Real.Sqrt
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum

/-!
The two keys of a single word come from two distinct drawings. The question
and the visual context stay fixed when we compare these keys. The rows
index distinct physical answers. All scoring identities here are over ℝ.
-/
noncomputable section
namespace EquiSymbol.PairedLetters
open Finset Real

variable {I D : Type} [Fintype D]

def middle (a b : I → ℝ) (i : I) := (a i + b i) / 2

def score (z : D → ℝ) (k : I → D → ℝ) (τ : ℝ) (i : I) :=
  (∑ j, z j * k i j) / τ

/-- Compile before observing a context. Neither the prediction nor the
temperature is used to form the stored keys. -/
theorem compile (z : D → ℝ) (a b : I → D → ℝ) (τ : ℝ) :
    score z (fun i => middle (a i) (b i)) τ =
      middle (score z a τ) (score z b τ) := by
  funext i
  simp only [score, middle, ← mul_div_assoc, mul_add, ← sum_div, sum_add_distrib]
  ring

/-- Rescaling the average row to unit length can reverse its ranking. -/
theorem rescale_reversal :
    (3:ℝ)/5 < 4/5 ∧ ((3:ℝ)/5)/(3/5) > ((4:ℝ)/5)/1 := by
  constructor <;> norm_num

variable [Fintype I]

def Z (a : I → ℝ) := ∑ i, exp (a i)
def law (a : I → ℝ) (i : I) := exp (a i) / Z a
def overlap (p q : I → ℝ) := ∑ i, sqrt (p i * q i)
def saved (a b : I → ℝ) := -log (overlap (law a) (law b))
def improvement (a b r : I → ℝ) (i : I) :=
  log (r i) - (log (law a i) + log (law b i)) / 2

variable [Nonempty I]

theorem Z_pos (a : I → ℝ) : 0 < Z a :=
  sum_pos (fun _ _ => exp_pos _) univ_nonempty

theorem law_pos (a : I → ℝ) (i : I) : 0 < law a i :=
  div_pos (exp_pos _) (Z_pos a)

theorem unit (a : I → ℝ) : ∑ i, law a i = 1 := by
  unfold law
  rw [← sum_div]
  exact div_self (Z_pos a).ne'

theorem log_law (a : I → ℝ) (i : I) : log (law a i) = a i - log (Z a) := by
  rw [law, log_div (exp_pos _).ne' (Z_pos _).ne', log_exp]

def offset (a b : I → ℝ) :=
  log (Z (middle a b)) - (log (Z a) + log (Z b)) / 2

/-- Agreement factors out of the pooled probability for each row. -/
theorem root_factor (a b : I → ℝ) (i : I) :
    sqrt (law a i * law b i) = exp (offset a b) * law (middle a b) i := by
  have eq : log (sqrt (law a i * law b i)) =
      log (exp (offset a b) * law (middle a b) i) := by
    rw [log_sqrt (mul_pos (law_pos a i) (law_pos b i)).le,
        log_mul (law_pos a i).ne' (law_pos b i).ne',
        log_mul (exp_pos _).ne' (law_pos _ _).ne', log_exp,
        log_law, log_law, log_law]
    unfold offset middle
    ring
  simpa only [exp_log (sqrt_pos.mpr (mul_pos (law_pos a i) (law_pos b i))),
    exp_log (mul_pos (exp_pos (offset a b)) (law_pos (middle a b) i))]
    using congrArg Real.exp eq

theorem partition (a b : I → ℝ) :
    overlap (law a) (law b) = exp (offset a b) := by
  unfold overlap
  simp_rw [root_factor]
  rw [← mul_sum, unit, mul_one]

theorem affinity (a b : I → ℝ) : overlap (law a) (law b) ≤ 1 := by
  have step : ∀ i, sqrt (law a i * law b i) ≤ (law a i + law b i)/2 := by
    intro i
    have ha := law_pos a i
    have hb := law_pos b i
    have h := sq_sqrt (mul_pos ha hb).le
    nlinarith only [ha, hb, h, sq_nonneg (law a i - law b i)]
  unfold overlap
  apply (sum_le_sum (s := univ) (fun i _ => step i)).trans
  rw [← sum_div, sum_add_distrib, unit, unit]
  linarith

theorem nonnegative (a b : I → ℝ) : 0 ≤ saved a b := by
  unfold saved
  have u : 0 < overlap (law a) (law b) := by rw [partition]; exact exp_pos _
  exact neg_nonneg.mpr (log_nonpos u.le (affinity _ _))

theorem gain (a b : I → ℝ) (i : I) :
    improvement a b (law (middle a b)) i = saved a b := by
  unfold improvement saved
  rw [partition, log_exp, log_law, log_law, log_law]
  unfold offset middle
  ring

theorem strict_benefit (a b : I → ℝ) (different : law a ≠ law b) :
    0 < saved a b := by
  classical
  obtain ⟨i, hi⟩ := Function.ne_iff.mp different
  have step : ∀ j, sqrt (law a j * law b j) ≤ (law a j + law b j) / 2 := by
    intro j
    have ha := law_pos a j
    have hb := law_pos b j
    have h := sq_sqrt (mul_pos ha hb).le
    nlinarith only [ha, hb, h, sq_nonneg (law a j - law b j)]
  have strict : sqrt (law a i * law b i) < (law a i + law b i) / 2 := by
    by_contra! h
    have eq := le_antisymm (step i) h
    have h2 := sq_sqrt (mul_pos (law_pos a i) (law_pos b i)).le
    rw [eq] at h2
    nlinarith only [h2, sq_pos_of_ne_zero (sub_ne_zero.mpr hi)]
  have lt := sum_lt_sum (s := univ) (fun j _ => step j) ⟨i,mem_univ _,strict⟩
  rw [← sum_div, sum_add_distrib, unit, unit] at lt
  have bound : overlap (law a) (law b) < 1 := by
    unfold overlap
    linarith
  have pos : 0 < overlap (law a) (law b) := by rw [partition]; exact exp_pos _
  exact neg_pos.mpr (log_neg pos bound)

/-- Every other positive probability law incurs a strictly smaller gain
on some possible answer. This is a statement about a uniform guarantee;
it does not assume that one of the two systems is correct. -/
theorem loss_somewhere (a b r : I → ℝ) (pos : ∀ i, 0 < r i)
    (total : ∑ i, r i = 1) (other : r ≠ law (middle a b)) :
    ∃ i, improvement a b r i < saved a b := by
  classical
  have smaller : ∃ i, r i < law (middle a b) i := by
    by_contra h
    have weak : ∀ i, law (middle a b) i ≤ r i :=
      fun i => le_of_not_gt fun lt => h ⟨i,lt⟩
    obtain ⟨i, hi⟩ := Function.ne_iff.mp other
    have bad := sum_lt_sum (s := univ) (fun j _ => weak j)
      ⟨i, mem_univ _, lt_of_le_of_ne (weak _) (Ne.symm hi)⟩
    rw [total, unit] at bad
    exact lt_irrefl _ bad
  obtain ⟨i, hi⟩ := smaller
  refine ⟨i, ?_⟩
  rw [← gain a b i]
  exact sub_lt_sub_right (log_lt_log (pos i) hi) _

theorem unique_maximin (a b r : I → ℝ) (pos : ∀ i, 0 < r i)
    (total : ∑ i, r i = 1) :
    (∀ i, saved a b ≤ improvement a b r i) ↔ r = law (middle a b) := by
  constructor
  · intro h
    by_contra bad
    obtain ⟨i, hi⟩ := loss_somewhere a b r pos total bad
    exact (not_lt_of_le (h i)) hi
  · rintro rfl i
    exact (gain a b i).ge

/-- The loss guarantee does not imply recovery of the mode of either
distribution. If the same strict winner occurs in both, it is retained. -/
theorem keep (a b : I → ℝ) (i j : I)
    (ha : a j < a i) (hb : b j ≤ b i) :
    law (middle a b) j < law (middle a b) i := by
  apply div_lt_div_of_pos_right _ (Z_pos _)
  apply exp_lt_exp.mpr
  unfold middle
  linarith

omit [Fintype I] [Nonempty I] in
theorem robust (a b measured : I → ℝ) (i : I) (eps : ℝ)
    (bound : ∀ j, |measured j - middle a b j| ≤ eps)
    (gap : ∀ j, j ≠ i → 4 * eps < a i - a j + (b i - b j)) :
    ∀ j, j ≠ i → measured j < measured i := by
  intro j ne
  have left := (abs_le.mp (bound i)).1
  have right := (abs_le.mp (bound j)).2
  unfold middle at left right
  linarith [gap j ne]

end EquiSymbol.PairedLetters
