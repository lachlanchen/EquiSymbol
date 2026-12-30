import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp

/-!
Positive weights are widths of the visible groups divided by total question
width. Padding is excluded. The entire image can influence every group.
A statistical interpretation additionally requires normalized likelihood
ratios at a fixed geometry. A fitted logit need not be such a ratio.
-/
noncomputable section
namespace EquiSymbol.PhraseRisk
open Finset Real

variable {I X J : Type} [Fintype I] [Fintype J]

def mass (w r : I → ℝ) := ∑ i, w i * exp (r i)
def mean (w r : I → ℝ) := ∑ i, w i * r i
def score (w r : I → ℝ) := log (mass w r)
def tilt (w r : I → ℝ) (i : I) := w i * exp (r i) / mass w r

theorem positive (w r : I → ℝ) (hw : ∀ i, 0 < w i) (h : ∑ i, w i = 1) :
    0 < mass w r := by
  have hn : (univ : Finset I).Nonempty := by
    by_contra e
    rw [not_nonempty_iff_eq_empty.mp e, sum_empty] at h
    exact zero_ne_one h
  exact sum_pos (fun i _ => mul_pos (hw i) (exp_pos _)) hn

theorem unitTilt (w r : I → ℝ) (hw : ∀ i, 0 < w i) (h : ∑ i, w i = 1) :
    ∑ i, tilt w r i = 1 := by
  unfold tilt
  rw [← sum_div]
  exact div_self (positive w r hw h).ne'

theorem split (w r : I → ℝ) (p : I → J → ℝ) (h : ∀ i, ∑ j, p i j = w i) :
    log (∑ i, ∑ j, p i j * exp (r i)) = score w r := by
  simp_rw [← sum_mul, h]
  rfl

theorem upper (w r : I → ℝ) (hw : ∀ i, 0 < w i) (h : ∑ i, w i = 1)
    (b : ℝ) (bound : ∀ i, r i ≤ b) : score w r ≤ b := by
  refine (log_le_iff_le_exp (positive w r hw h)).mpr ?_
  calc
    mass w r ≤ ∑ i, w i * exp b :=
      sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (exp_le_exp.mpr (bound i)) (hw i).le
    _ = exp b := by rw [← sum_mul, h, one_mul]

/-- Any one phrase alone supplies this lower bound on the log odds. -/
theorem witness (w r : I → ℝ) (hw : ∀ i, 0 < w i) (i : I) :
    log (w i) + r i ≤ score w r := by
  have e : w i * exp (r i) ≤ mass w r :=
    single_le_sum (f := fun j => w j * exp (r j))
      (fun j _ => (mul_pos (hw j) (exp_pos _)).le) (mem_univ i)
  have t := log_le_log (mul_pos (hw i) (exp_pos (r i))) e
  rw [log_mul (hw i).ne' (exp_pos _).ne', log_exp] at t
  exact t

theorem lower (w r : I → ℝ) (hw : ∀ i, 0 < w i) (h : ∑ i, w i = 1) :
    mean w r ≤ score w r := by
  have z := positive w r hw h
  have e : (∑ i, w i * exp (r i - score w r)) = 1 := by
    simp_rw [exp_sub, score, exp_log z, ← mul_div_assoc, ← sum_div]
    exact div_self z.ne'
  have b : (∑ i, w i * (r i - score w r + 1)) ≤
            ∑ i, w i * exp (r i - score w r) :=
    sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (add_one_le_exp _) (hw i).le
  simp_rw [mul_add, mul_sub, mul_one, sum_add_distrib, sum_sub_distrib, ← sum_mul, h] at b
  rw [e] at b
  unfold mean
  linarith

/-- Exact gap, the divergence from width weights to their tilted law. -/
theorem divergence (w r : I → ℝ) (hw : ∀ i, 0 < w i) (h : ∑ i, w i = 1) :
    ∑ i, w i * log (w i / tilt w r i) = score w r - mean w r := by
  have z := positive w r hw h
  calc
    _ = ∑ i, w i * (score w r - r i) := by
      apply sum_congr rfl
      intro i _
      have v := hw i
      have t := mul_pos v (exp_pos (r i))
      rw [tilt, log_div v.ne' (div_pos t z).ne', log_div t.ne' z.ne',
          log_mul v.ne' (exp_pos _).ne', log_exp, score]
      ring
    _ = _ := by
      simp_rw [mul_sub, sum_sub_distrib, ← sum_mul, h, one_mul, mean]

theorem splitSignal (w r d : I → ℝ) (hw : ∀ i, 0 < w i) (h : ∑ i, w i = 1) :
    HasDerivAt (fun t => score w (fun i => r i + t * d i)) (mean (tilt w r) d) 0 := by
  have k : HasDerivAt (fun t => mass w (fun i => r i + t * d i))
      (∑ i, w i * (exp (r i) * d i)) 0 := by
    unfold mass
    apply HasDerivAt.sum
    intro i _
    simpa using ((((hasDerivAt_id' (0 : ℝ)).mul_const (d i)).const_add (r i)).exp.const_mul (w i))
  have z : mass w (fun i => r i + 0 * d i) ≠ 0 := by
    simpa using (positive w r hw h).ne'
  have a := k.log z
  have b : (fun i => r i + 0 * d i) = r := by ext; simp
  rw [b, sum_div] at a
  unfold score mean tilt
  convert a using 1
  apply sum_congr rfl
  intro i _
  ring

/-- If a null has positive mass at each observation, no independence of
    its different components is needed for the latent mixture calculation. -/
def alternative (w : I → ℝ) (p : X → ℝ) (r : X → I → ℝ) (x : X) :=
  p x * mass w (r x)

theorem law [Fintype X] (w : I → ℝ) (p : X → ℝ) (r : X → I → ℝ)
    (h : ∑ i, w i = 1) (normalized : ∀ i, ∑ x, p x * exp (r x i) = 1) :
    ∑ x, alternative w p r x = 1 := by
  unfold alternative mass
  simp_rw [mul_sum, mul_left_comm (p _) (w _)]
  rw [sum_comm]
  simp_rw [← mul_sum, normalized, mul_one, h]

theorem ratio (w : I → ℝ) (p : X → ℝ) (r : X → I → ℝ) (x : X)
    (hx : 0 < p x) :
    log (alternative w p r x / p x) = score w (r x) := by
  rw [alternative, mul_div_cancel_left₀ _ hx.ne']
  rfl

theorem posterior (w : I → ℝ) (p : X → ℝ) (r : X → I → ℝ) (x : X) (i : I)
    (hx : 0 < p x) :
    (p x * (w i * exp (r x i))) / alternative w p r x = tilt w (r x) i := by
  rw [alternative, mul_div_mul_left _ _ hx.ne']
  rfl

/-- Utility of review is zero, success pays one and an error costs three.
    Here p stands for true conditional success, not a measured calibration. -/
theorem threshold (p : ℝ) : 0 < p - 3 * (1 - p) ↔ 3 / 4 < p := by
  constructor <;> intro h <;> linarith

end EquiSymbol.PhraseRisk
