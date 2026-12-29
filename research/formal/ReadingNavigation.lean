import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum

/-! Evidence and quotation are different marginal decisions. Tilt every logit at
once. The inner alphabet can be any finite set of addresses, padded by zero
mass. Repeated equal answers need no tie-breaking in the likelihood. -/
namespace EquiSymbol.ReadingNavigation
noncomputable section
open Finset

variable {I A : Type} [Fintype I] [Fintype A]

def move (p v : I → ℝ) (x : ℝ) := ∑ i, p i * Real.exp (x * v i)
def mean (p v : I → ℝ) := ∑ i, p i * v i

theorem unchanged (p v : I → ℝ) : move p v 0 = ∑ i, p i := by
  simp [move]

theorem drift (p v : I → ℝ) : HasDerivAt (move p v) (mean p v) 0 := by
  unfold move mean
  apply HasDerivAt.sum
  intro i _
  simpa using (((hasDerivAt_id' (0:ℝ)).mul_const (v i)).exp.const_mul (p i))

/-- An address mask can also be a soft partial credit in the unit interval.
    Here only the events selected by a zero-one mask enter the numerator. -/
def masked (p m : I → ℝ) (i : I) := p i * m i
def inside (q h v : A → ℝ) (x : ℝ) := move (masked q h) v x / move q v x

theorem inside_zero (q h v : A → ℝ) (hq : ∑ a, q a = 1) :
    inside q h v 0 = mean q h := by
  rw [inside, unchanged, unchanged, hq, div_one]
  rfl

theorem inside_slope (q h v : A → ℝ) (hq : ∑ a, q a = 1) :
    HasDerivAt (inside q h v) (mean (masked q h) v - mean q h * mean q v) 0 := by
  have one : move q v 0 = 1 := (unchanged q v).trans hq
  have num : move (masked q h) v 0 = mean q h := unchanged _ _
  have d := (drift (masked q h) v).div (drift q v) (one.symm ▸ one_ne_zero : move q v 0 ≠ 0)
  rw [one, num, mul_one, one_pow, div_one] at d
  exact d

/-- The within-window derivative can be accumulated by a pass through
    the valid intervals. No derivative of a decision or a tie is taken. -/
theorem centered (q h v : A → ℝ) :
    mean (masked q h) v - mean q h * mean q v =
      ∑ a, q a * (h a - mean q h) * v a := by
  unfold mean masked
  rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
  apply sum_congr rfl
  intro i _
  ring

def joint (p u : I → ℝ) (q h v : I → A → ℝ) (x : ℝ) :=
  ∑ i, p i * Real.exp (x * u i) * inside (q i) (h i) (v i) x

def mass (p : I → ℝ) (q h : I → A → ℝ) :=
  ∑ i, p i * mean (q i) (h i)

def change (p u : I → ℝ) (q h v : I → A → ℝ) :=
  ∑ i, (p i * u i * mean (q i) (h i) +
    p i * ∑ a, q i a * (h i a - mean (q i) (h i)) * v i a)

theorem joint_zero (p u : I → ℝ) (q h v : I → A → ℝ) (hq : ∀ i, ∑ a, q i a = 1) :
    joint p u q h v 0 = mass p q h := by
  unfold joint mass
  apply sum_congr rfl
  intro i _
  rw [inside_zero _ _ _ (hq i), zero_mul, Real.exp_zero, mul_one]

theorem joint_slope (p u : I → ℝ) (q h v : I → A → ℝ) (hq : ∀ i, ∑ a, q i a = 1) :
    HasDerivAt (joint p u q h v) (change p u q h v) 0 := by
  unfold joint change
  apply HasDerivAt.sum
  intro i _
  have dx : HasDerivAt (fun x => p i * Real.exp (x * u i)) (p i * u i) 0 := by
    simpa using (((hasDerivAt_id' (0:ℝ)).mul_const (u i)).exp.const_mul (p i))
  have d := dx.mul (inside_slope (q i) (h i) (v i) (hq i))
  simp only [inside_zero _ _ _ (hq i), centered, zero_mul, Real.exp_zero, mul_one] at d
  exact d

def loss (p u m : I → ℝ) (q h v : I → A → ℝ) (x : ℝ) :=
  -Real.log (move (masked p m) u x / move p u x) -
    Real.log (joint p u q h v x / move p u x)

theorem ratio_slope (num den : ℝ → ℝ) (a b : ℝ)
    (dn : HasDerivAt num a 0) (dd : HasDerivAt den b 0)
    (ok : num 0 ≠ 0) (one : den 0 = 1) :
    HasDerivAt (fun x => Real.log (num x / den x)) (a / num 0 - b) 0 := by
  have nz : den 0 ≠ 0 := by rw [one]; exact one_ne_zero
  have d := (dn.div dd nz).log (div_ne_zero ok nz)
  simp only [one, mul_one, one_pow, div_one, sub_div, mul_div_cancel_left₀ _ ok] at d
  exact d

/-- Pullback of both location losses under arbitrary simultaneous perturbations
    of the passage and address logits. No positive lower bound on a single
    occurrence is needed. Both supervised events must have nonzero mass. -/
theorem pullback (p u m : I → ℝ) (q h v : I → A → ℝ)
    (hp : ∑ i, p i = 1) (hq : ∀ i, ∑ a, q i a = 1)
    (hm : mean p m ≠ 0) (ht : mass p q h ≠ 0) :
    HasDerivAt (loss p u m q h v) (2 * mean p u - mean (masked p m) u / mean p m -
      change p u q h v / mass p q h) 0 := by
  have one := (unchanged p u).trans hp
  have M : move (masked p m) u 0 = mean p m := unchanged _ _
  have T := joint_zero p u q h v hq
  have loc := ratio_slope _ _ _ _ (drift (masked p m) u) (drift p u) (M ▸ hm) one
  have ans := ratio_slope _ _ _ _ (joint_slope p u q h v hq) (drift p u) (T ▸ ht) one
  have d := loc.neg.sub ans
  rw [M, T] at d
  convert d using 1
  ring

/-- A window's own probability bounds every joint route from it. A strict
    certificate also preserves the full set of tied maximizers. -/
theorem skip (p incumbent : ℝ) (q : A → ℝ) (hq : ∀ a, 0 ≤ q a) (unit : ∑ a, q a = 1)
    (pos : 0 ≤ p) (weak : p < incumbent) (a : A) :
    p * q a < incumbent := by
  have ub := (single_le_sum (f := q) (fun i _ => hq i) (mem_univ a)).trans_eq unit
  exact (mul_le_of_le_one_right pos ub).trans_lt weak

theorem split_winners :
    (3/5:ℝ) > 2/5 ∧ (3/5:ℝ)*(1/2) < (2/5)*(9/10) := by norm_num

end
end EquiSymbol.ReadingNavigation
