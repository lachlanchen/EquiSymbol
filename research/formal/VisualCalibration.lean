import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum

/-!
Whether to quote a selected interval. The optical observation is fixed.
There may be several latent interpretations of the same set of marks.
A probability of answerability and a probability of locating the right
ink must condition on compatible information.
-/

noncomputable section
namespace EquiSymbol.VisualCalibration
open Finset Real
variable {I : Type}

/-- Present times correct given present, against absence. -/
theorem chainOdds (h m a : ℝ) (possible : 0 < h + m) :
    (h + m) / a * (h / (h + m)) = h / a := by
  by_cases z : a = 0
  · simp [z]
  field_simp
  ring

theorem logDecision (u v w p b : ℝ) (pos : 0 < p) :
    b ≤ log (exp u + exp v) - w + log p ↔
    exp b * exp w ≤ (exp u + exp v) * p := by
  have hs : 0 < exp u + exp v := add_pos (exp_pos _) (exp_pos _)
  rw [← exp_le_exp, exp_add, exp_sub, exp_log hs, exp_log pos,
    div_mul_eq_mul_div, le_div_iff₀ (exp_pos w)]

/-- A price t on releasing an unsupported answer. -/
def value (a r t : ℝ) := a * r - t * (1 - a)

theorem perturb (a r b s t : ℝ) :
    value a r t - value b s t = (t + r) * (a - b) + b * (r - s) := by
  unfold value
  ring

theorem errorBound (a r b s t : ℝ) (hb : 0 ≤ b) (hr : 0 ≤ t+r) :
    |value a r t - value b s t| ≤ (t+r)*|a-b| + b*|r-s| := by
  rw [perturb]
  refine le_trans (abs_add _ _) ?_
  rw [abs_mul, abs_of_nonneg hr, abs_mul, abs_of_nonneg hb]

/-- Let the latent interpretation have probability w. -/
def avg (d : Finset I) (w f : I → ℝ) := ∑ i ∈ d, w i * f i

/-- Joint evidence and the product of unconditional means differ by
half a weighted sum of pairwise differences among interpretations. -/
theorem mixing (d : Finset I) (w a r : I → ℝ) (norm : ∑ i ∈ d, w i = 1) :
    (∑ i ∈ d, ∑ j ∈ d, w i * w j * (a i - a j) * (r i - r j)) =
      2 * (avg d w (fun i => a i * r i) - avg d w a * avg d w r) := by
  have inner (i : I) : (∑ j ∈ d, w i * w j * (a i - a j) * (r i - r j)) =
      w i * (a i * r i) - (w i * a i) * avg d w r -
        (w i * r i) * avg d w a + w i * avg d w (fun j => a j * r j) := by
    calc
      _ = ∑ j ∈ d, (w i * (a i * r i) * w j - (w i * a i) * (w j * r j) -
           (w i * r i) * (w j * a j) + w i * (w j * (a j * r j))) := by
             apply sum_congr rfl
             intro j _
             ring
      _ = _ := by
             simp only [sum_add_distrib, sum_sub_distrib, ← mul_sum, avg, norm, mul_one]
  simp only [inner, sum_add_distrib, sum_sub_distrib, ← sum_mul, norm, avg]
  ring

theorem factorWhenConstant (d : Finset I) (w a r : I → ℝ)
    (norm : ∑ i ∈ d, w i = 1) (flat : ∀ i ∈ d, ∀ j ∈ d, r i = r j) :
    avg d w (fun i => a i * r i) = avg d w a * avg d w r := by
  have h := mixing d w a r norm
  have z : (∑ i ∈ d, ∑ j ∈ d, w i * w j * (a i - a j) * (r i - r j)) = 0 := by
    refine sum_eq_zero (fun i hi => sum_eq_zero (fun j hj => ?_))
    rw [flat i hi j hj, sub_self, mul_zero]
  linarith

/-- The conditional distribution of optical routes on answerable questions. -/
theorem conditioned (d : Finset I) (w a r : I → ℝ) (ha : 0 < avg d w a) :
    avg d w a * avg d (fun i => w i * a i / avg d w a) r =
      avg d w (fun i => a i * r i) := by
  change avg d w a * (∑ i ∈ d, w i * a i / avg d w a * r i) = _
  rw [mul_sum]
  refine sum_congr rfl ?_
  intro i _
  field_simp
  ring

/-- Unweighted averaging of the conditional success across two equally
probable marks can reverse the publication decision. -/
theorem reversal :
    let a := (1:ℝ)
    let b := (2:ℝ)/5
    let r := (1:ℝ)/10
    let s := (9:ℝ)/10
    let absent := 1 - (a+b)/2
    (a*r+b*s)/2 < absent ∧ absent < (a+b)/2*((r+s)/2) := by
  norm_num

/-- A learned group affects answers only between the two cutoffs.
Strict comparison at the upper end matters for ties. -/
def released (x t : ℝ) : ℝ := if t ≤ x then 1 else 0
def band (x l u : ℝ) : ℝ := if min l u ≤ x ∧ x < max l u then 1 else 0

theorem change (x l u : ℝ) :
    |released x l - released x u| = band x l u := by
  unfold released band
  simp only [min_le_iff, lt_max_iff]
  by_cases le : l ≤ x
  · by_cases ge : u ≤ x
    · simp [le, ge, not_lt.mpr le, not_lt.mpr ge]
    · simp [le, ge, lt_of_not_ge ge]
  · by_cases ge : u ≤ x
    · simp [le, ge, lt_of_not_ge le]
    · simp [le,ge]

theorem wrongGroup (d : Finset I) (score left right mass : I → ℝ)
    (positive : ∀ i ∈ d, 0 ≤ mass i) :
    |avg d mass (fun i => released (score i) (left i)) -
      avg d mass (fun i => released (score i) (right i))| ≤
        avg d mass (fun i => band (score i) (left i) (right i)) := by
  unfold avg
  rw [← sum_sub_distrib]
  refine le_trans (abs_sum_le_sum_abs _ _) (sum_le_sum ?_)
  intro i hi
  rw [← mul_sub, abs_mul, abs_of_nonneg (positive i hi), change]

variable {G : Type}
def benefit (g : Finset G) (d : G → Finset I) (p h a : G → I → ℝ) :=
  ∑ k ∈ g, (avg (d k) (h k) (p k) - avg (d k) (a k) (p k))

/-- A dual certificate. Each group gets its own recall constraint.
The odds cutoff for group k is 1 / (1 + price k). The inputs here are masses, without any logarithms. -/
theorem groupFrontier (g : Finset G) (d : G → Finset I) (p q h a : G → I → ℝ)
    (price required : G → ℝ) (pos : ∀ k ∈ g, 0 ≤ price k)
    (feasible : ∀ k ∈ g, required k ≤ avg (d k) (h k) (p k))
    (balance : ∀ k ∈ g, price k * (avg (d k) (h k) (q k) - required k) = 0)
    (policy : ∀ k ∈ g, ∀ i ∈ d k, 0 ≤ p k i ∧ p k i ≤ 1)
    (optimal : ∀ k ∈ g, ∀ i ∈ d k,
       q k i = if a k i ≤ (1 + price k) * h k i then 1 else 0) :
    benefit g d p h a ≤ benefit g d q h a := by
  refine sum_le_sum ?_
  intro k hk
  have aux :
      (1 + price k) * avg (d k) (h k) (p k) - avg (d k) (a k) (p k) ≤
      (1 + price k) * avg (d k) (h k) (q k) - avg (d k) (a k) (q k) := by
    unfold avg
    rw [mul_sum, mul_sum, ← sum_sub_distrib, ← sum_sub_distrib]
    refine sum_le_sum ?_
    intro i hi
    obtain ⟨lo,up⟩ := policy k hk i hi
    rw [optimal k hk i hi]
    split
    next h1 => nlinarith [mul_nonneg (sub_nonneg.mpr up) (sub_nonneg.mpr h1)]
    next h1 => nlinarith [mul_nonpos_of_nonneg_of_nonpos lo (sub_nonpos.mpr (le_of_not_ge h1))]
  linarith [mul_le_mul_of_nonneg_left (feasible k hk) (pos k hk), balance k hk]

end EquiSymbol.VisualCalibration
