import Mathlib.Algebra.BigOperators.Ring
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum

/-!
An observation may change which of two visible replies the reader issues.
Numbers entering a cell are already probability weighted. They may also
be counts or total fractional credit on a finite cohort.
-/
noncomputable section
namespace EquiSymbol.Reconsideration
open Finset

variable {I S A : Type}

def gain (d : ℝ) : ℝ := max d 0

/-- Keep the first reading on a tie. -/
def issue (signal d : ℝ) : ℝ := if 0 < signal then d else 0

theorem decomposition (d : ℝ) : d = gain d - gain (-d) := by
  rcases le_total 0 d with h | h
  · simp [gain, max_eq_left h, max_eq_right (neg_nonpos.mpr h)]
  · simp [gain, max_eq_right h, max_eq_left (neg_nonneg.mpr h)]

theorem correct_sign (d : ℝ) : issue d d = gain d := by
  by_cases h : 0 < d
  · simp [issue, h, gain, max_eq_left h.le]
  · simp [issue, h, gain, max_eq_right (le_of_not_gt h)]

theorem best (signal d : ℝ) : issue signal d ≤ gain d := by
  unfold issue gain
  split
  · exact le_max_left _ _
  · exact le_max_right _ _

theorem lost_margin (s d : ℝ) : gain d - issue s d ≤ |d-s| := by
  rcases le_total 0 d with h | h
  · rw [gain, max_eq_left h, issue]
    split
    · simp
    · linarith [le_abs_self (d-s)]
  · rw [gain, max_eq_right h, issue]
    split
    · linarith [neg_le_abs (d-s)]
    · simp

def plus (t : Finset I) (d : I → ℝ) := ∑ i ∈ t, gain (d i)
def minus (t : Finset I) (d : I → ℝ) := ∑ i ∈ t, gain (-d i)
def net (t : Finset I) (d : I → ℝ) := ∑ i ∈ t, d i

theorem net_identity (t : Finset I) (d : I → ℝ) :
    net t d = plus t d - minus t d := by
  unfold net plus minus
  rw [← sum_sub_distrib]
  exact sum_congr rfl (fun i _ => decomposition (d i))

/-- Benefit of deciding after seeing the evidence, relative to the better
of always changing and never changing. It is the smaller of two masses. -/
theorem option_value (t : Finset I) (d : I → ℝ) :
    plus t d - gain (net t d) = min (plus t d) (minus t d) := by
  rw [net_identity, gain]
  rcases le_total (plus t d) (minus t d) with h | h
  · rw [min_eq_left h, max_eq_right (sub_nonpos.mpr h), sub_zero]
  · rw [min_eq_right h, max_eq_left (sub_nonneg.mpr h)]
    ring

theorem strict_value (t : Finset I) (d : I → ℝ) :
    gain (net t d) < plus t d ↔ 0 < plus t d ∧ 0 < minus t d := by
  rw [← sub_pos, option_value, lt_min_iff]

theorem sum_variation (t : Finset I) (d : I → ℝ) :
    (∑ i ∈ t, |d i|) = plus t d + minus t d := by
  unfold plus minus
  rw [← sum_add_distrib]
  apply sum_congr rfl
  intro i _
  rcases le_total 0 (d i) with h | h
  · simp [abs_of_nonneg h, gain, max_eq_left h, max_eq_right (neg_nonpos.mpr h)]
  · simp [abs_of_nonpos h, gain, max_eq_right h, max_eq_left (neg_nonneg.mpr h)]

theorem twice_value (t : Finset I) (d : I → ℝ) :
    2 * (plus t d - gain (net t d)) = (∑ i ∈ t, |d i|) - |net t d| := by
  rw [sum_variation, option_value, net_identity]
  rcases le_total (plus t d) (minus t d) with h | h
  · rw [min_eq_left h, abs_of_nonpos (sub_nonpos.mpr h)]
    ring
  · rw [min_eq_right h, abs_of_nonneg (sub_nonneg.mpr h)]
    ring

section
variable [Fintype S] [DecidableEq S]

def portion (f : I → S) (s : S) (d : I → ℝ) (i : I) := if f i = s then d i else (0 : ℝ)

theorem count_once (t : Finset I) (d : I → ℝ) (f : I → S) :
    ∑ s, net t (portion f s d) = net t d := by
  unfold net portion
  rw [sum_comm]
  simp

theorem partition_gain (t : Finset I) (d : I → ℝ) (f : I → S) :
    ∑ s, plus t (portion f s d) = plus t d := by
  unfold plus
  rw [sum_comm]
  apply sum_congr rfl
  intro i _
  rw [sum_eq_single (f i)]
  · simp [portion]
  · intro s _ h
    simp [portion, Ne.symm h, gain]
  · simp

/-- Merge fine visual states into any coarser alphabet, possibly a
transcription. The exact price is the mass that cancels inside each cell. -/
theorem price_of_encoding (t : Finset I) (d : I → ℝ) (f : I → S) :
    plus t d - (∑ s, gain (net t (portion f s d))) =
    ∑ s, min (plus t (portion f s d)) (minus t (portion f s d)) := by
  rw [← partition_gain t d f, ← sum_sub_distrib]
  exact sum_congr rfl (fun s _ => option_value _ _)

theorem cannot_add_evidence (t : Finset I) (d : I → ℝ) (f : I → S) :
    (∑ s, gain (net t (portion f s d))) ≤ plus t d := by
  rw [← sub_nonneg, price_of_encoding]
  apply sum_nonneg
  intro s _
  apply le_min
  · exact sum_nonneg (fun _ _ => le_max_right _ _)
  · exact sum_nonneg (fun _ _ => le_max_right _ _)

end

def earned (t : Finset I) (s d : I → ℝ) (cost : ℝ) :=
  (∑ i ∈ t, issue (s i) (d i)) - cost

theorem after_observing (t : Finset I) (s d : I → ℝ) (cost : ℝ) :
    earned t s d cost ≤ plus t d - cost :=
  sub_le_sub_right (sum_le_sum (fun i _ => best (s i) (d i))) _

theorem attainable (t : Finset I) (d : I → ℝ) (cost : ℝ) :
    earned t d d cost = plus t d - cost := by
  simp only [earned, plus, correct_sign]

theorem check_regret (t : Finset I) (s d : I → ℝ) (cost : ℝ) :
    plus t d - cost - earned t s d cost ≤ ∑ i ∈ t, |d i - s i| := by
  unfold earned plus
  rw [sub_sub_sub_cancel_right, ← sum_sub_distrib]
  exact sum_le_sum (fun i _ => lost_margin (s i) (d i))

/-- The predictor is trained against the gain realised by its downstream
reader. Control only the downstream error of the comparator and the
forecast errors for the two actions under comparison. -/
theorem one_sided_regret (t : Finset I) (s d : A → I → ℝ) (cost forecast : A → ℝ)
    (pick comparator : A) (choose : forecast comparator ≤ forecast pick) :
    plus t (d comparator) - cost comparator - earned t (s pick) (d pick) (cost pick) ≤
     (∑ i ∈ t, |d comparator i - s comparator i|) +
       |earned t (s comparator) (d comparator) (cost comparator) - forecast comparator| +
       |forecast pick - earned t (s pick) (d pick) (cost pick)| := by
  linarith [check_regret t (s comparator) (d comparator) (cost comparator),
    le_abs_self (earned t (s comparator) (d comparator) (cost comparator) - forecast comparator),
    le_abs_self (forecast pick - earned t (s pick) (d pick) (cost pick))]

/-- No second view is an available action with zero forecast and zero cost. -/
theorem lower_certificate (prediction earnedValue radius : ℝ)
    (e : |prediction - earnedValue| ≤ radius) (safe : radius ≤ prediction) :
    0 ≤ earnedValue := by
  linarith [le_abs_self (prediction - earnedValue)]

/-- Squared-risk increase in a group relative to a fitted mean, with
arbitrary nonnegative weights or zero total mass. -/
theorem fitting_value (t : Finset I) (w y : I → ℝ) (centre v : ℝ)
    (h : (∑ i ∈ t, w i * y i) = (∑ i ∈ t, w i) * centre) :
    (∑ i ∈ t, w i * (v - y i)^2) - (∑ i ∈ t, w i * (centre - y i)^2) =
      (∑ i ∈ t, w i) * (v - centre)^2 := by
  rw [← sum_sub_distrib]
  calc
    _ = ∑ i ∈ t, (w i * (v^2 - centre^2) - w i * y i * (2*(v-centre))) := by
      apply sum_congr rfl
      intro i _
      ring
    _ = _ := by rw [sum_sub_distrib, ← sum_mul, ← sum_mul, h]; ring

/-- If the gain and loss can be distinguished visually, each unit of
a balanced tie can be recovered by keeping the first answer selectively. -/
theorem indistinguishable_when_transcribed :
    let d : Bool → ℝ := fun b => if b then 1/2 else -(1/2)
    plus univ d = 1/2 ∧ gain (net univ d) = 0 := by
  have h : (univ : Finset Bool) = {true, false} := by decide
  norm_num [plus, net, h, gain, max_def]

end EquiSymbol.Reconsideration
