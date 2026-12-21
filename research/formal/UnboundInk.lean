import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum

/-!
There is one empty state of weight n and a finite set of occupied
coarse sites. Each legal cut is a mutually exclusive address. Calibration
in the experiment is separate from these exact distributional statements.
-/
noncomputable section
namespace EquiSymbol.UnboundInk
open Real Finset

variable {I C : Type} [Fintype I]

def answer (n z : ℝ) := z / (n + z)
def lifted (n z : ℝ) (p : C → ℝ) (i : C) := z * p i / (n + z)
def empty (n z : ℝ) := n / (n + z)

variable {n z : ℝ} {p : C → ℝ}

section
variable [Fintype C]

theorem lifted_mass (h : ∑ i, p i = 1) :
    ∑ i, lifted n z p i = answer n z := by
  unfold lifted answer
  rw [← sum_div, ← mul_sum, h, mul_one]

theorem total (hn : 0 < n) (hz : 0 < z) (h : ∑ i, p i = 1) :
    empty n z + ∑ i, lifted n z p i = 1 := by
  rw [lifted_mass h]
  unfold empty answer
  rw [← add_div, div_self (add_pos hn hz).ne']

theorem unique_redistribution {r : C → ℝ} (mass : ∑ i, r i = answer n z)
    (conditional : ∀ i, r i = (∑ j, r j) * p i) :
    r = lifted n z p := by
  funext i
  rw [conditional i, mass]
  unfold lifted answer
  ring

end

theorem log_odds (i : C) (hn : 0 < n) (hz : 0 < z) (hi : 0 < p i) :
    log (lifted n z p i / empty n z) = log z - log n + log (p i) := by
  have ratio : lifted n z p i / empty n z = z * p i / n := by
    unfold lifted empty
    have h := (add_pos hn hz).ne'
    field_simp
  rw [ratio, log_div (mul_pos hz hi).ne' hn.ne', log_mul hz.ne' hi.ne']
  ring

theorem threshold (i : C) (hn : 0 < n) (hz : 0 < z) (hi : 0 < p i) :
    empty n z ≤ lifted n z p i ↔ 0 ≤ log z - log n + log (p i) := by
  have e : 0 < empty n z := div_pos hn (add_pos hn hz)
  have w : 0 < lifted n z p i := div_pos (mul_pos hz hi) (add_pos hn hz)
  rw [← log_odds i hn hz hi, ← Real.log_one, Real.log_le_log_iff zero_lt_one (div_pos w e)]
  exact (one_le_div e).symm

/- Split an occupied state into legal alternatives. Reusing its entire
weight for every alternative is a different experiment. -/
def base (a : I → ℝ) := ∑ i, a i

def copies (a d : I → ℝ) := ∑ i, d i * a i

theorem inflated (a d : I → ℝ) (ha : ∀ i, 0 < a i) (hd : ∀ i, 1 ≤ d i)
    (strict : ∃ i, 1 < d i) : base a < copies a d := by
  apply sum_lt_sum
  · intro i _
    simpa only [one_mul] using mul_le_mul_of_nonneg_right (hd i) (ha i).le
  · obtain ⟨i,h⟩ := strict
    exact ⟨i,mem_univ i,by simpa only [one_mul] using mul_lt_mul_of_pos_right h (ha i)⟩

theorem copy_bound (a d : I → ℝ) {m : ℝ} (ha : ∀ i, 0 < a i) (hd : ∀ i, d i ≤ m) :
    copies a d ≤ m * base a := by
  unfold copies base
  rw [mul_sum]
  exact sum_le_sum fun i _ => mul_le_mul_of_nonneg_right (hd i) (ha i).le

theorem direction (i : C) {w : ℝ} (hi : 0 ≤ p i)
    (h : z ≤ w) (yes : n ≤ z * p i) : n ≤ w * p i :=
  yes.trans (mul_le_mul_of_nonneg_right h hi)

theorem refinement (I : Type) [Fintype I] {F : I → Type} [∀ i, Fintype (F i)]
    (a : I → ℝ) (q : ∀ i, F i → ℝ) (hq : ∀ i, ∑ j, q i j = 1) :
    (∑ i, ∑ j, a i * q i j) = base a := by
  simp_rw [← mul_sum, hq, mul_one]
  rfl

/- Exact response to a concentration change. No infinitesimal approximation. -/
theorem activity {u v : ℝ} (hn : 0 < n) (hz : 0 < z) (hu : 0 < u) (hv : 0 < v) :
    answer n (v * z) - answer n (u * z) =
      n * z * (v - u) / ((n + v * z) * (n + u * z)) := by
  unfold answer
  have h₁ := (add_pos hn (mul_pos hv hz)).ne'
  have h₂ := (add_pos hn (mul_pos hu hz)).ne'
  field_simp
  ring

theorem amplification {v : ℝ} (hn : 0 < n) (hz : 0 < z) (hv : 1 < v) :
    answer n z < answer n (v * z) := by
  have e := activity hn hz zero_lt_one (zero_lt_one.trans hv)
  rw [one_mul] at e
  apply sub_pos.mp
  rw [e]
  have h : 0 < v - 1 := sub_pos.mpr hv
  positivity

theorem transition (hn : 0 < n) (hz : 0 < z) :
    answer n z * empty n z ≤ 1 / 4 := by
  unfold answer empty
  have h := add_pos hn hz
  rw [div_mul_div_comm, div_le_div_iff (mul_pos h h) (show (0:ℝ) < 4 by norm_num)]
  nlinarith [sq_nonneg (n-z)]

theorem false_release_window {w : ℝ} (i : C) (hi : 0 < p i) (h : z < w) :
    ∃ n₀ : ℝ, z * p i < n₀ ∧ n₀ < w * p i := by
  exact exists_between (mul_lt_mul_of_pos_right h hi)

/-- One action for silence and one per cut. The weights may be divided
by a common normalizer without changing the action. -/
def reward (n z : ℝ) (p : C → ℝ) : Option C → ℝ
  | none => n
  | some i => z * p i

def choose (n z : ℝ) (p : C → ℝ) (i : C) : Option C :=
  if n ≤ z * p i then some i else none

theorem optimal (hz : 0 < z) {i : C} (mode : ∀ j, p j ≤ p i) (t : Option C) :
    reward n z p t ≤ reward n z p (choose n z p i) := by
  unfold choose
  split
  · rename_i h
    cases t with
    | none => exact h
    | some j => exact mul_le_mul_of_nonneg_left (mode j) hz.le
  · rename_i h
    cases t with
    | none => exact le_rfl
    | some j => exact (mul_le_mul_of_nonneg_left (mode j) hz.le).trans (le_of_not_ge h)

/-- Joint perturbation of concentration, position and absence. -/
theorem regret {n' z' e : ℝ} {p' : C → ℝ}
    (hz' : 0 < z') {i : C} (mode : ∀ j, p' j ≤ p' i)
    (absent : |n - n'| ≤ e) (called : ∀ j, |z * p j - z' * p' j| ≤ e)
    (t : Option C) :
    reward n z p t - reward n z p (choose n' z' p' i) ≤ 2*e := by
  have perturb (u : Option C) : |reward n z p u - reward n' z' p' u| ≤ e := by
    cases u with
    | none => exact absent
    | some j => exact called j
  have h₁ := (abs_le.mp (perturb t)).2
  have h₂ := (abs_le.mp (perturb (choose n' z' p' i))).1
  have h₃ := optimal (n:=n') hz' mode t
  linarith

theorem stable_action {n' z' e : ℝ} {p' : C → ℝ}
    (hz' : 0 < z') {i : C} (mode : ∀ j, p' j ≤ p' i)
    (absent : |n - n'| ≤ e) (called : ∀ j, |z * p j - z' * p' j| ≤ e)
    {best : Option C}
    (gap : ∀ t, t ≠ best → 2*e < reward n z p best - reward n z p t) :
    choose n' z' p' i = best := by
  by_contra h
  exact (not_lt_of_ge (regret hz' mode absent called best)) (gap _ h)

end EquiSymbol.UnboundInk
