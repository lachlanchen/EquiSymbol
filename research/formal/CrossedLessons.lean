import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.FieldSimp

/-!
For a fixed page, the four real inputs are log site odds for answer X
versus Y. Rows index the two subject strips, columns the two questions.
The reader must assign X on row one and Y on row two. Each presentation
uses only a diagonal, with the second presentation reversing the questions.
-/
noncomputable section
open Real
namespace EquiSymbol.CrossedLessons

def loss (t : ℝ) : ℝ := log (1 + exp (-t))
def middle (a b : ℝ) : ℝ := (a + b) / 2
def rootOdds (a : ℝ) : ℝ := exp (-a / 2)
def extra (a b : ℝ) : ℝ :=
  log (1 + (rootOdds a - rootOdds b)^2 / (1 + exp (-middle a b))^2)

theorem cancellation (up uq vp vq p q : ℝ) :
    middle ((up+p)-(vq+q)) ((uq+q)-(vp+p)) =
      middle (up-vp) (uq-vq) := by
  unfold middle
  ring

theorem same_sheet (up uq vp vq x y : ℝ) :
    ((up+x)-(vq+x), (uq+y)-(vp+y)) = (up-vq,uq-vp) := by
  simp

theorem product (a b : ℝ) :
    (1 + exp (-a)) * (1 + exp (-b)) =
      (1 + exp (-middle a b))^2 + (rootOdds a - rootOdds b)^2 := by
  have square : ∀ x : ℝ, exp (-x) = rootOdds x ^ 2 := by
    intro x
    unfold rootOdds
    rw [sq, ← exp_add]
    congr 1
    ring
  have joint : exp (-middle a b) = rootOdds a * rootOdds b := by
    unfold rootOdds middle
    rw [← exp_add]
    congr 1
    ring
  rw [joint, square a, square b]
  ring

theorem penalty (a b : ℝ) :
    loss a + loss b = 2 * loss (middle a b) + extra a b := by
  have ha : 0 < 1 + exp (-a) := by positivity
  have hb : 0 < 1 + exp (-b) := by positivity
  have hp : 0 < 1 + exp (-middle a b) := by positivity
  have hq : 0 < 1 + (rootOdds a - rootOdds b)^2 / (1 + exp (-middle a b))^2 :=
    by positivity
  have fact : (1 + exp (-middle a b))^2 *
      (1 + (rootOdds a - rootOdds b)^2 / (1 + exp (-middle a b))^2) =
      (1 + exp (-middle a b))^2 + (rootOdds a - rootOdds b)^2 := by
    rw [mul_add, mul_one, mul_div_cancel₀ _ (pow_ne_zero 2 hp.ne')]
  unfold loss extra
  rw [← log_mul ha.ne' hb.ne', product, ← fact, log_mul (pow_ne_zero 2 hp.ne') hq.ne',
    log_pow]
  norm_num

theorem extra_nonneg (a b : ℝ) : 0 ≤ extra a b := by
  apply log_nonneg
  exact le_add_of_nonneg_right (by positivity)

theorem tight (a b : ℝ) :
    loss a + loss b = 2 * loss (middle a b) ↔ a = b := by
  rw [penalty]
  constructor
  · intro eq
    by_contra hn
    have ne : rootOdds a ≠ rootOdds b := by
      intro h
      unfold rootOdds at h
      have h' := exp_injective h
      exact hn (by linarith)
    have hh : 0 < extra a b := by
      apply log_pos
      exact lt_add_of_pos_right _ (div_pos (sq_pos_of_ne_zero (sub_ne_zero.mpr ne))
        (by positivity))
    linarith
  · rintro rfl
    simp [extra]

theorem floor (a b : ℝ) (h : a + b ≤ 0) :
    2 * log 2 ≤ loss a + loss b := by
  have m : 0 ≤ -middle a b := by unfold middle; linarith
  have g := Real.exp_le_exp.mpr m
  rw [exp_zero] at g
  have l : log 2 ≤ loss (middle a b) := by
    apply Real.log_le_log (by norm_num)
    linarith
  rw [penalty]
  linarith [extra_nonneg a b]

theorem blind (p q : ℝ) :
    2 * log 2 ≤ loss (p-q) + loss (q-p) :=
  floor _ _ (by linarith)

theorem somewhere (up uq vp vq : ℝ)
    (h : loss (up-vq) + loss (uq-vp) < 2 * log 2) :
    vp < up ∨ vq < uq := by
  by_contra hn
  push_neg at hn
  exact (not_le.mpr h) (floor _ _ (by linarith [hn.1, hn.2]))

theorem each_positive (a b : ℝ) (h : loss a + loss b < log 2) :
    0 < a ∧ 0 < b := by
  have p : ∀ x : ℝ, 0 ≤ loss x :=
    fun x => log_nonneg (le_add_of_nonneg_right (exp_pos _).le)
  have n : ∀ x : ℝ, x ≤ 0 → log 2 ≤ loss x := by
    intro x hx
    have e := Real.exp_le_exp.mpr (show 0 ≤ -x by linarith)
    rw [exp_zero] at e
    apply Real.log_le_log (by norm_num)
    linarith
  constructor
  · by_contra! ha
    linarith [p b, n a ha]
  · by_contra! hb
    linarith [p a, n b hb]

/-- Even unbounded positive margins can give a reversal at question p.
    Both individual choices on the second row are then also incorrect. -/
theorem reversal (m : ℝ) (h : 0 < m) :
    ∃ up uq vp vq : ℝ, up - vq = m ∧ uq - vp = m ∧ up < vp ∧
      0 < up ∧ 0 < uq ∧ 0 < vp ∧ 0 < vq := by
  refine ⟨m+1, 3*m+1, 2*m+1, 1, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;> linarith

end EquiSymbol.CrossedLessons
