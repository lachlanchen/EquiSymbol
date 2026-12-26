import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! What a detector trained with *no* answers can guarantee about both
orders of a question. All variables are conditioned on a fixed batch,
page and deterministic decoder. Indicator variables can also be softened
to scores in [0,1] when their product is the objective. -/
namespace EquiSymbol.PageRhythm
noncomputable section

def choose (score raw moved : ℝ) := if 0 < score then moved else raw
def goal (grid : Bool) (raw moved : ℝ) := if grid then moved else raw
def label (grid : Bool) : ℝ := if grid then 1 else -1

theorem weighted_risk (a b z p : ℝ) (unit : a+b=1) (bias : p=a-b) :
    a*(z-1)^2 + b*(z+1)^2 = 1-p^2 + (z-p)^2 := by
  rw [bias]
  linarith only [congrArg (fun x => x * (z^2+1)) unit]

theorem wrong_sign {z p : ℝ} (h : z*p ≤ 0) :
    p^2 ≤ (z-p)^2 := by nlinarith [sq_nonneg z]

theorem class_regret {z p : ℝ} (h : z*p ≤ 0) (r : ℝ) (hr : 0 ≤ r)
    (limit : (z-p)^2 ≤ r^2) : -r ≤ p ∧ p ≤ r := by
  have q := (wrong_sign h).trans limit
  constructor <;> nlinarith

theorem same_route (grid : Bool) {z : ℝ} (h : (z-label grid)^2 < 1) (a b : ℝ) :
    choose z a b = goal grid a b := by
  cases grid
  · have u : ¬0 < z := by
      unfold label at h
      simp only [Bool.false_eq_true, ↓reduceIte] at h
      nlinarith [sq_nonneg z]
    simp [choose,u,goal]
  · have u : 0 < z := by
      unfold label at h
      simp only [↓reduceIte] at h
      nlinarith [sq_nonneg z]
    simp [choose,u,goal]

def unit (x : ℝ) := 0 ≤ x ∧ x ≤ 1

theorem risk (grid : Bool) (z : ℝ) {a b : ℝ} (ha : unit a) (hb : unit b) :
    goal grid a b - choose z a b ≤ (z-label grid)^2 := by
  by_cases h : (z-label grid)^2 < 1
  · rw [same_route grid h, sub_self]
    exact sq_nonneg _
  · unfold choose goal
    unfold unit at *
    split <;> split <;> linarith

theorem reading_loss (grid : Bool) (x y : ℝ) {a b c d : ℝ}
    (ha : unit a) (hb : unit b) (hc : unit c) (hd : unit d) :
    goal grid a b * goal grid c d - choose x a b * choose y c d ≤
      (x-label grid)^2 + (y-label grid)^2 := by
  have e : unit (goal grid c d) := by unfold goal; split <;> assumption
  have f : unit (choose x a b) := by unfold choose; split <;> assumption
  have g := mul_le_mul_of_nonneg_right (risk grid x ha hb) e.1
  have h := mul_le_mul_of_nonneg_left (risk grid y hc hd) f.1
  have i := mul_le_mul_of_nonneg_left e.2 (sq_nonneg (x-label grid))
  have j := mul_le_mul_of_nonneg_right f.2 (sq_nonneg (y-label grid))
  linarith

variable {I : Type*}

theorem aggregate (s : Finset I) (w x y a b c d : I → ℝ) (grid : I → Bool)
    (hw : ∀ i ∈ s, 0 ≤ w i)
    (valid : ∀ i ∈ s, unit (a i) ∧ unit (b i) ∧ unit (c i) ∧ unit (d i)) :
    (∑ i ∈ s, w i * goal (grid i) (a i) (b i) * goal (grid i) (c i) (d i)) -
      (∑ i ∈ s, w i * choose (x i) (a i) (b i) * choose (y i) (c i) (d i)) ≤
      ∑ i ∈ s, w i * ((x i-label (grid i))^2 + (y i-label (grid i))^2) := by
  rw [← Finset.sum_sub_distrib]
  apply Finset.sum_le_sum
  intro i hi
  obtain ⟨ha,hb,hc,hd⟩ := valid i hi
  rw [mul_assoc,mul_assoc,← mul_sub]
  exact mul_le_mul_of_nonneg_left (reading_loss (grid i) (x i) (y i) ha hb hc hd) (hw i hi)

theorem sharp :
    goal true 0 1 * goal true 1 1 - choose 0 0 1 * choose 1 1 1 =
      ((0:ℝ)-label true)^2 + ((1:ℝ)-label true)^2 := by
  simp [goal,choose,label]

/-- A perfect visual decision can still be wrong for the reading task. -/
theorem separation :
    ((1:ℝ)-label true)^2 = 0 ∧
    choose 1 1 0 * choose 1 1 0 < (1:ℝ)*1 := by simp [label,choose]

end
end EquiSymbol.PageRhythm
