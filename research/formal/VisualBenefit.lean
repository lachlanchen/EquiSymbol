import Mathlib.Data.Real.Basic
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! Single-pass selection under a prediction cost. The input to the
regression can be an arbitrary fixed real matrix, including zero rows. -/

noncomputable section
namespace EquiSymbol.VisualBenefit

def realized (y s c : ℝ) := if c < s then y-c else 0
def regret (y s c : ℝ) := max 0 (y-c) - realized y s c

theorem gap (y s c : ℝ) :
    0 ≤ regret y s c ∧ regret y s c ≤ |y-s| := by
  unfold regret realized
  have l := le_abs_self (y-s)
  have r := neg_le_abs (y-s)
  by_cases a : c < s
  · rw [if_pos a]
    constructor
    · exact sub_nonneg.mpr (le_max_right _ _)
    · exact sub_le_iff_le_add.mpr (max_le (by linarith) (by linarith))
  · rw [if_neg a, sub_zero]
    exact ⟨le_max_left _ _, max_le (abs_nonneg _) (by linarith)⟩

theorem stable {y s c : ℝ} (h : |y-s| < |y-c|) : regret y s c = 0 := by
  unfold regret realized
  rcases le_total y c with lo | hi
  · rw [abs_of_nonpos (sub_nonpos.mpr lo)] at h
    rw [max_eq_left (sub_nonpos.mpr lo), if_neg (by linarith [neg_le_abs (y-s)])]
    ring
  · rw [abs_of_nonneg (sub_nonneg.mpr hi)] at h
    rw [max_eq_right (sub_nonneg.mpr hi), if_pos (by linarith [le_abs_self (y-s)])]
    ring

theorem squared_margin {y s c m : ℝ} (hm : m ≤ |y-c|) :
    m * regret y s c ≤ (y-s)^2 := by
  by_cases h : |y-s| < |y-c|
  · rw [stable h, mul_zero]
    exact sq_nonneg _
  · have t := gap y s c
    calc
      _ ≤ |y-s| * |y-s| := mul_le_mul (hm.trans (le_of_not_gt h)) t.2 t.1 (abs_nonneg _)
      _ = _ := by rw [← sq, sq_abs]

/- Batch behavior and standalone service can disagree. A signed execution
difference at the selected action has to be paid separately. -/
theorem executed {y s c m e actual : ℝ}
    (h : realized y s c - e ≤ actual) (hm : m ≤ |y-c|) (hp : 0 ≤ m) :
    m * (max 0 (y-c) - actual) ≤ (y-s)^2 + m*e := by
  have key := squared_margin (y := y) (s := s) hm
  unfold regret at key
  nlinarith [mul_le_mul_of_nonneg_left h hp]

variable {I J : Type} [Fintype I] [Fintype J]

theorem collection (y s err out : I → ℝ) (c m : ℝ) (hp : 0 ≤ m)
    (h : ∀ i, realized (y i) (s i) c - err i ≤ out i)
    (hm : ∀ i, m ≤ |y i-c|) :
    m * (∑ i, (max 0 (y i-c) - out i)) ≤
          (∑ i, (y i-s i)^2) + m * ∑ i, err i := by
  rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
  exact Finset.sum_le_sum fun i _ => executed (h i) (hm i) hp

def dot (x w : J → ℝ) := ∑ j, x j * w j
def normSq (x : J → ℝ) := dot x x

theorem expand (x d : J → ℝ) :
    normSq (fun j => x j + d j) = normSq x + normSq d + 2 * dot x d := by
  unfold normSq dot
  rw [Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl fun j _ => by ring

theorem norm_nonneg (x : J → ℝ) : 0 ≤ normSq x :=
  Finset.sum_nonneg fun i _ => mul_self_nonneg (x i)

def residual (X : I → J → ℝ) (y : I → ℝ) (w : J → ℝ) (a : ℝ) (i : I) :=
  dot (X i) w + a - y i

def obj (X : I → J → ℝ) (y : I → ℝ) (w : J → ℝ) (a : ℝ) :=
  normSq (residual X y w a) + normSq w

theorem orthogonal (X : I → J → ℝ) (r : I → ℝ) (w : J → ℝ)
    (ha : ∑ i, r i = 0)
    (hw : ∀ j, ∑ i, r i * X i j = -w j) (d : J → ℝ) (t : ℝ) :
    dot r (fun i => dot (X i) d + t) = -dot w d := by
  unfold dot
  simp only [mul_add, Finset.sum_add_distrib, Finset.mul_sum, ← Finset.sum_mul,
    ha, zero_mul, add_zero]
  rw [Finset.sum_comm, ← Finset.sum_neg_distrib]
  apply Finset.sum_congr rfl
  intro j _
  simp only [← mul_assoc, ← Finset.sum_mul, hw, neg_mul]

theorem objective_gap (X : I → J → ℝ) (y : I → ℝ) (w : J → ℝ) (a : ℝ)
    (ha : ∑ i, residual X y w a i = 0)
    (hw : ∀ j, ∑ i, residual X y w a i * X i j = -w j)
    (d : J → ℝ) (t : ℝ) :
    obj X y (fun j => w j + d j) (a+t) =
    obj X y w a + normSq d + normSq (fun i => dot (X i) d + t) := by
  have h : residual X y (fun j => w j + d j) (a+t) =
      fun i => residual X y w a i + (dot (X i) d + t) := by
    funext i
    unfold residual dot
    simp only [mul_add, Finset.sum_add_distrib]
    ring
  unfold obj
  rw [h, expand, expand w d, orthogonal X _ w ha hw d t]
  ring

theorem minimum (X : I → J → ℝ) (y : I → ℝ) (w : J → ℝ) (a : ℝ)
    (ha : ∑ i, residual X y w a i = 0)
    (hw : ∀ j, ∑ i, residual X y w a i * X i j = -w j)
    (d : J → ℝ) (t : ℝ) :
    obj X y w a ≤ obj X y (fun j => w j + d j) (a+t) := by
  rw [objective_gap X y w a ha hw]
  exact le_trans (le_add_of_nonneg_right (norm_nonneg d))
    (le_add_of_nonneg_right (norm_nonneg _))

end EquiSymbol.VisualBenefit
