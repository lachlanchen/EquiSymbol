import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! Two presentations of a document pair. Query and partner both have
two possible first pages for one field. The other field can only add
nonnegative mass to a four-way softmax denominator. No norm assumptions.
The scale of the logits is 10, as in the learned comparison. -/

noncomputable section
namespace EquiSymbol.PairSight

open Real

variable {J : Type} [Fintype J]

def dot (x y : J → ℝ) : ℝ := ∑ j, x j * y j

def shift (x y : J → ℝ) : ℝ := ∑ j, (x j - y j)^2

def loss (a b u v : ℝ) : ℝ :=
  log (exp a + exp b + exp u + exp v) - a

theorem two_scores (a b u v : ℝ) :
    log 2 + (b-a)/2 ≤ loss a b u v := by
  let m := (a+b)/2
  have h1 := Real.add_one_le_exp (a-m)
  have h2 := Real.add_one_le_exp (b-m)
  have h3 : (2:ℝ) ≤ exp (a-m) + exp (b-m) := by
    dsimp only [m] at h1 h2 ⊢
    linarith
  have hm := mul_le_mul_of_nonneg_right h3 (exp_pos m).le
  rw [add_mul, ← Real.exp_add, ← Real.exp_add, sub_add_cancel, sub_add_cancel] at hm
  have big : 2*exp m ≤ exp a + exp b + exp u + exp v :=
    le_trans hm (by linarith [exp_pos u, exp_pos v])
  have h := Real.log_le_log (mul_pos (by norm_num : (0:ℝ)<2) (exp_pos m)) big
  rw [Real.log_mul (by norm_num) (exp_pos m).ne', Real.log_exp] at h
  dsimp only [m] at h
  unfold loss
  linarith

/-- The two page-role margins share one interaction, scaled by the temperature. -/
def gap (x y s t : J → ℝ) : ℝ := dot x s - dot x t + dot y t - dot y s

/-- Same printed request and direction, pictures exchanged.
The other order is indexed by the page needed first, so s now occupies slot two. -/
def movement (x y s t : J → ℝ) := shift x t + shift y s

theorem movement_bound (x y s t : J → ℝ) :
    2 * gap x y s t ≤ movement x y s t := by
  unfold gap movement dot shift
  rw [← Finset.sum_sub_distrib, ← Finset.sum_add_distrib,
      ← Finset.sum_sub_distrib, Finset.mul_sum, ← Finset.sum_add_distrib]
  apply Finset.sum_le_sum
  intro i _
  nlinarith [sq_nonneg (x i - y i - s i + t i),
    sq_nonneg (x i + y i - s i - t i)]

theorem symmetry (x y s t : J → ℝ) :
    movement x y s t = movement s t x y := by
  have h : ∀ a b : J → ℝ, shift a b = shift b a := by
    intro a b
    exact Finset.sum_congr rfl fun i _ => by ring
  unfold movement
  rw [h x t, h y s, add_comm]

def direction (x y s t : J → ℝ) (neg : Fin 4 → ℝ) : ℝ :=
  loss (10 * dot x s) (10 * dot x t) (neg 0) (neg 1) +
  loss (10 * dot y t) (10 * dot y s) (neg 2) (neg 3)

theorem same_field (x y s t : J → ℝ) (neg : Fin 4 → ℝ) :
    2 * log 2 - (5/2) * movement x y s t ≤ direction x y s t neg := by
  have a := two_scores (10 * dot x s) (10 * dot x t) (neg 0) (neg 1)
  have b := two_scores (10 * dot y t) (10 * dot y s) (neg 2) (neg 3)
  have c := movement_bound x y s t
  unfold gap at c
  unfold direction
  linarith

structure Field (J : Type) where
  x : J → ℝ
  y : J → ℝ
  s : J → ℝ
  t : J → ℝ
  fwd : Fin 4 → ℝ
  rev : Fin 4 → ℝ

def energy (r : Field J) : ℝ := movement r.x r.y r.s r.t
def total (r : Field J) : ℝ :=
  direction r.x r.y r.s r.t r.fwd + direction r.s r.t r.x r.y r.rev

theorem both_orders (r : Field J) : 4 * log 2 - 5 * energy r ≤ total r := by
  have a := same_field r.x r.y r.s r.t r.fwd
  have b := same_field r.s r.t r.x r.y r.rev
  rw [← symmetry] at b
  unfold energy total
  linarith

def objective (a b : Field J) : ℝ := (total a + total b)/8

theorem readout (a b : Field J) :
    (8/5) * (log 2 - objective a b) ≤ energy a + energy b := by
  unfold objective
  linarith [both_orders a, both_orders b]

def blind (r : Field J) : Prop := r.x = r.t ∧ r.y = r.s

theorem zero_motion (r : Field J) (h : blind r) : energy r = 0 := by
  simp [energy, movement, shift, h.1, h.2]

theorem blind_floor (a b : Field J) (ha : blind a) (hb : blind b) :
    log 2 ≤ objective a b := by
  linarith [readout a b, zero_motion a ha, zero_motion b hb]

theorem detected (a b : Field J) (h : objective a b < log 2) :
    ¬ (blind a ∧ blind b) := fun ⟨ha,hb⟩ => not_le_of_gt h (blind_floor a b ha hb)

end EquiSymbol.PairSight
