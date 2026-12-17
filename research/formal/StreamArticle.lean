import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.BigOperators.Ring
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith

/-!
How to give overlapping views one distribution over physical positions.

The first section assumes a partition of unity on the incidence matrix,
so that m copies of an event can each carry weight 1/m. The second section
bounds the loss of an answer set even if some views contain no correct entry.
Finally we derive a global finite-residual bound for the fitted linear gate
on questions with different numbers of views.
-/

noncomputable section
namespace EquiSymbol.Article
open Finset

variable {W I : Type*} [Fintype W] [Fintype I]

def mix (g : W → ℝ) (p : W → I → ℝ) (i : I) : ℝ :=
  ∑ w, g w * p w i

theorem normalized (g : W → ℝ) (p : W → I → ℝ)
    (hg : ∑ w, g w = 1) (hp : ∀ w, ∑ i, p w i = 1) :
    ∑ i, mix g p i = 1 := by
  unfold mix
  rw [sum_comm]
  simp_rw [← mul_sum, hp, mul_one]
  exact hg

/-- Overlap should have no preference over the rest of a blank page. -/
theorem neutral (r : W → I → ℝ) (a : W → ℝ)
    (row : ∀ w, a w = ∑ i, r w i) (pos : ∀ w, 0 < a w)
    (cover : ∀ i, ∑ w, r w i = 1) (i : I) :
    mix (fun w => a w / (∑ j, a j)) (fun w e => r w e / a w) i =
      1 / (Fintype.card I : ℝ) := by
  have total : ∑ w, a w = (Fintype.card I : ℝ) := by
    simp_rw [row]
    rw [sum_comm]
    simp [cover]
  unfold mix
  rw [total]
  have f (w : W) : a w / (Fintype.card I : ℝ) * (r w i / a w) =
      r w i / Fintype.card I := by
    rw [div_mul_div_comm, mul_comm (a w) (r w i)]
    exact mul_div_mul_right _ _ (pos w).ne'
  simp_rw [f]
  rw [← sum_div, cover]

/-- Nonnegative target weights. Zero windows need no artificial positive label. -/
theorem log_bound (x y : ℝ) (hx : 0 ≤ x) (hy : 0 ≤ y)
    (h : 0 < x → 0 < y) :
    x - y ≤ x * (Real.log x - Real.log y) := by
  rcases hx.eq_or_lt with e|a
  · rw [← e, zero_mul]
    linarith
  have b := h a
  have l := mul_le_mul_of_nonneg_left
    (Real.log_le_sub_one_of_pos (div_pos b a)) a.le
  rw [Real.log_div b.ne' a.ne', mul_sub, mul_sub, mul_div_cancel₀ _ a.ne'] at l
  rw [mul_sub]
  linarith

/-- h w is the probability of any correct region given window w. Only
the last sum in the bound depends on the learned gate g. -/
theorem answer_bound (t g h : W → ℝ)
    (ht : ∀ w, 0 ≤ t w) (mt : ∑ w, t w = 1)
    (gh : ∀ w, 0 < g w) (hn : ∀ w, 0 ≤ h w)
    (support : ∀ w, 0 < t w → 0 < h w)
    (pos : 0 < ∑ w, g w * h w) :
    -Real.log (∑ w, g w * h w) ≤
      (∑ w, t w * (Real.log (t w) - Real.log (h w))) -
      ∑ w, t w * Real.log (g w) := by
  let z := ∑ w, g w * h w
  have one (w : W) :
      t w - g w * h w / z ≤ t w * (Real.log (t w) - Real.log (h w)) -
          t w * Real.log (g w) + t w * Real.log z := by
    rcases (ht w).eq_or_lt with e|a
    · rw [← e]
      have : 0 ≤ g w * h w / z := div_nonneg (mul_nonneg (gh w).le (hn w)) pos.le
      simp only [zero_mul]
      linarith
    have b := mul_pos (gh w) (support w a)
    have l := log_bound _ _ a.le (div_pos b pos).le (fun _ => div_pos b pos)
    rw [Real.log_div b.ne' pos.ne', Real.log_mul (gh w).ne' (support w a).ne'] at l
    dsimp [z]
    linarith
  have all := sum_le_sum (s := univ) (fun w _ => one w)
  rw [sum_sub_distrib, ← sum_div, mt, show (∑ w, g w * h w) / z = 1 from
    div_self pos.ne', sum_add_distrib, sum_sub_distrib, ← sum_mul, mt, one_mul] at all
  dsimp [z] at all
  linarith

variable [Nonempty W]

def partition (s : W → ℝ) : ℝ := ∑ w, Real.exp (s w)
def gate (s : W → ℝ) (w : W) := Real.exp (s w) / partition s

theorem partition_pos (s : W → ℝ) : 0 < partition s :=
  sum_pos (fun w _ => Real.exp_pos (s w)) univ_nonempty

theorem gate_sum (s : W → ℝ) : ∑ w, gate s w = 1 := by
  unfold gate
  rw [← sum_div]
  exact div_self (partition_pos s).ne'

omit [Nonempty W] in
/-- An additive offset cannot affect this law. Apply within each local
field including the -log m correction, or across all window scores. -/
theorem shift (s : W → ℝ) (c : ℝ) :
    gate (fun w => s w + c) = gate s := by
  funext w
  unfold gate partition
  simp_rw [Real.exp_add, ← sum_mul]
  exact mul_div_mul_right _ _ (Real.exp_pos c).ne'

theorem log_gate (s : W → ℝ) (w : W) :
    Real.log (gate s w) = s w - Real.log (partition s) := by
  rw [gate,Real.log_div (Real.exp_pos _).ne' (partition_pos s).ne', Real.log_exp]

/-- A finite supporting plane for cross entropy at any point. -/
theorem tangent (t s y : W → ℝ) (mt : ∑ i, t i = 1) :
    (∑ i, (gate s i - t i) * (y i - s i)) ≤
      (∑ i, t i * Real.log (gate s i)) - ∑ i, t i * Real.log (gate y i) := by
  let c := Real.log (partition y) - Real.log (partition s)
  have one (i : W) :
      (gate s i - t i) * (y i - s i) ≤ t i * Real.log (gate s i) -
        t i * Real.log (gate y i) + (gate y i - gate s i) + (gate s i - t i) * c := by
    have pos (u : W → ℝ) := div_pos (Real.exp_pos (u i)) (partition_pos u)
    have l := log_bound (gate s i) (gate y i) (pos s).le (pos y).le (fun _ => pos y)
    rw [log_gate, log_gate] at l ⊢
    dsimp [c]
    linarith
  have all := sum_le_sum (s:=univ) (fun i _ => one i)
  rw [sum_add_distrib, sum_add_distrib, sum_sub_distrib, sum_sub_distrib, ← sum_mul,
      sum_sub_distrib, gate_sum, gate_sum, mt] at all
  linarith

def plane (a : W → ℝ) (x : W → I → ℝ) (v : I → ℝ) (w : W) :=
  a w + ∑ i, x w i * v i

def direction (t a : W → ℝ) (x : W → I → ℝ) (v : I → ℝ) (i : I) :=
  ∑ w, (gate (plane a x v) w - t w) * x w i

def loss (t a : W → ℝ) (x : W → I → ℝ) (v : I → ℝ) :=
  -(∑ w, t w * Real.log (gate (plane a x v) w))

/-- The same feature coefficients are shared by every view of this question. -/
theorem affine_tangent (t a : W → ℝ) (x : W → I → ℝ) (v u : I → ℝ)
    (mass : ∑ w, t w = 1) :
    (∑ i, direction t a x v i * (u i - v i)) ≤
      loss t a x u - loss t a x v := by
  have diff (w : W) : plane a x u w - plane a x v w =
      ∑ i, x w i * (u i - v i) := by
    simp [plane, mul_sub, sum_sub_distrib]
  have h := tangent t (plane a x v) (plane a x u) mass
  simp_rw [diff, mul_sum] at h
  unfold direction loss
  simp_rw [sum_mul, mul_assoc]
  rw [sum_comm]
  linarith

variable {D : Type*} [Fintype D]

/-- Positive combinations include the uniform average. The view count can
vary across examples because the local gate is eliminated before summing. -/
theorem aggregate (z : D → ℝ) (L : D → (I → ℝ) → ℝ) (F : D → I → ℝ)
    (v u : I → ℝ) (positive : ∀ d, 0 ≤ z d)
    (local_support : ∀ d, (∑ i, F d i * (u i - v i)) ≤ L d u - L d v) :
    (∑ i, (∑ d, z d * F d i) * (u i - v i)) ≤
      (∑ d, z d * L d u) - ∑ d, z d * L d v := by
  have bound := sum_le_sum (s := univ) (fun d _ =>
    mul_le_mul_of_nonneg_left (local_support d) (positive d))
  simp_rw [mul_sub (z _) (L _ _) (L _ _), sum_sub_distrib, mul_sum] at bound
  simp_rw [sum_mul,mul_assoc]
  rw [sum_comm]
  exact bound

/-- For the precise 0.005 penalty in the fit, complete the square. -/
theorem residual (L : (I → ℝ) → ℝ) (F v u : I → ℝ)
    (support : (∑ i, F i * (u i - v i)) ≤ L u - L v) :
    L v + (∑ i, v i ^ 2) / 200 ≤
      L u + (∑ i, u i ^ 2) / 200 + 50 * ∑ i, (F i + v i / 100) ^ 2 := by
  have cell (i : I) :
      v i ^ 2 / 200 ≤ F i * (u i - v i) + u i ^ 2 / 200 +
        50 * (F i + v i / 100) ^ 2 := by
    nlinarith [sq_nonneg (u i + 100 * F i)]
  have h := sum_le_sum (s := univ) (fun i _ => cell i)
  rw [sum_add_distrib, sum_add_distrib, ← sum_div, ← sum_div, ← mul_sum] at h
  linarith

/-- A single bound on the production vector against every alternative
linear gate, including the zero gate, with no shared-count assumption. -/
theorem dataset (V : D → Type*) [∀ d, Fintype (V d)] [∀ d, Nonempty (V d)]
    (z : D → ℝ) (t a : ∀ d, V d → ℝ) (x : ∀ d, V d → I → ℝ) (v u : I → ℝ)
    (positive : ∀ d, 0 ≤ z d) (mass : ∀ d, ∑ w, t d w = 1) :
    (∑ d, z d * loss (t d) (a d) (x d) v) + (∑ i, v i ^ 2) / 200 ≤
      (∑ d, z d * loss (t d) (a d) (x d) u) + (∑ i, u i ^ 2) / 200 +
      50 * ∑ i, ((∑ d, z d * direction (t d) (a d) (x d) v i) + v i / 100) ^ 2 := by
  exact residual (fun w => ∑ d, z d * loss (t d) (a d) (x d) w)
    (fun i => ∑ d, z d * direction (t d) (a d) (x d) v i) v u
    (aggregate z (fun d => loss (t d) (a d) (x d))
      (fun d => direction (t d) (a d) (x d) v) v u positive (fun d =>
      affine_tangent (t d) (a d) (x d) v u (mass d)))

end EquiSymbol.Article
