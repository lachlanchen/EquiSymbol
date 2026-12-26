import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Data.Real.Sqrt
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

/-! How close can two next-mark laws be if the order of two marks changes?
The entries of Side are square roots of probabilities of visible edges.
Two arbitrary edges are distinguished. All remaining edges are kept, so
the certificate never assumes that competing mass vanishes. -/

noncomputable section
namespace EquiSymbol.TwinPrint

open Finset Real

variable {ι : Type} [Fintype ι]

structure Side (I : Type) where
  a : ℝ
  b : ℝ
  rest : I → ℝ

def energy (x : Side ι) := x.a^2 + x.b^2 + ∑ i, (x.rest i)^2
def law (x : Side ι) :=
  0 ≤ x.a ∧ 0 ≤ x.b ∧ (∀ i, 0 ≤ x.rest i) ∧ energy x = 1

def same (x : Side ι) : Side ι := ⟨(x.a+x.b)/2,(x.a+x.b)/2,x.rest⟩

def dot (x y : Side ι) := x.a*y.a + x.b*y.b + ∑ i, x.rest i * y.rest i

def rescale (x : Side ι) (t : ℝ) : Side ι :=
  ⟨x.a/t,x.b/t,fun i => x.rest i/t⟩

theorem residual (x y : Side ι) (t : ℝ) :
    0 ≤ energy x - 2*t*dot x y + t^2 * energy y := by
  have e : (∑ i, (x.rest i-t*y.rest i)^2) =
      (∑ i, (x.rest i)^2) - 2*t*(∑ i, x.rest i*y.rest i) + t^2*(∑ i, (y.rest i)^2) := by
    rw [mul_sum, mul_sum, ← sum_sub_distrib, ← sum_add_distrib]
    apply sum_congr rfl
    intro i _
    ring
  have r : 0 ≤ ∑ i, (x.rest i-t*y.rest i)^2 :=
    sum_nonneg fun _ _ => sq_nonneg _
  rw [e] at r
  unfold energy dot
  nlinarith only [r,sq_nonneg (x.a-t*y.a),sq_nonneg (x.b-t*y.b)]

theorem unit_bound (x y : Side ι) (h : energy y = 1) :
    (dot x y)^2 ≤ energy x := by
  have r := residual x y (dot x y)
  rw [h] at r
  nlinarith only [r]

theorem projected (x : Side ι) :
    energy (same x) = energy x - (x.a-x.b)^2/2 := by
  unfold energy same
  dsimp only
  ring

theorem order_conflict {x y : Side ι} (h : x.b ≤ x.a) (k : y.a ≤ y.b) :
    dot x y ≤ dot (same x) y := by
  unfold dot same
  dsimp only
  nlinarith only [mul_nonneg (sub_nonneg.mpr h) (sub_nonneg.mpr k)]

theorem nonnegative {x y : Side ι} (a : law x) (b : law y) : 0 ≤ dot x y :=
  add_nonneg (add_nonneg (mul_nonneg a.1 b.1) (mul_nonneg a.2.1 b.2.1))
    (sum_nonneg fun i _ => mul_nonneg (a.2.2.1 i) (b.2.2.1 i))

/-- If the rival catches up, this is the largest possible squared overlap. -/
theorem conflict_bound {x y : Side ι} (a : law x) (b : law y)
    (h : x.b ≤ x.a) (k : y.a ≤ y.b) :
    (dot x y)^2 ≤ 1-(x.a-x.b)^2/2 := by
  have z := unit_bound (same x) y b.2.2.2
  rw [projected,a.2.2.2] at z
  have v := order_conflict h k
  have u := nonnegative a b
  have mul := mul_nonneg (sub_nonneg.mpr v)
    (show 0 ≤ dot (same x) y + dot x y by linarith)
  nlinarith only [mul,z]

theorem preserve {x y : Side ι} (a : law x) (b : law y)
    (h : x.b ≤ x.a) (v : 1-(x.a-x.b)^2/2 < (dot x y)^2) :
    y.b < y.a := by
  exact lt_of_not_ge fun k => (not_lt.mpr (conflict_bound a b h k)) v

theorem scale_energy (x : Side ι) (t : ℝ) :
    energy (rescale x t) = energy x / t^2 := by
  unfold energy rescale
  dsimp only
  simp only [div_pow,← sum_div,add_div]

theorem scale_dot (x : Side ι) (t : ℝ) :
    dot x (rescale (same x) t) = energy (same x)/t := by
  unfold dot energy rescale same
  dsimp only
  simp only [← mul_div_assoc,← sum_div,← add_div,sq]
  ring

/-- For every such input there exists a legal second view on the tie plane.
Its overlap attains the upper bound. -/
theorem tight {x : Side ι} (h : law x) :
    ∃ y : Side ι, law y ∧ y.a=y.b ∧ (dot x y)^2 = 1-(x.a-x.b)^2/2 := by
  have e : 0 ≤ ∑ i, x.rest i^2 := sum_nonneg fun _ _ => sq_nonneg _
  have u := h.2.2.2
  have k : 0 < energy (same x) := by
    rw [projected]
    unfold energy at *
    nlinarith only [e,u,mul_nonneg h.1 h.2.1]
  have z := Real.sqrt_pos.mpr k
  have m : 0 ≤ (x.a+x.b)/2 := by linarith [h.1,h.2.1]
  refine ⟨rescale (same x) (√(energy (same x))), ?_, rfl, ?_⟩
  · refine ⟨div_nonneg m z.le,div_nonneg m z.le,
      fun i => div_nonneg (h.2.2.1 i) z.le,?_⟩
    rw [scale_energy,sq_sqrt k.le,div_self k.ne']
  · rw [scale_dot,div_pow,sq_sqrt k.le,sq,mul_div_cancel_right₀ _ k.ne',projected,u]

/-! Effect of the implemented penalty when the first mark has many continuations.
Here p and q are complete action probabilities, P and Q the edge totals,
A the total overlap, and w the corresponding normalized edge mass. -/

def loss (p q A : ℝ) := -(log p + log q)/2 - log A

theorem split {p q P Q A : ℝ} (a : 0 < p) (b : 0 < q) (u : 0 < P)
    (v : 0 < Q) (z : 0 < A) :
    loss p q A = -log (√P * √Q / A) -
      (log (p/P) + log (q/Q))/2 - 2*log A := by
  unfold loss
  have g := Real.sqrt_pos.mpr u
  have h := Real.sqrt_pos.mpr v
  rw [log_div (mul_pos g h).ne' z.ne',log_mul g.ne' h.ne',
    log_sqrt u.le,log_sqrt v.le,log_div a.ne' u.ne',log_div b.ne' v.ne']
  ring

theorem divergence_cost {A : ℝ} (a : 0 < A) (unit : A ≤ 1) :
    1-A ≤ -log A ∧ 0 ≤ -log A := by
  constructor <;> linarith [Real.log_le_sub_one_of_pos a]

/-- Grouping the two component logit gradients recovers the edge discrepancy. -/
theorem conditional_balance {p q r : ℝ} (h : p+q ≠ 0) :
    (p - r*(p/(p+q))) + (q - r*(q/(p+q))) = p+q-r := by
  field_simp
  ring

/-- Varying two leaves within the same physical edge at constant sum
has no effect on the agreement cost. -/
theorem indistinguishable (p q r mass unchanged : ℝ) :
    -log (sqrt ((p+r)+(q-r)) * sqrt mass + unchanged) =
    -log (sqrt (p+q) * sqrt mass + unchanged) := by
  rw [show p+r+(q-r)=p+q by ring]

/-- Without an independent bound on the teacher this regularizer cannot
give a correctness guarantee. The agreed probability at a true edge may
be arbitrarily small. -/
theorem false_agreement {u : ℝ} (low : 0 < u) (high : u < 1/2) :
    let x : Side Empty := ⟨√u, √(1-u), Empty.elim⟩
    law x ∧ dot x x = 1 ∧ x.a < x.b := by
  have k : 0 ≤ 1-u := by linarith
  have a := sq_sqrt low.le
  have b := sq_sqrt k
  dsimp only
  refine ⟨⟨sqrt_nonneg _, sqrt_nonneg _,(fun i => nomatch i), ?_⟩, ?_, ?_⟩
  · simp [energy,a,b]
  · simp [dot, ← sq,a,b]
  · exact Real.sqrt_lt_sqrt low.le (by linarith)

end EquiSymbol.TwinPrint
