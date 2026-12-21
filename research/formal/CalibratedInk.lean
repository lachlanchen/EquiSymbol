import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Data.Real.Sqrt
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.LinearCombination

/-!
Forecasting the beginning of a visible action. Each coordinate is a physical
prefix event at one resolution. At full resolution the events are singletons.
The target may depend on an observed next action and on another view.

The first argument of score is forecast mass. The second is target mass.
-/

noncomputable section
namespace EquiSymbol.CalibratedInk

open Finset Real

variable {I J : Type}

def score (q r : ℝ) : ℝ := q * √q / 3 - r * √q

def shift (p m q : ℝ) : ℝ := score q m - score p m

def error (p m : ℝ) : ℝ := |m - p| * √|m - p|

theorem mean_target (s : Finset I) (w r : I → ℝ) (hw : ∑ i ∈ s, w i = 1)
    (p q : ℝ) :
    (∑ i ∈ s, w i * shift p (r i) q) = shift p (∑ i ∈ s, w i * r i) q := by
  have h : ∀ u : ℝ, (∑ i ∈ s, w i * score u (r i)) = score u (∑ i ∈ s, w i * r i) := by
    intro u
    simp only [score, mul_sub, sum_sub_distrib]
    rw [← sum_mul, hw, one_mul, sum_mul]
    simp only [mul_assoc]
  simp only [shift, mul_sub, sum_sub_distrib]
  rw [h, h]

theorem mixture_target (s : Finset I) (w y t : I → ℝ) (a p : ℝ)
    (hy : ∑ i ∈ s, w i * y i = p) (ht : ∑ i ∈ s, w i * t i = p) :
    (∑ i ∈ s, w i * (a*y i + (1-a)*t i)) = p := by
  calc
    _ = ∑ i ∈ s, (a * (w i * y i) + (1-a) * (w i * t i)) := by
      apply sum_congr rfl
      intro i _
      ring
    _ = p := by rw [sum_add_distrib, ← mul_sum, ← mul_sum, hy, ht]; ring

/-- The expected regret is a square with a nonnegative weight, even at a zero. -/
theorem factor {p q : ℝ} (hp : 0 ≤ p) (hq : 0 ≤ q) :
    shift p p q = (√q - √p)^2 * (√q + 2*√p) / 3 := by
  unfold shift score
  have a := sq_sqrt hp
  have b := sq_sqrt hq
  linear_combination (√q / 3) * (-b) + (√q - 2*√p/3) * a

theorem root_bound {u v : ℝ} (hu : 0 ≤ u) (hv : 0 ≤ v) (au : u ≤ 1) (av : v ≤ 1) :
    3*(u+v)^2 ≤ 4*(u+2*v) := by
  have x := sub_nonneg.mpr au
  have y := sub_nonneg.mpr av
  linarith only [mul_nonneg hu x, mul_nonneg hv y, mul_nonneg hu y, mul_nonneg hv x]

theorem quadratic {p q : ℝ} (hp : p ∈ Set.Icc (0:ℝ) 1) (hq : q ∈ Set.Icc (0:ℝ) 1) :
    (q-p)^2 ≤ 4 * shift p p q := by
  have low := root_bound (sqrt_nonneg q) (sqrt_nonneg p)
    (sqrt_le_one.mpr hq.2) (sqrt_le_one.mpr hp.2)
  have k := mul_le_mul_of_nonneg_left low (sq_nonneg (√q - √p))
  rw [factor hp.1 hq.1]
  have d : q-p = (√q - √p)*(√q + √p) := by
    linarith [sq_sqrt hq.1,sq_sqrt hp.1]
  rw [d, mul_pow]
  linarith only [k]

theorem unique {p q : ℝ} (hp : p ∈ Set.Icc (0:ℝ) 1) (hq : q ∈ Set.Icc (0:ℝ) 1) :
    shift p p q ≤ 0 ↔ q = p := by
  constructor
  · intro bad
    have h : (q-p)^2 = 0 := le_antisymm (by linarith [quadratic hp hq]) (sq_nonneg _)
    exact sub_eq_zero.mp (sq_eq_zero_iff.mp h)
  · intro h
    simp [shift, h]

/-- Scalar Young bound, without division by a possibly vanishing event mass. -/
theorem cubic_bound {x y : ℝ} (hx : 0 ≤ x) (hy : 0 ≤ y) :
    x * y^2 ≤ x^3 / 6 + y^3 := by
  rcases le_total y x with a | a
  · linarith only [mul_nonneg (sq_nonneg (x-3*y/2)) (show 0 ≤ x+3*y by linarith),
      mul_nonneg (sq_nonneg y) (sub_nonneg.mpr a)]
  · linarith only [mul_nonneg (sq_nonneg x) hx, mul_nonneg (sq_nonneg y) (sub_nonneg.mpr a)]

/-- How much a biased mean target can reduce the advantage of the correct law. -/
theorem imperfect {p m q : ℝ} (hp : p ∈ Set.Icc (0:ℝ) 1) (hq : q ∈ Set.Icc (0:ℝ) 1) :
    (q-p)^2 ≤ 8 * (shift p m q + error p m) := by
  have lin : shift p m q = shift p p q - (√q - √p)*(m-p) := by unfold shift score; ring
  have d := cubic_bound (abs_nonneg (√q - √p)) (sqrt_nonneg |m-p|)
  rw [show (√|m-p|)^3 = (√|m-p|)^2 * √|m-p| by ring, sq_sqrt (abs_nonneg _)] at d
  have e : (√q-√p)*(m-p) ≤ |√q-√p| * |m-p| :=
    by rw [← abs_mul]; exact le_abs_self _
  have h : |√q-√p| ≤ √q+2*√p := by
    rw [abs_le]
    constructor <;> linarith [sqrt_nonneg p,sqrt_nonneg q]
  have z : |√q-√p|^3 ≤ 3 * shift p p q := by
    rw [factor hp.1 hq.1]
    rw [show |√q-√p|^3 = |√q-√p|^2 * |√q-√p| by ring, sq_abs]
    linarith only [mul_le_mul_of_nonneg_left h (sq_nonneg (√q-√p))]
  unfold error
  linarith only [d,e,z,lin,quadratic hp hq]


/-- Slots are all pairs of resolution and group. One of the four
    resolutions contains all the individual actions and stops. -/
def auxiliary (s : Finset I) (p m q : I → ℝ) :=
  (∑ i ∈ s, shift (p i) (m i) (q i)) / 4

def uncertainty (s : Finset I) (p m : I → ℝ) :=
  (∑ i ∈ s, error (p i) (m i)) / 4

theorem population (s : Finset I) (samples : Finset J) (p q : I → ℝ) (w : J → ℝ)
    (r : J → I → ℝ) (hw : ∑ j ∈ samples, w j = 1) :
    (∑ j ∈ samples, w j * auxiliary s p (r j) q) =
      auxiliary s p (fun i => ∑ j ∈ samples, w j * r j i) q := by
  unfold auxiliary
  simp only [← mul_div_assoc, mul_sum]
  rw [← sum_div, sum_comm]
  exact congrArg (fun z : ℝ => z/4)
    (sum_congr rfl (fun i _ => mean_target samples w (fun j => r j i) hw (p i) (q i)))

theorem total_regret (s : Finset I) (p q : I → ℝ)
    (hp : ∀ i ∈ s, p i ∈ Set.Icc (0:ℝ) 1)
    (hq : ∀ i ∈ s, q i ∈ Set.Icc (0:ℝ) 1) :
    (∑ i ∈ s, (q i - p i)^2) ≤ 16 * auxiliary s p p q := by
  have k := sum_le_sum (s:=s) (fun i h => quadratic (hp i h) (hq i h))
  rw [← mul_sum] at k
  unfold auxiliary
  linarith only [k]

theorem total_robust (s : Finset I) (p m q : I → ℝ)
    (hp : ∀ i ∈ s, p i ∈ Set.Icc (0:ℝ) 1)
    (hq : ∀ i ∈ s, q i ∈ Set.Icc (0:ℝ) 1) :
    (∑ i ∈ s, (q i - p i)^2) ≤ 32 * (auxiliary s p m q + uncertainty s p m) := by
  have k := sum_le_sum (s:=s) (fun i h => imperfect (m:=m i) (hp i h) (hq i h))
  rw [← mul_sum, sum_add_distrib] at k
  unfold auxiliary uncertainty
  linarith only [k]

theorem strictly_proper (s : Finset I) (p q : I → ℝ)
    (hp : ∀ i ∈ s, p i ∈ Set.Icc (0:ℝ) 1)
    (hq : ∀ i ∈ s, q i ∈ Set.Icc (0:ℝ) 1) :
    auxiliary s p p q ≤ 0 ↔ ∀ i ∈ s, q i = p i := by
  constructor
  · intro h i hi
    have k := single_le_sum (f:=fun j => (q j - p j)^2)
      (fun j _ => sq_nonneg _) hi
    change (q i-p i)^2 ≤ ∑ j ∈ s, (q j-p j)^2 at k
    have b : (q i - p i)^2 = 0 :=
      le_antisymm (k.trans ((total_regret s p q hp hq).trans (by linarith))) (sq_nonneg _)
    exact sub_eq_zero.mp (sq_eq_zero_iff.mp b)
  · intro eq
    have e : ∑ i ∈ s, shift (p i) (p i) (q i) = 0 :=
      sum_eq_zero (fun i hi => by simp [eq i hi, shift])
    simp [auxiliary, e]

theorem wrong_order (s : Finset I) (p q : I → ℝ) {i j : I}
    (hi : i ∈ s) (hj : j ∈ s) (win : p j < p i) (lose : q i ≤ q j) :
    (p i - p j)^2 ≤ 2 * ∑ l ∈ s, (q l - p l)^2 := by
  classical
  have diff : i ≠ j := by intro h; rw [h] at win; exact lt_irrefl _ win
  have inc : ({i,j} : Finset I) ⊆ s := by
    intro l hl
    simp only [mem_insert,mem_singleton] at hl
    rcases hl with rfl|rfl
    · exact hi
    · exact hj
  have k := sum_le_sum_of_subset_of_nonneg (f:=fun l => (q l - p l)^2)
      inc (fun l _ _ => sq_nonneg _)
  rw [sum_pair diff] at k
  have b : (p i - p j)^2 ≤ (p i - q i + (q j - p j))^2 :=
    sq_le_sq' (by linarith) (by linarith)
  linarith only [k,b,sq_nonneg (p i - q i - (q j - p j))]

/-- A deterministic writing decision is stable even under a shifted teacher
    if the sum of excess risk and the moment of the shift is small enough. -/
theorem keep_winner (s : Finset I) (p m q : I → ℝ)
    (hp : ∀ i ∈ s, p i ∈ Set.Icc (0:ℝ) 1)
    (hq : ∀ i ∈ s, q i ∈ Set.Icc (0:ℝ) 1)
    {i j : I} (hi : i ∈ s) (hj : j ∈ s) (win : p j < p i)
    (budget : 64 * (auxiliary s p m q + uncertainty s p m) < (p i - p j)^2) :
    q j < q i := by
  apply lt_of_not_ge
  intro bad
  linarith only [budget,total_robust s p m q hp hq,wrong_order s p q hi hj win bad]

/- Three actions. The last two share the first four marks, the first
   has a different initial mark. The typed teacher returns the exact
   probability law (334,333,333)/1000 on every draw. -/
def affinityWeight (p : ℝ) : ℝ :=
  p * √(3/5 + 2/5*p) + (1-p)*√(2/5*p)

def biased (a b c : ℝ) :=
  -(334/1000) * log a - 333/1000 * log b - 333/1000 * log c +
    1 - affinityWeight (334/1000)*√a -
    3/4 * affinityWeight (666/1000)*√(b+c) -
    1/4 * affinityWeight (333/1000)*(√b+√c)

theorem swap_equal (a b c : ℝ) : biased a b c = biased a c b := by
  unfold biased
  rw [add_comm c b, add_comm (√c) (√b)]
  ring

theorem cost_bounds :
    affinityWeight (334/1000) ≤ 530/1000 ∧
    527/1000 ≤ affinityWeight (333/1000) ∧
    791/1000 ≤ affinityWeight (666/1000) := by
  have up1 : √(3/5 + 2/5*(334/1000:ℝ)) ≤ 857/1000 := sqrt_le_iff.mpr (by norm_num)
  have up2 : √(2/5*(334/1000:ℝ)) ≤ 366/1000 := sqrt_le_iff.mpr (by norm_num)
  have lo1 : 856/1000 ≤ √(3/5 + 2/5*(333/1000:ℝ)) := le_sqrt_of_sq_le (by norm_num)
  have lo2 : 364/1000 ≤ √(2/5*(333/1000:ℝ)) := le_sqrt_of_sq_le (by norm_num)
  have lo3 : 930/1000 ≤ √(3/5 + 2/5*(666/1000:ℝ)) := le_sqrt_of_sq_le (by norm_num)
  have lo4 : 516/1000 ≤ √(2/5*(666/1000:ℝ)) := le_sqrt_of_sq_le (by norm_num)
  unfold affinityWeight
  refine ⟨?_,?_,?_⟩
  · linarith only [up1, up2]
  · linarith only [lo1, lo2]
  · linarith only [lo3, lo4]

theorem log_control {x y : ℝ} (hx : 0 < x) (hy : 0 < y) :
    y * (log x - log y) ≤ x-y := by
  have L := mul_le_mul_of_nonneg_left (log_le_sub_one_of_pos (div_pos hx hy)) hy.le
  rw [log_div hx.ne' hy.ne', mul_sub y (_ / _), mul_div_cancel₀ _ hy.ne'] at L
  linarith only [L]

theorem above {x y lo : ℝ} (hx : 0 < x) (hy : 0 < y) (order : y ≤ x)
    (h : lo ≤ y) :
    lo * (log x - log y) ≤ x-y :=
  le_trans (mul_le_mul_of_nonneg_right h
    (sub_nonneg.mpr (log_le_log hy order))) (log_control hx hy)

theorem below {x y hi : ℝ} (hx : 0 < x) (hy : 0 < y) (order : y ≤ x)
    (h : x ≤ hi) :
    x-y ≤ hi * (log x - log y) := by
  have k := mul_le_mul_of_nonneg_right h
    (sub_nonneg.mpr (log_le_log hy order))
  linarith only [k,log_control hy hx]

theorem sqrt_above {x y lo : ℝ} (hy : 0 ≤ y) (order : y ≤ x)
    (h : lo ≤ √y) :
    2*lo * (√x - √y) ≤ x-y := by
  have z := sqrt_le_sqrt order
  have k := mul_le_mul_of_nonneg_right
    (show 2*lo ≤ √x + √y by linarith) (sub_nonneg.mpr z)
  linarith only [k,sq_sqrt hy,sq_sqrt (hy.trans order)]

theorem sqrt_below {x y hi : ℝ} (hy : 0 ≤ y) (order : y ≤ x)
    (h : √x ≤ hi) :
    x-y ≤ 2*hi * (√x - √y) := by
  have z := sqrt_le_sqrt order
  have k := mul_le_mul_of_nonneg_right
    (show √x + √y ≤ 2*hi by linarith) (sub_nonneg.mpr z)
  linarith only [k,sq_sqrt hy,sq_sqrt (hy.trans order)]

/-- Explicit descent step, including the original logarithmic loss.
    No numerical solver or premise of stationarity is used. -/
theorem change_law {a b c : ℝ} (large : 1/3 ≤ a) (small : b ≤ 1/3)
    (hb : 0 < b) (hc : 0 < c) (unit : a+b+c = 1) :
    biased (a-1/10000) (b+1/10000) c < biased a b c := by
  have after : 0 < a - 1/10000 := by linarith
  have before : 0 < a := by linarith
  have down : a - 1/10000 ≤ a := by linarith
  have up : b ≤ b + 1/10000 := by linarith
  have pair : b+c ≤ b+1/10000+c := by linarith
  have la := above before after down (show 1/3 - 1/10000 ≤ a-1/10000 by linarith)
  have lb := below (lt_of_lt_of_le hb up) hb up
    (show b+1/10000 ≤ 1/3 + 1/10000 by linarith)
  have ra : 577/1000 ≤ √(a-1/10000) := le_sqrt_of_sq_le (by linarith)
  have rb : √(b+1/10000) ≤ 578/1000 := sqrt_le_iff.mpr ⟨by norm_num, by linarith⟩
  have rc : √(b+1/10000+c) ≤ 817/1000 := sqrt_le_iff.mpr ⟨by norm_num, by linarith⟩
  have ka := sqrt_above after.le down ra
  have kb := sqrt_below hb.le up rb
  have kc := sqrt_below (add_pos hb hc).le pair rc
  obtain ⟨ha,hd,he⟩ := cost_bounds
  have ua := mul_le_mul_of_nonneg_right ha (sub_nonneg.mpr (sqrt_le_sqrt down))
  have ub := mul_le_mul_of_nonneg_right hd (sub_nonneg.mpr (sqrt_le_sqrt up))
  have uc := mul_le_mul_of_nonneg_right he (sub_nonneg.mpr (sqrt_le_sqrt pair))
  unfold biased
  linarith only [la,lb,ka,kb,kc,ua,ub,uc]

/-- At the true law the first action is uniquely best. Every minimizer
    of the expected marked affinity plus likelihood strictly reverses it. -/
theorem mode_reversal {a b c : ℝ} (hb : 0 < b) (hc : 0 < c)
    (unit : a+b+c = 1)
    (best : ∀ x y z : ℝ, 0 < x → 0 < y → 0 < z → x+y+z = 1 →
      biased a b c ≤ biased x y z) : a < b ∨ a < c := by
  by_contra h
  have ab : b ≤ a := le_of_not_gt (fun z => h (Or.inl z))
  have ac : c ≤ a := le_of_not_gt (fun z => h (Or.inr z))
  have large : 1/3 ≤ a := by linarith
  rcases le_total b c with k|k
  · have better := change_law large (by linarith : b ≤ 1/3) hb hc unit
    exact not_lt_of_ge (best _ _ _ (by linarith : 0 < a-1/10000)
      (by linarith : 0 < b+1/10000) hc (by linarith)) better
  · have better := change_law large (by linarith : c ≤ 1/3) hc hb (by linarith)
    rw [swap_equal _ _ b, swap_equal a c b] at better
    exact not_lt_of_ge (best _ _ _ (by linarith : 0 < a-1/10000)
      hb (by linarith : 0 < c+1/10000) (by linarith)) better

def logExcess (s : Finset I) (p q : I → ℝ) :=
  ∑ i ∈ s, p i * (log (p i) - log (q i))

theorem log_nonnegative (s : Finset I) (p q : I → ℝ)
    (hp : ∀ i ∈ s, 0 < p i) (hq : ∀ i ∈ s, 0 < q i)
    (p1 : ∑ i ∈ s, p i = 1) (q1 : ∑ i ∈ s, q i = 1) : 0 ≤ logExcess s p q := by
  have bound : ∀ i ∈ s, p i - q i ≤ p i * (log (p i) - log (q i)) := by
    intro i hi
    linarith only [log_control (hq i hi) (hp i hi)]
  have h := sum_le_sum bound
  rw [sum_sub_distrib, p1, q1, sub_self] at h
  exact h

/-- The likelihood of the complete action plus the corrected four-scale score
    elicits the exact law. The inclusion maps name the full-resolution slots. -/
theorem calibrated_complete (s : Finset I) (all : Finset J)
    (embed : I → J) (includes : ∀ i ∈ s, embed i ∈ all)
    (p q : J → ℝ) (hp : ∀ j ∈ all, p j ∈ Set.Icc (0:ℝ) 1)
    (hq : ∀ j ∈ all, q j ∈ Set.Icc (0:ℝ) 1)
    (positive : ∀ i ∈ s, 0 < p (embed i) ∧ 0 < q (embed i))
    (p1 : ∑ i ∈ s, p (embed i) = 1) (q1 : ∑ i ∈ s, q (embed i) = 1)
    (samples : Finset ℕ) (w : ℕ → ℝ) (r : ℕ → J → ℝ)
    (hw : ∑ i ∈ samples, w i = 1) (center : ∀ j, ∑ i ∈ samples, w i * r i j = p j)
    (opt : logExcess s (p ∘ embed) (q ∘ embed) +
      (∑ i ∈ samples, w i * auxiliary all p (r i) q) ≤ 0) :
    ∀ i ∈ s, q (embed i) = p (embed i) := by
  rw [population all samples p q w r hw, funext center] at opt
  have d := log_nonnegative s (p ∘ embed) (q ∘ embed)
    (fun i hi => (positive i hi).1) (fun i hi => (positive i hi).2) p1 q1
  have z := (strictly_proper all p q hp hq).mp (by linarith only [opt,d])
  exact fun i hi => z (embed i) (includes i hi)

end EquiSymbol.CalibratedInk
