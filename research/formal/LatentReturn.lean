import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-!
One observation fixes the set of visible sites I, its partition into C
and the reader's local conditional probabilities. B describes latent
replies in training. No probability independence assumption is used.
-/
noncomputable section
open Real Finset
namespace EquiSymbol.LatentReturn
variable {I B C : Type} [Fintype I] [Fintype B] [Fintype C]

def kl (p q : C → ℝ) := ∑ j, p j * log (p j / q j)

theorem gibbs (p q : C → ℝ)
    (hp : ∀ j, 0 < p j) (hq : ∀ j, 0 < q j)
    (ep : ∑ j, p j = 1) (eq : ∑ j, q j = 1) : 0 ≤ kl p q := by
  have aux (j : C) : p j - q j ≤ p j * log (p j / q j) := by
    have h := mul_le_mul_of_nonneg_left
      (log_le_sub_one_of_pos (div_pos (hq j) (hp j))) (hp j).le
    rw [mul_sub, mul_div_cancel₀ _ (hp j).ne', mul_one,
      Real.log_div (hq j).ne' (hp j).ne'] at h
    rw [Real.log_div (hp j).ne' (hq j).ne']
    linarith
  have z := sum_le_sum (s := Finset.univ) (fun j _ => aux j)
  rw [sum_sub_distrib, ep, eq, sub_self] at z
  exact z

def mean (w : B → ℝ) (p : B → C → ℝ) (j : C) := ∑ b, w b * p b j

theorem mean_unit (w : B → ℝ) (p : B → C → ℝ)
    (sw : ∑ b, w b = 1) (sp : ∀ b, ∑ j, p b j = 1) :
    ∑ j, mean w p j = 1 := by
  unfold mean
  rw [sum_comm]
  simpa only [← mul_sum, sp, mul_one] using
    (show (∑ b, w b * ∑ j, p b j) = 1 by simp only [sp, mul_one, sw])

omit [Fintype C] in
theorem mean_pos [Nonempty B] (w : B → ℝ) (p : B → C → ℝ)
    (hw : ∀ b, 0 < w b) (hp : ∀ b j, 0 < p b j) (j : C) :
    0 < mean w p j :=
  sum_pos (fun b _ => mul_pos (hw b) (hp b j)) univ_nonempty

theorem expect_weight (w : B → ℝ) (p : B → C → ℝ) (f : C → ℝ) :
    (∑ b, w b * ∑ j, p b j * f j) = ∑ j, mean w p j * f j := by
  unfold mean
  simp_rw [mul_sum, ← mul_assoc]
  rw [sum_comm]
  simp_rw [sum_mul]

def lift (cell : I → C) (withinCell : I → ℝ) (u : C → ℝ) (i : I) :=
  u (cell i) * withinCell i

/-- This is the within-cell normalisation condition expressed as a test function. -/
theorem lift_unit (cell : I → C) (r : I → ℝ) (u : C → ℝ)
    (per : ∀ f : C → ℝ, ∑ i, r i * f (cell i) = ∑ j, f j)
    (hu : ∑ j, u j = 1) : ∑ i, lift cell r u i = 1 := by
  simpa only [lift, mul_comm, hu] using per u

/-- Coarsen arbitrary weights, including nonuniform truncated boundary cells. -/
def push [DecidableEq C] (cell : I → C) (a : I → ℝ) (j : C) : ℝ :=
  ∑ i, if cell i = j then a i else 0

theorem coarsen [DecidableEq C] (cell : I → C) (a : I → ℝ) (f : C → ℝ) :
    (∑ i, a i * f (cell i)) = ∑ j, push cell a j * f j := by
  unfold push
  simp_rw [sum_mul]
  rw [sum_comm (s := (univ : Finset C))]
  simp

theorem lift_from_cells [DecidableEq C] (cell : I → C) (r : I → ℝ) (u : C → ℝ)
    (per : ∀ j, push cell r j = 1) (hu : ∑ j, u j = 1) :
    ∑ i, lift cell r u i = 1 := by
  apply lift_unit cell r u _ hu
  intro f
  rw [coarsen]
  simp only [per, one_mul]

theorem move (a r u v : ℝ)
    (ha : 0 < a) (hr : 0 < r) (hu : 0 < u) (hv : 0 < v) :
    a * log (a / (u*r)) - a * log (a / (v*r)) = a * log (v/u) := by
  rw [Real.log_div ha.ne' (mul_pos hu hr).ne',
    Real.log_div ha.ne' (mul_pos hv hr).ne',
    Real.log_mul hu.ne' hr.ne', Real.log_mul hv.ne' hr.ne',
    Real.log_div hv.ne' hu.ne']
  ring

theorem local_change [DecidableEq C] (cell : I → C) (r a : I → ℝ) (u v : C → ℝ)
    (ha : ∀ i, 0 < a i) (hr : ∀ i, 0 < r i)
    (hu : ∀ j, 0 < u j) (hv : ∀ j, 0 < v j) :
    kl a (lift cell r u) - kl a (lift cell r v) =
      ∑ j, push cell a j * log (v j / u j) := by
  unfold kl lift
  rw [← sum_sub_distrib, ← coarsen cell a (fun j => log (v j / u j))]
  exact sum_congr rfl fun i _ =>
    move _ _ _ _ (ha i) (hr i) (hu (cell i)) (hv (cell i))


def forward (cell : I → C) (r : I → ℝ) (w : B → ℝ)
    (a : B → I → ℝ) (u : C → ℝ) := ∑ b, w b * kl (a b) (lift cell r u)

theorem forward_regret [DecidableEq C] (cell : I → C)
    (r : I → ℝ) (w : B → ℝ) (a : B → I → ℝ) (u m : C → ℝ)
    (ha : ∀ b i, 0 < a b i) (hr : ∀ i, 0 < r i)
    (hu : ∀ j, 0 < u j) (hm : ∀ j, 0 < m j)
    (em : m = mean w (fun b => push cell (a b))) :
    forward cell r w a u - forward cell r w a m = kl m u := by
  unfold forward
  rw [← sum_sub_distrib]
  simp_rw [← mul_sub]
  have sub (b : B) := local_change cell r (a b) u m (ha b) hr hu hm
  simp_rw [sub]
  rw [expect_weight w (fun b => push cell (a b)) (fun j => log (m j / u j))]
  rw [← em]
  rfl

theorem push_mass [DecidableEq C] (cell : I → C) (p : I → ℝ) (h : ∑ i, p i = 1) :
    ∑ j, push cell p j = 1 := by
  simpa only [mul_one, h] using (coarsen cell p (fun _ => 1)).symm

theorem forward_optimal [DecidableEq C] [Nonempty B] (cell : I → C)
    (r : I → ℝ) (w : B → ℝ) (a : B → I → ℝ) (u m : C → ℝ)
    (ha : ∀ b i, 0 < a b i) (hr : ∀ i, 0 < r i)
    (hp : ∀ b j, 0 < push cell (a b) j)
    (hw : ∀ b, 0 < w b) (hu : ∀ j, 0 < u j)
    (sa : ∀ b, ∑ i, a b i = 1) (sw : ∑ b, w b = 1)
    (su : ∑ j, u j = 1)
    (em : m = mean w (fun b => push cell (a b))) :
    forward cell r w a m ≤ forward cell r w a u := by
  have hm : ∀ j, 0 < m j := by rw [em]; exact mean_pos _ _ hw hp
  have sm : ∑ j, m j = 1 := by
    rw [em]
    exact mean_unit _ _ sw (fun b => push_mass cell (a b) (sa b))
  have eq := forward_regret cell r w a u m ha hr hu hm em
  apply sub_nonneg.mp
  rw [eq]
  exact gibbs m u hm hu sm su


def center (w : B → ℝ) (p : B → C → ℝ) (j : C) :=
  exp (∑ b, w b * log (p b j))

def pool (w : B → ℝ) (p : B → C → ℝ) (j : C) :=
  center w p j / ∑ k, center w p k

def rev (w : B → ℝ) (p : B → C → ℝ) (u : C → ℝ) :=
  ∑ b, w b * kl u (p b)

variable [Nonempty C]

theorem mass_pos (w : B → ℝ) (p : B → C → ℝ) :
    0 < ∑ k, center w p k := sum_pos (fun _ _ => exp_pos _) univ_nonempty

theorem pool_pos (w : B → ℝ) (p : B → C → ℝ) (j : C) :
    0 < pool w p j := div_pos (exp_pos _) (mass_pos w p)

theorem pool_one (w : B → ℝ) (p : B → C → ℝ) :
    ∑ j, pool w p j = 1 := by
  unfold pool
  rw [← sum_div, div_self (mass_pos w p).ne']

theorem reverse_entry (w : B → ℝ) (p : B → C → ℝ) (j : C)
    (hp : ∀ b j, 0 < p b j) (sw : ∑ b, w b = 1)
    (x : ℝ) (hx : 0 < x) :
    (∑ b, w b * (x * log (x/p b j))) =
      x * log (x/pool w p j) - x * log (∑ k, center w p k) := by
  have hd (b : B) : w b * (x * log (x/p b j)) =
      w b * (x * log x) - x * (w b * log (p b j)) := by
    rw [Real.log_div hx.ne' (hp b j).ne']
    ring
  have logp : log (center w p j) = ∑ b, w b * log (p b j) := log_exp _
  have he : 0 < center w p j := exp_pos _
  simp_rw [hd]
  rw [sum_sub_distrib, ← sum_mul, ← mul_sum, sw,
    Real.log_div hx.ne' (pool_pos w p j).ne']
  unfold pool
  rw [Real.log_div he.ne' (mass_pos w p).ne', logp]
  ring

theorem reverse_value (w : B → ℝ) (p : B → C → ℝ)
    (hp : ∀ b j, 0 < p b j) (sw : ∑ b, w b = 1)
    (u : C → ℝ) (hu : ∀ j, 0 < u j) (su : ∑ j, u j = 1) :
    rev w p u = kl u (pool w p) - log (∑ k, center w p k) := by
  unfold rev kl
  simp_rw [mul_sum]
  rw [sum_comm]
  simp_rw [fun j => reverse_entry w p j hp sw (u j) (hu j)]
  rw [sum_sub_distrib, ← sum_mul, su, one_mul]

theorem reverse_regret (w : B → ℝ) (p : B → C → ℝ)
    (hp : ∀ b j, 0 < p b j) (sw : ∑ b, w b = 1)
    (u : C → ℝ) (hu : ∀ j, 0 < u j) (su : ∑ j, u j = 1) :
    rev w p u - rev w p (pool w p) = kl u (pool w p) := by
  have zero : kl (pool w p) (pool w p) = 0 := by
    unfold kl
    simp [div_self (pool_pos w p _).ne']
  rw [reverse_value w p hp sw u hu su, reverse_value w p hp sw _ (pool_pos w p)
    (pool_one w p), zero]
  ring

theorem reverse_optimal (w : B → ℝ) (p : B → C → ℝ)
    (hp : ∀ b j, 0 < p b j) (sw : ∑ b, w b = 1)
    (u : C → ℝ) (hu : ∀ j, 0 < u j) (su : ∑ j, u j = 1) :
    rev w p (pool w p) ≤ rev w p u := by
  apply sub_nonneg.mp
  rw [reverse_regret w p hp sw u hu su]
  exact gibbs _ _ hu (pool_pos w p) su (pool_one w p)


/- A coarse forecast cannot move a local winner unless the local rule changes. -/
omit [Fintype C] [Nonempty C] [Fintype I] in
theorem preserve (cell : I → C) (r : I → ℝ) (u : C → ℝ)
    (hu : ∀ j, 0 < u j) (i k : I) (h : cell i = cell k) :
    lift cell r u i ≤ lift cell r u k ↔ r i ≤ r k := by
  unfold lift
  rw [h, mul_le_mul_iff_of_pos_left (hu (cell k))]

/- One representative for each nonempty block is sufficient to attain the maximum. -/
omit [Fintype C] [Nonempty C] [Fintype I] in
theorem maximum_test (cell : I → C) (r : I → ℝ) (u : C → ℝ)
    (hu : ∀ j, 0 < u j) (rep : C → I)
    (own : ∀ j, cell (rep j) = j)
    (best : ∀ i, r i ≤ r (rep (cell i))) (k : I) :
    (∀ i, lift cell r u i ≤ lift cell r u k) ↔
      (∀ j, lift cell r u (rep j) ≤ lift cell r u k) := by
  constructor
  · exact fun h j => h (rep j)
  · intro h i
    exact ((preserve cell r u hu i (rep (cell i)) (own (cell i)).symm).mpr
      (best i)).trans (h _)

/- The order can reverse even for binary actions and two possible contexts.
    Three parts of (3/4,1/4), one part of (1/100,99/100). -/
theorem strictly_different :
    (3 * (3/4:ℝ) + (1/100))/4 > (3*(1/4:ℝ)+(99/100))/4 ∧
    exp ((3*log (3/4:ℝ)+log (1/100))/4) <
      exp ((3*log (1/4:ℝ)+log (99/100))/4) := by
  constructor
  · norm_num
  · have h := Real.log_lt_log
      (show (0:ℝ) < (3/4)^3*(1/100) by norm_num)
      (show (3/4:ℝ)^3*(1/100) < (1/4)^3*(99/100) by norm_num)
    rw [Real.log_mul (by norm_num : (3/4:ℝ)^3 ≠ 0) (by norm_num),
        Real.log_mul (by norm_num : (1/4:ℝ)^3 ≠ 0) (by norm_num),
        Real.log_pow, Real.log_pow] at h
    rw [exp_lt_exp]
    norm_num at h
    linarith

end EquiSymbol.LatentReturn
