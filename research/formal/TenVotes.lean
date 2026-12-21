import Mathlib.Data.Real.Sqrt
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.LinearCombination

/-!
At a history reached by at most ten annotations the conditional frequencies are
multiples of 1/n. We analyse the expected affinity against the .6/.4 mixture
with a calibrated constant teacher, plus the full negative log likelihood.
All laws are restricted to the observed positive support.
-/
noncomputable section
namespace EquiSymbol.TenVotes

open Real Finset

variable {I : Type}

def weight (x : ℝ) : ℝ := x * √(3/5 + 2/5*x) + (1-x)*√(2/5*x)

theorem low_coeff {x : ℝ} (hx : 1/10 ≤ x) (cap : x ≤ 1) :
    (4/5)*√x ≤ weight x := by
  have px : 0 ≤ x := by linarith
  have a : (63/100 : ℝ) ≤ √(2/5) := le_sqrt_of_sq_le (by norm_num)
  have b : 17/100+63/100*x ≤ √(x*(3/5+2/5*x)) :=
    le_sqrt_of_sq_le (by nlinarith [sq_nonneg x])
  rw [sqrt_mul px] at b
  have c := mul_le_mul_of_nonneg_right b (sqrt_nonneg x)
  have d := mul_le_mul_of_nonneg_right a
    (mul_nonneg (sub_nonneg.mpr cap) (sqrt_nonneg x))
  unfold weight
  rw [sqrt_mul (by norm_num : (0:ℝ) ≤ 2/5)]
  linarith only [c,d,congrArg (fun y => y * √(3/5+2/5*x)) (sq_sqrt px)]

theorem high_coeff {x : ℝ} (hx : 0 ≤ x) (cap : x ≤ 1) : weight x ≤ √x := by
  have a := sq_sqrt (show (0:ℝ) ≤ 3/5 + 2/5*x by linarith)
  have b := sq_sqrt (show (0:ℝ) ≤ 2/5*x by linarith)
  have h := mul_nonneg (mul_nonneg hx (sub_nonneg.mpr cap))
    (sq_nonneg (√(3/5+2/5*x)-√(2/5*x)))
  apply le_sqrt_of_sq_le
  unfold weight
  linarith only [h,congrArg (fun y => x*y) a,congrArg (fun y => (1-x)*y) b]

theorem group_bounds (g : Finset I) (p q : I → ℝ) (u t : ℝ)
    (low : ∀ i ∈ g, u^2*q i ≤ p i)
    (high : ∀ i ∈ g, p i ≤ t^2*q i) :
    u^2 * ∑ i ∈ g, q i ≤ ∑ i ∈ g, p i ∧
    ∑ i ∈ g, p i ≤ t^2 * ∑ i ∈ g, q i := by
  constructor
  · rw [mul_sum]
    exact sum_le_sum low
  · rw [mul_sum]
    exact sum_le_sum high

theorem contribution {x y u t : ℝ} (hx : 1/10 ≤ x) (cap : x ≤ 1)
    (hy : 0 < y) (ht : 0 ≤ t) (lo : u^2*y ≤ x) (hi : x ≤ t^2*y) :
    4/5*u ≤ weight x / √y ∧ weight x / √y ≤ t := by
  have positive := sqrt_pos_of_pos hy
  constructor
  · apply (le_div_iff₀ positive).mpr
    rw [mul_assoc]
    apply le_trans _ (low_coeff hx cap)
    exact mul_le_mul_of_nonneg_left (le_sqrt_of_sq_le (by rw [mul_pow,sq_sqrt hy.le];exact lo)) (by norm_num)
  · apply (div_le_iff₀ positive).mpr
    apply (high_coeff (by linarith : 0 ≤ x) cap).trans
    exact sqrt_le_iff.mpr ⟨mul_nonneg ht positive.le, by rw [mul_pow, sq_sqrt hy.le];exact hi⟩

variable {J : Type}

def part (p : I → ℝ) (g : Finset I) := ∑ i ∈ g, p i

def bonus (levels : Finset J) (groups : I → J → Finset I)
    (p q : I → ℝ) (i : I) :=
  (∑ l ∈ levels, weight (part p (groups i l)) / √(part q (groups i l))) / 8

theorem bonus_range (s : Finset I) (p q : I → ℝ) {u t : ℝ}
    (low : ∀ i ∈ s, u^2*q i ≤ p i)
    (high : ∀ i ∈ s, p i ≤ t^2*q i) (ht : 0 ≤ t)
    (levels : Finset J) (groups : I → J → Finset I)
    (four : levels.card = 4) (i : I)
    (real : ∀ l ∈ levels, groups i l ⊆ s)
    (enough : ∀ l ∈ levels, part p (groups i l) ∈ Set.Icc (1/10:ℝ) 1)
    (positive : ∀ l ∈ levels, 0 < part q (groups i l)) :
    2/5*u ≤ bonus levels groups p q i ∧ bonus levels groups p q i ≤ t/2 := by
  have limits (l : J) (hl : l ∈ levels) :
      4/5*u ≤ weight (part p (groups i l)) / √(part q (groups i l)) ∧
      weight (part p (groups i l)) / √(part q (groups i l)) ≤ t := by
    have k := group_bounds (groups i l) p q u t
      (fun a h => low a (real l hl h)) (fun a h => high a (real l hl h))
    exact contribution (enough l hl).1 (enough l hl).2 (positive l hl) ht k.1 k.2
  have a := sum_le_sum (s:=levels) (fun l hl => (limits l hl).1)
  have b := sum_le_sum (s:=levels) (fun l hl => (limits l hl).2)
  simp only [sum_const, four, nsmul_eq_mul, Nat.cast_ofNat] at a b
  unfold bonus
  constructor <;> linarith only [a,b]

/-- The normalized laws meet somewhere on each side of ratio one. -/
theorem cross_one (s : Finset I) (p q : I → ℝ) {u t : ℝ} (ht : 0 ≤ t)
    (low : ∀ i ∈ s, u^2*q i ≤ p i) (high : ∀ i ∈ s, p i ≤ t^2*q i)
    (p1 : ∑ i ∈ s, p i = 1) (q1 : ∑ i ∈ s, q i = 1) : u ≤ 1 ∧ 1 ≤ t := by
  have k := group_bounds s p q u t low high
  rw [p1,q1,mul_one,mul_one] at k
  constructor <;> nlinarith [k.1,k.2]

theorem spread {u t a b : ℝ} (nonnegative : 0 ≤ u) (hu : u ≤ 1) (ht : 1 ≤ t)
    (lo : 2/5*u ≤ b) (hi : a ≤ t/2)
    (residual : t^2 + b ≤ u^2 + a + 1/10000000000) :
    93/100 ≤ u ∧ t ≤ 27/25*u := by
  have close : t - u ≤ 7/100 := by
    have positive : 0 < t+u-1/2 := by linarith
    by_contra! far
    linarith [mul_lt_mul_of_pos_right far positive]
  constructor <;> linarith

theorem vote_gap {a b n : ℕ} (more : b < a) (limit : a+b ≤ n)
    (size : n ≤ 10) : 5*((b:ℝ)/n) ≤ 4*((a:ℝ)/n) := by
  have h : 5*b ≤ 4*a := by omega
  rw [← mul_div_assoc, ← mul_div_assoc]
  exact div_le_div_of_nonneg_right (by exact_mod_cast h) (Nat.cast_nonneg n)

theorem preserved {a b n : ℕ} (more : b < a) (limit : a+b ≤ n) (size : n ≤ 10)
    {u t r s : ℝ} (ht : 0 ≤ t) (bounds : 93/100 ≤ u ∧ t ≤ 27/25*u)
    (hi : (a:ℝ)/n ≤ t^2*r) (lo : u^2*s ≤ (b:ℝ)/n) (hs : 0 < s) : s < r := by
  have k : 4*t^2 < 5*u^2 := by
    have z := mul_nonneg (sub_nonneg.mpr bounds.2)
       (show 0 ≤ 27/25*u+t by linarith [bounds.1])
    nlinarith only [z, sq_pos_of_pos (show 0 < u by linarith [bounds.1])]
  by_contra! h
  linarith only [hi,lo,mul_lt_mul_of_pos_right k hs,
     mul_le_mul_of_nonneg_left h (sq_nonneg t),vote_gap more limit size]

/-- If the law has positive masses, the extrema of the ratio are attained. -/
theorem extremes (s : Finset I) (ne : s.Nonempty) (p q : I → ℝ)
    (hp : ∀ i ∈ s, 0 < p i) (hq : ∀ i ∈ s, 0 < q i) :
    ∃ a ∈ s, ∃ b ∈ s, ∃ u t : ℝ, 0 ≤ u ∧ 0 ≤ t ∧
    p a / q a = u^2 ∧ p b / q b = t^2 ∧
    (∀ i ∈ s, u^2 * q i ≤ p i) ∧ (∀ i ∈ s, p i ≤ t^2 * q i) := by
  obtain ⟨a,ha,h⟩ := exists_min_image s (fun i => p i / q i) ne
  obtain ⟨b,hb,g⟩ := exists_max_image s (fun i => p i / q i) ne
  refine ⟨a,ha,b,hb,√(p a / q a),√(p b / q b),sqrt_nonneg _,sqrt_nonneg _,?_⟩
  rw [sq_sqrt (div_pos (hp a ha) (hq a ha)).le, sq_sqrt (div_pos (hp b hb) (hq b hb)).le]
  exact ⟨rfl,rfl, fun i hi => (le_div_iff₀ (hq i hi)).mp (h i hi),
     fun i hi => (div_le_iff₀ (hq i hi)).mp (g i hi)⟩

theorem group_probability (s : Finset I) (p : I → ℝ)
    (hp : ∀ i ∈ s, 0 < p i) (p1 : ∑ i ∈ s, p i = 1)
    {i : I} (hi : i ∈ s) (all : Finset I) (mem : i ∈ all) (sub : all ⊆ s) :
    0 < part p all ∧ p i ≤ part p all ∧ part p all ≤ 1 := by
  have h : p i ≤ part p all :=
    single_le_sum (s:=all) (f:=p) (fun j hj => (hp j (sub hj)).le) mem
  have g := sum_le_sum_of_subset_of_nonneg sub (fun j hj _ => (hp j hj).le)
  rw [p1] at g
  exact ⟨lt_of_lt_of_le (hp i hi) h,h,g⟩

/-- Ten or fewer unit-weight votes on their positive support. Four resolutions
    can use arbitrary grouping, including non-nested groups. An interior fit
    within the stated marginal tolerance strictly preserves every strict
    comparison of vote counts. It may divide a tie. -/
theorem no_reversal (s : Finset I) (levels : Finset J) (groups : I → J → Finset I)
    (four : levels.card = 4)
    (contains : ∀ i ∈ s, ∀ l ∈ levels, i ∈ groups i l ∧ groups i l ⊆ s)
    (count : I → ℕ) (n : ℕ) (hn : 0 < n) (limit : n ≤ 10)
    (size : ∑ i ∈ s, count i = n) (votes : ∀ i ∈ s, 1 ≤ count i)
    (p q : I → ℝ) (freq : ∀ i ∈ s, p i = (count i:ℝ)/n)
    (hq : ∀ i ∈ s, 0 < q i) (q1 : ∑ i ∈ s, q i = 1)
    (stationary : ∀ i ∈ s, ∀ j ∈ s,
      p i / q i + bonus levels groups p q i ≤
      p j / q j + bonus levels groups p q j + 1/10000000000)
    {i j : I} (hi : i ∈ s) (hj : j ∈ s) (more : count j < count i) : q j < q i := by
  classical
  have nn : (0:ℝ) < n := by exact_mod_cast hn
  have small : ∀ a ∈ s, 1/10 ≤ p a := by
    intro a ha
    rw [freq a ha]
    apply (le_div_iff₀ nn).mpr
    have one : (1:ℝ) ≤ count a := by exact_mod_cast votes a ha
    linarith [show (n:ℝ) ≤ 10 by exact_mod_cast limit]
  have hp : ∀ a ∈ s, 0 < p a := fun a ha => lt_of_lt_of_le (by norm_num) (small a ha)
  have p1 : ∑ a ∈ s, p a = 1 := by
    rw [sum_congr rfl freq, ← sum_div, ← Nat.cast_sum, size, div_self nn.ne']
  obtain ⟨a,ha,b,hb,u,t,hu,ht,low,high,lo,up⟩ := extremes s ⟨i,hi⟩ p q hp hq
  have factors (k : I) (hk : k ∈ s) :
      2/5*u ≤ bonus levels groups p q k ∧ bonus levels groups p q k ≤ t/2 := by
    refine bonus_range s p q lo up ht levels groups four k (fun l h => (contains k hk l h).2) ?_ ?_
    · intro l h
      have c := contains k hk l h
      have z := group_probability s p hp p1 hk _ c.1 c.2
      exact ⟨(small k hk).trans z.2.1,z.2.2⟩
    · intro l h
      have c := contains k hk l h
      exact (group_probability s q hq q1 hk _ c.1 c.2).1
  have meet := cross_one s p q ht lo up p1 q1
  have res := stationary b hb a ha
  rw [low, high] at res
  have bounds := spread hu meet.1 meet.2 (factors b hb).1 (factors a ha).2 res
  have cap : count i + count j ≤ n := by
    have ne : i ≠ j := by intro h; rw [h] at more; exact lt_irrefl _ more
    have inc : ({i,j} : Finset I) ⊆ s := by
      intro k hk
      simp only [mem_insert,mem_singleton] at hk
      rcases hk with rfl|rfl <;> assumption
    have g := sum_le_sum_of_subset_of_nonneg inc (fun a _ _ => Nat.zero_le (count a))
    rw [sum_pair ne, size] at g
    exact g
  exact preserved more cap limit ht bounds
     (by rw [← freq i hi]; exact up i hi)
     (by rw [← freq j hj]; exact lo j hj) (hq j hj)

end EquiSymbol.TenVotes
