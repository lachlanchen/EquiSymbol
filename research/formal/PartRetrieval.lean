import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum

/-!
# Choosing how many distinct mark sequences to return

An item is a group of addresses with equal visual keys. At a fixed
positive size the utility is a sum of contributions. A conditional
exchange result motivates ordering. Search termination uses less than
independence. An upper bound on one mixed moment of the number of hits
and the number of true groups suffices.
-/
noncomputable section
namespace EquiSymbol.PartRetrieval
open Finset

variable {Ω I : Type} [Fintype Ω]

def expect (q h : Ω → ℝ) := ∑ a, q a * h a

def score (q h n : Ω → ℝ) (k : ℝ) :=
  expect q (fun a => 2 * h a / (k + n a))

/-- Compare two completions of a prediction of size k with h other
    hits. Conditional on the other true groups, n are present. -/
def choose (k n h i j : ℝ) :=
    (1-i) * (1-j) * (2*h/(k+n))
  + i * (1-j) * (2*(h+1)/(k+n+1))
  + (1-i) * j * (2*h/(k+n+1))
  + i * j * (2*(h+1)/(k+n+2))

theorem swap (k n h i j : ℝ) :
    choose k n h i j - choose k n h j i = (i-j) * (2/(k+n+1)) := by
  unfold choose
  ring

theorem prefer (q h n : Ω → ℝ) (k i j : ℝ) (hq : ∀ a, 0 ≤ q a)
    (hn : ∀ a, 0 ≤ n a) (hk : 0 < k) (hi : j ≤ i) :
    expect q (fun a => choose k (n a) (h a) j i) ≤
    expect q (fun a => choose k (n a) (h a) i j) := by
  refine sum_le_sum fun a _ => mul_le_mul_of_nonneg_left ?_ (hq a)
  apply sub_nonneg.mp
  rw [swap]
  exact mul_nonneg (sub_nonneg.mpr hi) (div_nonneg (by norm_num) (by linarith [hn a]))

/-- The total number of groups is n. In independent Bernoulli trials
    E[B n] = E[B] (1 + E[n] - E[B]). Pairwise nonpositive covariance
    with the remaining count gives the same upper bound. -/
theorem oneMoment (q b n : Ω → ℝ) (binary : ∀ a, b a * b a = b a)
    (hc : expect q (fun a => b a * (n a - b a)) ≤
          expect q b * (expect q n - expect q b)) :
    expect q (fun a => b a * n a) ≤ (1 + expect q n) * expect q b := by
  have id : expect q (fun a => b a * (n a - b a)) =
            expect q (fun a => b a * n a) - expect q b := by
    unfold expect
    rw [← sum_sub_distrib]
    refine sum_congr rfl fun a _ => ?_
    simp only [mul_sub, binary]
  rw [id] at hc
  nlinarith [sq_nonneg (expect q b)]

theorem hits (q n : Ω → ℝ) (m : I → Ω → ℝ) (items : Finset I)
    (hb : ∀ i ∈ items, ∀ a, m i a * m i a = m i a)
    (hc : ∀ i ∈ items, expect q (fun a => m i a * (n a - m i a)) ≤
          expect q (m i) * (expect q n - expect q (m i))) :
    expect q (fun a => (∑ i ∈ items, m i a) * n a) ≤
      (1 + expect q n) * expect q (fun a => ∑ i ∈ items, m i a) := by
  have lin (f : I → Ω → ℝ) :
      expect q (fun a => ∑ i ∈ items, f i a) = ∑ i ∈ items, expect q (f i) := by
    unfold expect
    simp_rw [mul_sum]
    rw [sum_comm]
  simp_rw [sum_mul]
  rw [lin (fun i a => m i a * n a), lin m, mul_sum]
  exact sum_le_sum fun i h => oneMoment q (m i) n (hb i h) (hc i h)

theorem tangent (k h n c : ℝ) (hk : 0 < k) (hh : 0 ≤ h) (hn : 0 ≤ n) :
    (4*(k+c)-2*k)*h - 2*(h*n) ≤ (k+c)^2 * (2*h/(k+n)) := by
  rw [← mul_div_assoc, le_div_iff₀ (by linarith : 0 < k + n)]
  nlinarith [mul_nonneg hh (sq_nonneg (c-n))]

/-- A computable lower bound at any retained positive size. -/
theorem floorBound (q h n : Ω → ℝ) (k c : ℝ) (hk : 0 < k)
    (hc : 0 ≤ c) (hq : ∀ a, 0 ≤ q a) (hh : ∀ a, 0 ≤ h a)
    (hn : ∀ a, 0 ≤ n a) (moment : expect q (fun a => h a * n a) ≤ c * expect q h) :
    2 * expect q h / (k+c) ≤ score q h n k := by
  have t : (4*(k+c)-2*k)*expect q h - 2 * expect q (fun a => h a*n a)
             ≤ (k+c)^2 * score q h n k := by
    unfold score expect
    rw [mul_sum, mul_sum, mul_sum, ← sum_sub_distrib]
    refine sum_le_sum fun a _ => ?_
    have b := mul_le_mul_of_nonneg_left (tangent k (h a) (n a) c hk (hh a) (hn a)) (hq a)
    change (4*(k+c)-2*k)*(q a * h a) - 2*(q a*(h a*n a)) ≤
      (k+c)^2 * (q a*(2*h a/(k+n a)))
    rw [mul_left_comm _ (q a)]
    linarith only [b]
  have p : 0 < k+c := by linarith
  apply (div_le_iff₀ p).mpr
  apply le_of_mul_le_mul_left _ p
  linarith only [t, moment]

theorem ceiling (q h n : Ω → ℝ) (k : ℝ) (hk : 0 < k)
    (hq : ∀ a, 0 ≤ q a) (hh : ∀ a, 0 ≤ h a) (hn : ∀ a, 0 ≤ n a) :
    score q h n k ≤ 2 * expect q h / k := by
  unfold score expect
  rw [mul_sum, sum_div]
  refine sum_le_sum fun a _ => ?_
  rw [← mul_div_assoc, mul_left_comm 2]
  exact div_le_div_of_nonneg_left
    (mul_nonneg (hq a) (by linarith [hh a])) hk (by linarith [hn a])

theorem declining (k s t extra : ℝ) (hk : 0 < k) (ht : 0 ≤ t)
    (tail : k * extra ≤ t * s) :
    2 * (s + extra) / (k + t) ≤ 2 * s / k := by
  rw [div_le_iff₀ (by linarith : 0 < k+t), div_mul_eq_mul_div, le_div_iff₀ hk]
  linarith only [tail]

/-- The certificate for pruning. The retained candidate can have a
    completely different positive size. Empty is always scored separately. -/
theorem discard (q h n other : Ω → ℝ) (k s t extra r c : ℝ)
    (hk : 0 < k) (ht : 0 ≤ t) (hr : 0 < r) (hc : 0 ≤ c)
    (hq : ∀ a, 0 ≤ q a) (hh : ∀ a, 0 ≤ h a) (hn : ∀ a, 0 ≤ n a)
    (ho : ∀ a, 0 ≤ other a)
    (amount : expect q h = s + extra) (tail : k * extra ≤ t * s)
    (moment : expect q (fun a => other a * n a) ≤ c * expect q other)
    (gap : 2*s/k < 2 * expect q other / (r+c)) :
    score q h n (k+t) < score q other n r := by
  have a := ceiling q h n (k+t) (by linarith) hq hh hn
  rw [amount] at a
  exact lt_of_le_of_lt (a.trans (declining k s t extra hk ht tail))
    (gap.trans_le (floorBound q other n r c hr hc hq ho hn moment))

/-- A occurs alone with probability 2/5. Otherwise B,C,D all occur.
    The more frequent B has lower expected F1 than A at size one. -/
theorem dependentFailure :
    (2:ℝ)/5 < 3/5 ∧ (3:ℝ)/5 * (2/(1+3)) < 2/5 * (2/(1+1)) := by
  norm_num

end EquiSymbol.PartRetrieval
