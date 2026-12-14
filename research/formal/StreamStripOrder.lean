import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Algebra.BigOperators.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! A positional measurement of a gray component. All identities before
rounding. Other positions contribute a fixed remainder to the numerator. -/
namespace EquiSymbol.StripOrder

def weight (n s i : ℝ) := 4*n + s*(2*i + 1 - n)

theorem signPos (n s i : ℝ) (hi : 0 ≤ i) (he : i+1 ≤ n)
    (slope : s = -1 ∨ s = 1) :
    3*n < weight n s i ∧ weight n s i < 5*n := by
  unfold weight
  rcases slope with rfl | rfl <;> constructor <;> linarith

theorem opposed (n s i : ℝ) :
    weight n s i + weight n (-s) i = 8*n := by
  unfold weight
  ring

theorem mirror (n s i : ℝ) :
    weight n s (n-1-i) = weight n (-s) i := by
  unfold weight
  ring

theorem normalize (n : ℕ) (s : ℝ) :
    ∑ i ∈ Finset.range n, weight n s i = 4*(n:ℝ)^2 := by
  induction n with
  | zero => simp
  | succ m ih =>
    have h : (∑ i ∈ Finset.range m, weight (m+1 : ℝ) s i) =
        (∑ i ∈ Finset.range m, weight m s i) + (m:ℝ)*(4-s) := by
      calc
        _ = ∑ i ∈ Finset.range m, (weight m s i + (4-s)) := by
          apply Finset.sum_congr rfl
          intro i _
          unfold weight
          ring
        _ = _ := by rw [Finset.sum_add_distrib]; simp
    rw [Finset.sum_range_succ, Nat.cast_succ,h,ih]
    unfold weight
    ring

def pair (n s i j a b rem : ℝ) := rem + weight n s i * a + weight n s j * b

theorem exactDifference (n s i j a b rem : ℝ) :
    pair n s i j a b rem - pair n s i j b a rem = 2*s*(j-i)*(b-a) := by
  unfold pair weight
  ring

theorem swapDetected (n s i j a b rem : ℝ) (sep : i ≠ j) (slope : s ≠ 0)
    (ink : a ≠ b) : pair n s i j a b rem ≠ pair n s i j b a rem := by
  apply sub_ne_zero.mp
  rw [exactDifference]
  exact mul_ne_zero (mul_ne_zero (mul_ne_zero two_ne_zero slope)
    (sub_ne_zero.mpr sep.symm)) (sub_ne_zero.mpr ink.symm)

theorem uniformBlind (n i j a b rem : ℝ) :
    pair n 0 i j a b rem = pair n 0 i j b a rem := by
  exact sub_eq_zero.mp (by rw [exactDifference]; ring)

theorem rangeDifference (n s l r p q a b : ℝ) (length : n = r-l+1) :
    (4*n*(q-p) + s*((b-a)-(l+r)*(q-p))) =
    4*n*q + s*(b-(l+r)*q) - (4*n*p + s*(a-(l+r)*p)) ∧
    l+r = 2*l+n-1 := by
  exact ⟨by ring, by linarith⟩

theorem finiteGap (a b x y e : ℝ) (ha : |x-a| ≤ e) (hb : |y-b| ≤ e)
    (gap : 2*e < |a-b|) : x ≠ y := by
  intro eq
  subst y
  have ax := abs_le.mp ha
  have bx := abs_le.mp hb
  have z : |a-b| ≤ 2*e := abs_le.mpr ⟨by linarith,by linarith⟩
  linarith

theorem silentReversal (s : ℝ) :
    weight 6 s 2*3 + weight 6 s 4 = weight 6 s 1 + weight 6 s 3*3 := by
  unfold weight
  ring
end EquiSymbol.StripOrder
