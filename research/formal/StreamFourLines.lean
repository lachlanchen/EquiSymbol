import Mathlib.Data.ZMod.Basic
import Mathlib.Data.Real.Basic
import Mathlib.Algebra.BigOperators.Ring
import Mathlib.Tactic.Ring

/-!
The actual four coordinates of the contextual reader. All legal pairs may
be used and decoding may restrict them to any subset. The feature geometry
is exact for indicator vectors, independently of learned table values.
-/
namespace EquiSymbol.FourLines
open Finset

abbrev K := ZMod 193
abbrev Label := K × K
def slope (x : Label) := x.1 + x.2
def last (x : Label) := x.1 + 2*x.2

theorem twice {b d : K} (h : 2*b = 2*d) : b = d := by
  have inv : (97:K)*2=1 := by decide
  have r := congrArg (fun z : K => 97*z) h
  simpa only [← mul_assoc, inv, one_mul] using r

theorem line_pair {x y : Label} (u : slope x = slope y) (v : last x = last y) : x=y := by
  have t : x.2=y.2 := by
    have base (z : Label) : last z = slope z + z.2 := by
      unfold last slope
      ring
    rw [base,base,u] at v
    exact add_left_cancel v
  unfold slope at u
  rw [t] at u
  exact Prod.ext (add_right_cancel u) t

def same (a b : K) : ℕ := if a=b then 1 else 0

def hits (x y : Label) : ℕ :=
  same x.1 y.1 + same x.2 y.2 + same (slope x) (slope y) + same (last x) (last y)

/-- Covers all six choices of two received coordinates. -/
theorem recover {x y : Label} (h : 2 ≤ hits x y) : x=y := by
  by_cases a : x.1=y.1
  · by_cases b : x.2=y.2
    · exact Prod.ext a b
    · have c : slope x ≠ slope y := by
        unfold slope
        rw [a]
        exact fun e => b (add_left_cancel e)
      have d : last x ≠ last y := by
        unfold last
        rw [a]
        exact fun e => b (twice (add_left_cancel e))
      simp [hits,same,a,b,c,d] at h
  · by_cases b : x.2=y.2
    · have c : slope x ≠ slope y := by
        unfold slope
        rw [b]
        exact fun e => a (add_right_cancel e)
      have d : last x ≠ last y := by
        unfold last
        rw [b]
        exact fun e => a (add_right_cancel e)
      simp [hits,same,a,b,c,d] at h
    · by_cases c : slope x=slope y
      · by_cases d : last x=last y
        · exact line_pair c d
        · simp [hits,same,a,b,c,d] at h
      · by_cases d : last x=last y <;> simp [hits,same,a,b,c,d] at h

def bit (u i : K) : ℤ := if u=i then 1 else 0

def dist (a b : K) : ℤ := ∑ i : K, (bit a i - bit b i)^2

theorem one_block (a b : K) : dist a b = 2 - 2*(same a b : ℤ) := by
  have r (i : K) : (bit a i - bit b i)^2 =
      bit a i + bit b i - 2*bit a i * bit b i := by
    by_cases p : a=i <;> by_cases q : b=i <;> simp [bit,p,q]
  unfold dist
  simp_rw [r]
  rw [sum_sub_distrib,sum_add_distrib]
  have s (z : K) : ∑ i : K, bit z i = 1 := by simp [bit]
  rw [s,s]
  simp [bit,same, mul_ite, ite_mul]

def distance (x y : Label) :=
  dist x.1 y.1 + dist x.2 y.2 + dist (slope x) (slope y) + dist (last x) (last y)

/-- These are the only squared distances for different legal addresses. -/
theorem spectrum {x y : Label} (ne : x ≠ y) : distance x y = 6 ∨ distance x y = 8 := by
  have b : ¬ 2 ≤ hits x y := fun k => ne (recover k)
  have t : distance x y = 8-2*(hits x y : ℤ) := by
    simp only [distance,one_block,hits,Nat.cast_add]
    ring
  omega

/-- This construction cannot be described as a regular simplex. -/
theorem both : hits (0,0) (1,0) = 1 ∧ hits (0,0) (1,1) = 0 := by decide

namespace Projection
variable {I J : Type} [DecidableEq J]

/-- Each component table may be expanded into a full weight before a
    matrix product. Its adjoint pools every legal address on the line. -/
theorem shared_row (s : Finset I) (rows : I → J) (g : I → ℝ)
    (w : J → ℝ) [Fintype J] :
    ∑ i ∈ s, g i * w (rows i) / 2 =
      ∑ j : J, (∑ i ∈ s, if rows i=j then g i else 0) * w j / 2 := by
  simp_rw [Finset.sum_mul,Finset.sum_div]
  rw [Finset.sum_comm (s := univ) (t := s)]
  simp [ite_mul, ← Finset.sum_div]

omit [DecidableEq J] in
theorem lift (s : Finset I) (h a b c d : I → ℝ) :
    ∑ i ∈ s, h i * ((a i + b i + c i + d i) / 2) =
      ((∑ i ∈ s, h i * a i) + (∑ i ∈ s, h i * b i) +
       (∑ i ∈ s, h i * c i) + (∑ i ∈ s, h i * d i)) / 2 := by
  simp only [← mul_div_assoc, mul_add, ← Finset.sum_div, Finset.sum_add_distrib]
end Projection

theorem learned_bill : 4*193*(192+1) = 148996 ∧
    45*(4*193*(192+1)) < 34840*(192+1) := by decide

end EquiSymbol.FourLines
