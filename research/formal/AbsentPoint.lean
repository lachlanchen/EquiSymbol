import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum

/-! Two visible subjects, and the same page with the subject erased.
The last address is trained as an ordinary site. An empty location
uses up probability before pooling. This is a statement about model
mass, not a guarantee of real-world calibration. -/

noncomputable section
open Finset
open scoped Classical
namespace EquiSymbol.AbsentPoint

variable {K : Type}

def kept (s : Finset K) (q : K → ℝ) (a : K) (ok : K → Prop) : ℝ :=
  ∑ j ∈ s, if j ≠ a ∧ ok j then q j else 0

/-- A partial search may add arbitrarily many addresses with the same title.
An unavailable last site is not one of them. -/
theorem outside (s : Finset K) (q : K → ℝ) (a : K) (ha : a ∈ s)
    (h : ∀ j ∈ s, 0 ≤ q j) (unit : ∑ j ∈ s, q j = 1) (ok : K → Prop) :
    q a + kept s q a ok ≤ 1 := by
  have single : ∑ j ∈ s, (if j = a then q j else 0) = q a := by
    rw [sum_eq_single_of_mem a ha]
    · simp
    · intro j _ hne
      exact if_neg hne
  unfold kept
  rw [← single, ← unit, ← sum_add_distrib]
  apply sum_le_sum
  intro j hj
  by_cases e : j = a
  · simp [e]
  · by_cases k : ok j <;> simp [e,k,h j hj]

/-- A null majority precludes even the best completion under the original
pair rule. This conclusion would fail after renormalizing the surviving mass. -/
theorem reject (s : Finset K) (q : K → ℝ) (a : K) (ha : a ∈ s)
    (h : ∀ j ∈ s, 0 ≤ q j) (unit : ∑ j ∈ s, q j = 1) (ok : K → Prop)
    (v : ℝ) (hv : v ≤ 1) (erased : 1/2 ≤ q a) :
    ¬ (3/2 < kept s q a ok + v) := by
  have hq := outside s q a ha h unit ok
  linarith

/-- A geometric certificate for a strip of W pixels, with up to twelve
lines. Account for up to one extra pixel from clamping each line to
width one. The displacement is in strides of eight pixels. -/
theorem off_line (w n widths x dx : ℝ) (cap : n ≤ 12)
    (packed : widths ≤ w - 16 - 12*n + n)
    (within : x < 8 + widths + 12*(n-1)) (offset : -(1/2) ≤ dx) :
    x < w - 4 + 8*dx := by
  linarith

/-- If a predictor ignores erasure then all three inputs put the same
mass q on the off-page location. Even if both visible copies map every
other location correctly, their three success masses have bounded
product. No independence of attention and the caption path is assumed. -/
theorem blind_product (q a b : ℝ) (zero : 0 ≤ q) (ha : 0 ≤ a) (hb : 0 ≤ b)
    (left : a + q ≤ 1) (right : b + q ≤ 1) :
    q * a * b ≤ 4/27 := by
  have m : a * b ≤ (1-q)*(1-q) :=
    mul_le_mul (by linarith) (by linarith) hb (by linarith)
  have rem : 0 ≤ (4 - 3*q) * (3*q-1)^2 :=
    mul_nonneg (by linarith) (sq_nonneg _)
  have h := mul_le_mul_of_nonneg_left m zero
  linarith

/-- The constant cannot be reduced for the class of visible successes
that only require avoiding the margin. -/
theorem tight :
    ∃ q a b : ℝ, 0 ≤ q ∧ 0 ≤ a ∧ 0 ≤ b ∧ a+q=1 ∧ b+q=1 ∧ q*a*b=4/27 := by
  refine ⟨1/3,2/3,2/3,?_⟩
  norm_num

/-- A robust version. The loss of margin mass on the two visible copies
must account for any excess over 4/27. Rates are per triplet.
The u and v can be any upper bounds, including total variation. -/
theorem reveal_gap (q r t a b u v : ℝ)
    (q0 : 0 ≤ q) (q1 : q ≤ 1) (t0 : 0 ≤ t)
    (b0 : 0 ≤ b) (left : a+r ≤ 1) (right : b+t ≤ 1)
    (u0 : 0 ≤ u) (v0 : 0 ≤ v) (du : q-r ≤ u) (dv : q-t ≤ v) :
    q*a*b - 4/27 ≤ u+v := by
  have h := blind_product q (1-q) (1-q) q0 (by linarith) (by linarith)
    (by linarith) (by linarith)
  have hx : a*b ≤ (1-q+u)*b :=
    mul_le_mul_of_nonneg_right (by linarith) b0
  have hy : (1-q)*b ≤ (1-q)*(1-q+v) :=
    mul_le_mul_of_nonneg_left (by linarith) (by linarith)
  have hu : u*b ≤ u := by
    simpa using mul_le_mul_of_nonneg_left (show b ≤ 1 by linarith) u0
  have hv : (1-q)*v ≤ v := by
    simpa using mul_le_mul_of_nonneg_right (show 1-q ≤ 1 by linarith) v0
  have bound : a*b ≤ (1-q)*(1-q) + (u+v) := by linarith
  have z := mul_le_mul_of_nonneg_left bound q0
  have small : q*(u+v) ≤ u+v := by
    simpa using mul_le_mul_of_nonneg_right q1 (add_nonneg u0 v0)
  linarith

end EquiSymbol.AbsentPoint
