import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! A regular frame measured on the current page. The calculations concern
finite real vector spaces. Check the hypotheses numerically for polar factors.
The earlier PageAlphabet file treats bijective relabelling of address ports. -/

noncomputable section
open Finset
namespace EquiSymbol.PageFrame

variable {I D : Type}
def dot (s : Finset D) (u v : D → ℝ) := ∑ k ∈ s, u k * v k
def gap (s : Finset D) (u v : D → ℝ) := ∑ k ∈ s, (u k - v k)^2
def blend (a b : ℝ) (u v : D → ℝ) := fun k => a * u k + b * v k
def draw (t : Finset I) (Z : I → D → ℝ) (q : I → ℝ) :=
  fun k => ∑ i ∈ t, q i * Z i k

theorem flip (s : Finset D) (u v : D → ℝ) : dot s u v = dot s v u :=
  sum_congr rfl fun _ _ => mul_comm _ _

theorem nonnegative (s : Finset D) (u v : D → ℝ) : 0 ≤ gap s u v :=
  sum_nonneg fun _ _ => sq_nonneg _

theorem expand (s : Finset D) (u v : D → ℝ) :
    gap s u v = dot s u u - 2 * dot s u v + dot s v v := by
  unfold gap dot
  simp only [mul_sum, ← sum_sub_distrib, ← sum_add_distrib]
  refine sum_congr rfl fun i _ => ?_
  ring

theorem preserve (s : Finset D) (a b : ℝ) (u v x y : D → ℝ)
    (unit : a^2 + b^2 = 1) (perp : dot s u y = 0) (other : dot s v x = 0)
    (eq : dot s u x = dot s v y) :
    dot s (blend a b u v) (blend a b x y) = dot s u x := by
  calc
    _ = a^2 * dot s u x + (a*b) * (dot s u y + dot s v x) + b^2 * dot s v y := by
      unfold blend dot
      simp only [← sum_add_distrib, mul_sum]
      refine sum_congr rfl fun i _ => ?_
      ring
    _ = (a^2 + b^2) * dot s u x := by rw [perp, other, ← eq]; ring
    _ = _ := by rw [unit, one_mul]

theorem code_distance (s : Finset D) (u v : D → ℝ) (c : ℝ)
    (left : dot s u u = 1-c) (right : dot s v v = 1-c)
    (cross : dot s u v = -c) : gap s u v = 2 := by
  rw [expand, left, right, cross]
  ring

theorem shift_distance (s : Finset D) (a b : ℝ) (u v w : D → ℝ)
    (different : gap s v w = 2) :
    gap s (blend a b u v) (blend a b u w) = 2*b^2 := by
  rw [← different]
  unfold gap blend
  rw [sum_mul]
  refine sum_congr rfl fun i _ => ?_
  ring

theorem balanced (a b : ℝ) (unit : a^2 + b^2 = 1) :
    min (a^2) (b^2) ≤ 1 / 2 := by
  have h := min_le_left (a^2) (b^2)
  have g := min_le_right (a^2) (b^2)
  linarith

theorem attain (a b : ℝ) (unit : a^2 + b^2 = 1) (same : a^2 = b^2) :
    min (a^2) (b^2) = 1/2 := by
  rw [same, min_self]
  linarith

theorem synthesis (s : Finset D) (t : Finset I) (Z : I → D → ℝ) (q : I → ℝ) (h : D → ℝ) :
    dot s (draw t Z q) h = ∑ i ∈ t, q i * dot s (Z i) h := by
  unfold dot draw
  simp only [sum_mul, mul_sum, mul_assoc]
  rw [sum_comm]

theorem recover [DecidableEq I] (s : Finset D) (t : Finset I) (Z : I → D → ℝ)
    (q : I → ℝ) (c : ℝ) (center : ∑ i ∈ t, q i = 0)
    (gram : ∀ i ∈ t, ∀ j ∈ t, dot s (Z i) (Z j) = (if i=j then 1 else 0) - c)
    (j : I) (mem : j ∈ t) :
    dot s (draw t Z q) (Z j) = q j := by
  rw [synthesis]
  calc
    _ = ∑ i ∈ t, (q i * (if i=j then (1:ℝ) else 0) - q i * c) := by
      refine sum_congr rfl fun i hi => ?_
      rw [gram i hi j mem, mul_sub]
    _ = q j := by
      rw [sum_sub_distrib, ← sum_mul, center, zero_mul, sub_zero]
      simp [mul_ite, mem]

theorem exact_energy (s : Finset D) (t : Finset I) (Z : I → D → ℝ) (q : I → ℝ)
    (reads : ∀ j ∈ t, dot s (draw t Z q) (Z j) = q j) :
    dot s (draw t Z q) (draw t Z q) = ∑ i ∈ t, (q i)^2 := by
  rw [synthesis]
  refine sum_congr rfl fun i hi => ?_
  rw [flip, reads i hi, sq]

theorem minimum_energy (s : Finset D) (t : Finset I) (Z : I → D → ℝ)
    (q : I → ℝ) (h : D → ℝ)
    (reads : ∀ j ∈ t, dot s (draw t Z q) (Z j) = q j)
    (same : ∀ j ∈ t, dot s h (Z j) = q j) :
    dot s h h = (∑ i ∈ t, (q i)^2) + gap s (draw t Z q) h := by
  have xy : dot s (draw t Z q) h = ∑ i ∈ t, (q i)^2 := by
    rw [synthesis]
    refine sum_congr rfl fun i hi => ?_
    rw [flip, same i hi, sq]
  rw [expand, xy, exact_energy s t Z q reads]
  ring

theorem gate_total (t : Finset I) (d p : I → ℝ) (g : ℝ)
    (normalized : ∑ i ∈ t, p i = 1) :
    (∑ i ∈ t, (1-g)*d i) + (∑ i ∈ t, (g*(∑ j ∈ t, d j))*p i) = ∑ i ∈ t, d i := by
  rw [← mul_sum, ← mul_sum, normalized]
  ring

theorem choose_original (p q g : ℝ) (positive : 0 < g) :
    g * p < g * q ↔ p < q := mul_lt_mul_left positive

end EquiSymbol.PageFrame
