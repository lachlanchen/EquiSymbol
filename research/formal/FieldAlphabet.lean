import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.LinearCombination

/-! Each printed field admits two actions. A single regular simplex forces its
row contrasts and its resolution choices into orthogonal spaces. All quantities
are over the reals. s enumerates the hidden coordinates. -/

noncomputable section
open Finset
namespace EquiSymbol.FieldAlphabet

variable {D : Type}
def dot (s : Finset D) (u v : D → ℝ) := ∑ k ∈ s, u k * v k
def add (u v : D → ℝ) := fun k => u k + v k
def join (r a : ℝ) (u v : D → ℝ) := fun k => r * (u k + a * v k)

theorem expansion (s : Finset D) (x y z w : D → ℝ) (r a b : ℝ) :
    dot s (join r a x y) (join r b z w) =
    r^2 * (dot s x z + b * dot s x w + a * dot s y z + a*b * dot s y w) := by
  unfold dot join
  simp only [mul_sum, ← sum_add_distrib]
  refine sum_congr rfl fun i _ => ?_
  ring

/-- The same extra vector, of squared norm 1/n, fills the missing normal. -/
theorem lift (s : Finset D) (x y e : D → ℝ) (c d : ℝ)
    (v : dot s x y = d-c) (ex : dot s x e = 0) (ey : dot s e y = 0)
    (ee : dot s e e = c) : dot s (add x e) (add y e) = d := by
  have h : dot s (add x e) (add y e) =
      dot s x y + dot s x e + dot s e y + dot s e e := by
    unfold add dot
    simp only [← sum_add_distrib]
    refine sum_congr rfl fun i _ => ?_
    ring
  rw [h,v,ex,ey,ee]
  ring

/-- d is one for the same row, zero otherwise. a,b are resolution signs.
The Gram entry is 1-1/(2n) for identical actions, -1/(2n) for unequal ones. -/
theorem product (s : Finset D) (x y z w : D → ℝ) (c d r a b : ℝ)
    (uu : dot s x z = d - c) (uw : dot s x w = 0) (wu : dot s y z = 0)
    (ww : dot s y w = d) (hr : r^2=1/2) :
    dot s (join r a x y) (join r b z w) = d * ((1+a*b)/2) - c/2 := by
  rw [expansion, uu, uw, wu, ww, hr]
  ring

theorem same_action (a : ℝ) (ha : a^2 = 1) : (1+a*a)/2=1 := by
  rw [← sq, ha]
  norm_num

theorem other_resolution (a : ℝ) (ha : a^2 = 1) : (1+a*(-a))/2=0 := by
  rw [mul_neg, ← sq, ha]
  ring

theorem separation (s : Finset D) (x y : D → ℝ) (c : ℝ)
    (a : dot s x x = 1-c) (b : dot s y y = 1-c) (xy : dot s x y = -c) :
    ∑ i ∈ s, (x i - y i)^2 = 2 := by
  calc
    _ = dot s x x - 2 * dot s x y + dot s y y := by
      unfold dot
      simp only [mul_sum, ← sum_sub_distrib, ← sum_add_distrib]
      refine sum_congr rfl fun i _ => ?_
      ring
    _ = _ := by rw [a,b,xy]; ring

/-- Conversely any such regular paired frame recovers a regular row code,
an orthonormal set of resolution axes and zero between the two subspaces.
Here c=1/(2n). The four hypotheses are the four cross inner products. -/
theorem necessity (s : Finset D) (x y z w : D → ℝ) (c d r : ℝ)
    (pp : dot s x z = d - c) (pm : dot s x w = -c)
    (mp : dot s y z = -c) (mm : dot s y w = d - c)
    (hr : r^2=1/2) :
    dot s (join r 1 x y) (join r 1 z w) = d - 2*c ∧
    dot s (join r (-1) x y) (join r (-1) z w) = d ∧
    dot s (join r 1 x y) (join r (-1) z w) = 0 := by
  simp only [expansion, pp,pm,mp,mm,hr]
  constructor
  · ring
  constructor <;> ring

/-- A different grouping of the actions can be reconstructed by the same
orthogonal change of coordinates. -/
theorem invert (r : ℝ) (x y : D → ℝ) (hr : r^2=1/2) :
    join r 1 (join r 1 x y) (join r (-1) x y) = x ∧
    join r (-1) (join r 1 x y) (join r (-1) x y) = y := by
  constructor
  · funext i
    unfold join
    linear_combination 2 * x i * hr
  · funext i
    unfold join
    linear_combination 2 * y i * hr

/-- The row component cancels in the comparison of the two resolutions. -/
theorem local_contrast (s : Finset D) (x y q : D → ℝ) (r : ℝ) :
    dot s (join r 1 x y) q - dot s (join r (-1) x y) q = 2*r * dot s y q := by
  unfold join dot
  rw [← sum_sub_distrib,mul_sum]
  refine sum_congr rfl fun i _ => ?_
  ring

/-- Unique inverse on decisions follows under packet-level injectivity. -/
theorem from_display {A P : Type} (emit : A → P) (inside : A → Prop)
    (same : ∀ x y, inside x → inside y → emit x = emit y → x=y)
    (a b : A) (p : P) (ha : inside a) (hb : inside b)
    (write : emit a = p) (receive : emit b = p) : b = a :=
  same _ _ hb ha (receive.trans write.symm)

end EquiSymbol.FieldAlphabet
end
