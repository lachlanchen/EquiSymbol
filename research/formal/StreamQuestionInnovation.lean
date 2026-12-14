import Mathlib.Algebra.BigOperators.Ring
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
A question fixes an array of keys. Append the identity as extra rows to
encode the unit ridge penalty. The observation in each of those rows is
zero. Work with one value coordinate. No assumption on the incoming key
or the rank of the original array. We assume both linear solves are exact.
-/
namespace EquiSymbol.QuestionInnovation

variable {I D : Type} [Fintype I] [Fintype D]

def dot (x y : I → ℝ) := ∑ i, x i * y i

def energy (x : I → ℝ) := ∑ i, (x i)^2

lemma positive (x : I → ℝ) : 0 ≤ energy x :=
  Finset.sum_nonneg (fun _ _ => sq_nonneg _)

lemma expand (p q : I → ℝ) (t : ℝ) :
    energy (fun i => p i - t * q i) =
    energy p - 2*t * dot p q + t^2 * energy q := by
  simp only [energy, dot, Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro i _
  ring

lemma sumDirection (x y z : I → ℝ) :
    dot x (fun i => y i - z i) = dot x y - dot x z := by
  simp only [dot, mul_sub, Finset.sum_sub_distrib]

lemma shift (x w g : I → ℝ) (t : ℝ) :
    dot x (fun i => w i + t * g i) = dot x w + t * dot x g := by
  simp only [dot, Finset.mul_sum, ← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro i _
  ring

def err (X : I → D → ℝ) (y : I → ℝ) (w : D → ℝ) :=
  fun i => dot (X i) w - y i

def normal (X : I → D → ℝ) (y : I → ℝ) (w : D → ℝ) :=
  ∀ d, dot (err X y w) (fun i => dot (X i) d) = 0

def represents (X : I → D → ℝ) (k g : D → ℝ) :=
  ∀ d, dot (fun i => dot (X i) d) (fun i => dot (X i) g) = dot k d

variable (X : I → D → ℝ) (y : I → ℝ) (w k g : D → ℝ)

theorem displacement (ok : normal X y w) (u : D → ℝ) :
    energy (err X y u) = energy (err X y w) +
      energy (fun i => dot (X i) (fun j => u j - w j)) := by
  have h : err X y u =
      fun i => err X y w i - (-1)*dot (X i) (fun j => u j - w j) := by
    funext i
    rw [sumDirection]
    unfold err
    ring
  rw [h, expand, ok]
  ring

theorem minimizes (ok : normal X y w) (u : D → ℝ) :
    energy (err X y w) ≤ energy (err X y u) := by
  rw [displacement X y w ok u]
  exact le_add_of_nonneg_right (positive _)

theorem leverage (solved : represents X k g) :
    energy (fun i => dot (X i) g) = dot k g := by
  rw [← solved g]
  simp only [energy, dot, pow_two]

theorem denominator (solved : represents X k g) : 0 < 1 + dot k g := by
  rw [← leverage X k g solved]
  exact add_pos_of_pos_of_nonneg zero_lt_one (positive _)

lemma completion (q r h a : ℝ) (hp : 0 < 1 + h) (ha : a = r / (1 + h)) :
    (q - r)^2 =
      r^2 / (1+h) - 2*a*q + a^2*h + (q - a*h)^2 := by
  rw [ha]
  have hne := ne_of_gt hp
  field_simp
  ring

def joint (v : ℝ) (u : D → ℝ) := energy (err X y u) + (dot k u - v)^2

theorem gap (v : ℝ) (ok : normal X y w) (solved : represents X k g)
    (u : D → ℝ) (a : ℝ) (ha : a = (v-dot k w) / (1+dot k g)) :
    joint X y k v u = energy (err X y w) + (v-dot k w)^2/(1+dot k g)
      + energy (fun i => dot (X i) (fun j => u j - w j) - a*dot (X i) g)
      + (dot k u - dot k w - a * dot k g)^2 := by
  unfold joint
  rw [displacement X y w ok u, expand, solved, leverage X k g solved, sumDirection]
  have c := completion (dot k u - dot k w) (v-dot k w) (dot k g) a
    (denominator X k g solved) ha
  rw [show dot k u - dot k w - (v - dot k w) = dot k u - v by ring] at c
  rw [c]
  ring

theorem bound (v : ℝ) (ok : normal X y w) (solved : represents X k g) (u : D → ℝ) :
    energy (err X y w) + (v-dot k w)^2/(1+dot k g) ≤ joint X y k v u := by
  rw [gap X y w k g v ok solved u _ rfl]
  exact le_trans (le_add_of_nonneg_right (positive _)) (le_add_of_nonneg_right (sq_nonneg _))

theorem attained (v : ℝ) (ok : normal X y w) (solved : represents X k g)
    (a : ℝ) (ha : a = (v-dot k w) / (1+dot k g)) :
    joint X y k v (fun j => w j + a * g j) =
      energy (err X y w) + (v-dot k w)^2/(1+dot k g) := by
  rw [gap X y w k g v ok solved _ a ha, shift]
  have h (i : I) :
      dot (X i) (fun j => w j + a * g j - w j) - a*dot (X i) g = 0 := by
    rw [sumDirection, shift]
    ring
  simp only [h, energy]
  simp

theorem capacity :
    381666 + 64*32 + 114*96 + 97*64 = 400866 ∧
    400866 * 100 ≤ (40566178 : ℕ) ∧ (40566178 : ℕ) < 400866*102 := by decide

end EquiSymbol.QuestionInnovation
