import Mathlib.Data.Fintype.BigOperators
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/- Reading the stable part of a visual page before receiving a question. -/
noncomputable section
namespace EquiSymbol.PageFirst
open Finset

namespace Cache
variable {I V : Type} (page : Finset I)

def agrees (x y : I → V) : Prop := ∀ i ∈ page, x i = y i

def privateTo (f : (I → V) → I → V) : Prop :=
  ∀ x y, agrees page x y → agrees page (f x) (f y)

/-- A neighborhood may include arbitrary functions of every kept state
    but no key, value or normalizer term from an excluded position. -/
def layer (weight value : I → I → V → V → ℝ)
    (localMap : I → V → ℝ → V) (x : I → V) (i : I) : V :=
  localMap i (x i)
    ((∑ j ∈ page, weight i j (x i) (x j) * value i j (x i) (x j)) /
     (∑ j ∈ page, weight i j (x i) (x j)))

theorem masked_attention (w v : I → I → V → V → ℝ)
    (f : I → V → ℝ → V) : privateTo page (layer page w v f) := by
  intro x y h i hi
  unfold layer
  rw [h i hi]
  have den : (∑ j ∈ page, w i j (y i) (x j)) = ∑ j ∈ page, w i j (y i) (y j) := by
    exact sum_congr rfl (fun j hj => by rw [h j hj])
  have num : (∑ j ∈ page, w i j (y i) (x j) * v i j (y i) (x j)) =
             ∑ j ∈ page, w i j (y i) (y j) * v i j (y i) (y j) := by
    exact sum_congr rfl (fun j hj => by rw [h j hj])
  rw [den, num]

theorem stack (blocks : List ((I → V) → I → V))
    (ok : ∀ f ∈ blocks, privateTo page f) :
    privateTo page (fun x => blocks.foldl (fun a f => f a) x) := by
  induction blocks with
  | nil =>
    intro x y h
    exact h
  | cons f rest ih =>
    have a := ok f (by simp)
    have b := ih (by
      intro g hg
      apply ok g
      simp [hg])
    intro x y h
    exact b _ _ (a x y h)

theorem output_exact {x y : I → V} {A : Type}
    (blocks : List ((I → V) → I → V)) (ok : ∀ f ∈ blocks, privateTo page f)
    (input : agrees page x y) (ask : (I → V) → A)
    (read : ∀ u v, agrees page u v → ask u = ask v) :
    ask (blocks.foldl (fun a f => f a) x) = ask (blocks.foldl (fun a f => f a) y) :=
  read _ _ (stack page blocks ok x y input)
end Cache

namespace Target
variable {K : Type} [Fintype K]

def risk (a b p : K → ℝ) := ∑ k, ((p k - a k)^2 + (p k - b k)^2) / 2

/-- A question-free memory has an irreducible error on different targets. -/
theorem decompose (a b p : K → ℝ) :
    risk a b p = (∑ k, (p k - (a k + b k)/2)^2) + ∑ k, ((a k - b k)/2)^2 := by
  unfold risk
  rw [← sum_add_distrib]
  exact sum_congr rfl (fun _ _ => by ring)

theorem floor (a b p : K → ℝ) : (∑ k, ((a k - b k)/2)^2) ≤ risk a b p := by
  rw [decompose]
  exact le_add_of_nonneg_left (sum_nonneg (fun i _ => sq_nonneg _))

theorem unique (a b p : K → ℝ) :
    risk a b p = (∑ k, ((a k - b k)/2)^2) ↔ p = fun k => (a k + b k)/2 := by
  have aux (x y : ℝ) : x + y = y ↔ x = 0 := by constructor <;> intro h <;> linarith
  rw [decompose, aux]
  rw [sum_eq_zero_iff_of_nonneg (fun _ _ => sq_nonneg _)]
  simp [funext_iff,sub_eq_zero]

/-- An arbitrary innovation is permitted in each late state. Its common
    component is exactly the cross term ordinarily missed in adding risks. -/
theorem join_error (a b p u v : ℝ) :
    ((p+u-a)^2 + (p+v-b)^2)/2 =
      (p-(a+b)/2)^2 + ((u-(a-b)/2)^2 + (v-(b-a)/2)^2)/2
      + (p-(a+b)/2)*(u+v) := by ring

/-- The cost on independent heads still controls the reconstruction
    even when predicted innovations do not sum to zero. -/
theorem join_bound (a b p u v : ℝ) :
    ((p+u-a)^2 + (p+v-b)^2)/2 ≤
      2*((p-(a+b)/2)^2 + ((u-(a-b)/2)^2 + (v-(b-a)/2)^2)/2) := by
  nlinarith [sq_nonneg (p-(a+b)/2-(u-(a-b)/2)),sq_nonneg (p-(a+b)/2-(v-(b-a)/2))]

theorem difference_error (a b u v : ℝ) :
    ((u-(a-b)/2)^2 + (v-(b-a)/2)^2)/2 =
       ((u-v-(a-b))/2)^2 + ((u+v)/2)^2 := by ring

/-- The signed innovation alone fixes the paired comparison. Marginal
    biases for one address or one question cannot provide it. -/
theorem preference (p q a b u v : ℝ) :
    (p+a+u)+(q+b+v) > (p+b-u)+(q+a-v) ↔ u+v > 0 := by
  constructor <;> intro h <;> linarith

end Target
end EquiSymbol.PageFirst
