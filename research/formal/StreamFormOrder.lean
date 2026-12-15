import Mathlib.Data.Real.Basic
import Mathlib.Algebra.Order.Field.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.BigOperators.Ring
import Mathlib.Data.Finset.Card
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-!
A stopped document address. We first allow any key at each nonterminal
position. The unrestricted mode can certify the exact mode without replacement.
No assumption about model quality is needed. The supplied weights are scores
after the local normalization. All statements are over the reals.
-/

namespace EquiSymbol.FormOrder
open Finset

variable {K : Type*}

noncomputable def score (l : ℕ → K → ℝ) (stop : ℕ → ℝ) (n : ℕ) (x : ℕ → K) : ℝ :=
  (∑ i ∈ range n, l i (x i)) + stop n

def legal (cap n : ℕ) (x : ℕ → K) : Prop :=
  n ≤ cap ∧ ∀ i < n, ∀ j < n, x i = x j → i = j

theorem upper (l : ℕ → K → ℝ) (stop : ℕ → ℝ) (n : ℕ) (top x : ℕ → K)
    (best : ∀ i < n, ∀ k, l i k ≤ l i (top i)) :
    score l stop n x ≤ score l stop n top := by
  unfold score
  apply add_le_add_right
  exact sum_le_sum (fun i hi => best i (mem_range.mp hi) (x i))

/-- Optimizing length on the unrestricted prefixes needs no search in key space.
If its best prefix is legal, it is a global restricted maximizer. -/
theorem certificate (l : ℕ → K → ℝ) (stop : ℕ → ℝ) (cap length : ℕ) (top : ℕ → K)
    (best : ∀ i < cap, ∀ k, l i k ≤ l i (top i))
    (h : ∀ n ≤ cap, score l stop n top ≤ score l stop length top)
    (safe : legal cap length top) :
    legal cap length top ∧
      ∀ n x, legal cap n x → score l stop n x ≤ score l stop length top := by
  refine ⟨safe, ?_⟩
  intro n x ok
  exact (upper l stop n top x (fun i hi => best i (lt_of_lt_of_le hi ok.1))).trans (h n ok.1)

/-- An exact location change acts on the keys and logits together. -/
theorem change_order {J : Type*} (e : K ≃ J) (l : ℕ → K → ℝ) (stop : ℕ → ℝ)
    (n : ℕ) (x : ℕ → K) :
    score (fun i j => l i (e.symm j)) stop n (e ∘ x) = score l stop n x := by
  simp [score]

theorem change_legal {J : Type*} (e : K ≃ J) (x : ℕ → K) (cap n : ℕ) :
    legal cap n (e ∘ x) ↔ legal cap n x := by
  simp [legal]

/-- The payload can be an image too rare to have a name. -/
theorem change_picture {J P : Type*} (e : K ≃ J) (picture : K → P) (x : ℕ → K) :
    (picture ∘ e.symm) ∘ (e ∘ x) = picture ∘ x := by
  funext i
  simp

theorem switch_picture [DecidableEq K] {P : Type*} (picture : K → P)
    (x : ℕ → K) (n : ℕ) (k : K) (other : P) :
    Function.update picture k other (x n) =
      if x n = k then other else picture (x n) := by
  simp [Function.update_apply]

/-- Normalization over the finite distinct stopped outputs. -/
theorem conditioned (A : Finset K) (w : K → ℝ)
    (hp : 0 < ∑ k ∈ A, w k) :
    (∑ i ∈ A, w i / (∑ k ∈ A, w k)) = 1 := by
  rw [← Finset.sum_div, div_self hp.ne']

theorem mode_iff (A : Finset K) (w : K → ℝ)
    (hp : 0 < ∑ k ∈ A, w k) (x y : K) :
    w x / (∑ k ∈ A, w k) ≤ w y / (∑ k ∈ A, w k) ↔ w x ≤ w y := by
  exact div_le_div_right hp

/-- Subtracting any common logit from all seven address scores preserves all
favoured addresses. Only the six-dimensional centred subspace is necessary. -/
theorem centre (u : Fin 7 → ℝ) (x y : Fin 7) :
    ((u x - (∑ i, u i) / 7) - (u y - (∑ i, u i) / 7)) = u x - u y := by ring

theorem centre_sum (u : Fin 7 → ℝ) :
    (∑ x, (u x - (∑ i, u i) / 7)) = 0 := by
  rw [sum_sub_distrib, sum_const]
  simp
  ring

/-- Count by extending or stopping with the number of available keys. -/
def orders : ℕ → ℕ
  | 0 => 1
  | n+1 => 1 + (n+1)*orders n

theorem six : orders 6 = 1957 := by decide

/-- With one key, locally preferring the key can give the inferior complete
list. A stopped sequence has to pay for its stop. -/
theorem greedy_miss :
    (2:ℝ)/5 < 3/5 ∧ (3:ℝ)/5 * (1/2) < 2/5 := by norm_num

end EquiSymbol.FormOrder

open EquiSymbol.FormOrder
#print axioms EquiSymbol.FormOrder.upper
#print axioms certificate
#print axioms change_order
#print axioms change_legal
#print axioms change_picture
#print axioms switch_picture
#print axioms conditioned
#print axioms mode_iff
#print axioms EquiSymbol.FormOrder.centre
#print axioms centre_sum
#print axioms six
#print axioms greedy_miss
