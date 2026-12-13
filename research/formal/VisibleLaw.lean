import Mathlib.Data.Real.Basic
import Mathlib.Algebra.BigOperators.Ring
import Mathlib.Algebra.Order.Field.Basic
import Mathlib.Tactic.NormNum

/-!
At a fixed history each leaf is one candidate action, after summing over
exchangeable source positions. A leaf is identified by its path of pixel
arrays including a final delimiter. The lexical and local delimiters differ.
No probability on text prefixes across different histories is assumed.
-/
namespace EquiSymbol.VisibleLaw
noncomputable section
open Finset

/-- All of the outgoing probabilities at a non-null node sum to one.
The subtree for a given edge may contain several tokenizations of the
first mark. Zero mass subtrees need no further transitions. -/
theorem next_sum {A E : Type*} [DecidableEq E] [Fintype E]
    (active : Finset A) (p : A → ℝ) (label : A → E)
    (hne : ∑ i ∈ active, p i ≠ 0) :
    ∑ e : E, ((∑ i ∈ active, if label i = e then p i else 0) /
             ∑ i ∈ active, p i) = 1 := by
  rw [← Finset.sum_div, Finset.sum_comm]
  simpa using div_self hne

/-- Both the visual letter choices and the delimiter contribute to the
likelihood of a fully resolved action. Depth counts every such event. -/
theorem chain (mass : ℕ → ℝ) (n : ℕ)
    (h : ∀ k < n, mass k ≠ 0) :
    mass 0 * ∏ i ∈ range n, (mass (i+1) / mass i) = mass n := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [Finset.prod_range_succ, ← mul_assoc, ih (fun k hk => h k (Nat.lt_succ_of_lt hk)),
      mul_comm, div_mul_cancel₀ _ (h n (Nat.lt_succ_self n))]

/-- At each split a champion of an edge is in the edge and beats every
leaf of that colour. Score can include a lexicographic tie priority. -/
theorem refine {A E S : Type*} [Preorder S]
    (active : A → Prop) (label : A → E) (s : A → S)
    (champ : E → A) (winner : E)
    (inside : ∀ e, active (champ e) ∧ label (champ e) = e)
    (beats : ∀ a, active a → s a ≤ s (champ (label a)))
    (best : ∀ e, s (champ e) ≤ s (champ winner)) :
    (active (champ winner) ∧ label (champ winner) = winner) ∧
    ∀ a, active a → s a ≤ s (champ winner) :=
  ⟨inside winner, fun a ha => le_trans (beats a ha) (best (label a))⟩

/-- The recursively recovered leaf in the best child is also globally best. -/
theorem descend {A E S : Type*} [Preorder S]
    (active : A → Prop) (label : A → E) (s : A → S)
    (winner : E) (champ selected : A)
    (top : (active champ ∧ label champ = winner) ∧
        ∀ a, active a → s a ≤ s champ)
    (below : (active selected ∧ label selected = winner) ∧
        ∀ a, active a → label a = winner → s a ≤ s selected) :
    active selected ∧ ∀ a, active a → s a ≤ s selected :=
  ⟨below.1.1, fun a ha => le_trans (top.2 a ha)
    (below.2 champ top.1.1 top.1.2)⟩

/-- Two distinct leaves have the same initial mark. Peak and mass
select strictly different branches, even on a normalized positive law. -/
theorem reversal :
    let a : ℝ := 3/10
    let b : ℝ := 3/10
    let c : ℝ := 4/10
    a+b+c=1 ∧ max a b < c ∧ c < a+b := by
  norm_num

end
end EquiSymbol.VisibleLaw
