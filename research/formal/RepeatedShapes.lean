import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Real.Basic

/-!
A site and a possible common reading make up one edge of a star.
Integer excess costs are nonnegative. No bound on the number of readings
is needed for the sparse reduction. The number of observations is finite.
-/
namespace EquiSymbol.RepeatedShapes

open Finset

variable {I A : Type} [DecidableEq A]
variable (g : I → A → ℕ) (localBest : I → A) (C : ℕ)

def pay (i : I) (h a : A) := g i a + if a = h then 0 else C
def takeSite (h : A) (i : I) := if g i h < C then h else localBest i
def score (s : Finset I) (h : A) := ∑ i ∈ s, (C - g i h)
def cost (s : Finset I) (h : A) (x : I → A) := ∑ i ∈ s, pay g C i h (x i)

theorem edge (i : I) (h a : A) : C ≤ pay g C i h a + (C - g i h) := by
  unfold pay
  by_cases p : a = h
  · subst a
    rw [if_pos rfl]
    omega
  · rw [if_neg p]
    omega

theorem attains (i : I) (h : A) (z : g i (localBest i) = 0) :
    pay g C i h (takeSite g localBest C h i) + (C - g i h) = C := by
  unfold takeSite pay
  by_cases t : g i h < C
  · rw [if_pos t, if_pos rfl]
    omega
  · rw [if_neg t, z]
    split
    · next e => rw [e] at z; omega
    · omega

theorem lower (s : Finset I) (h : A) (x : I → A) :
    s.card * C ≤ cost g C s h x + score g C s h := by
  unfold cost score
  rw [← sum_add_distrib]
  simpa only [sum_const, smul_eq_mul] using
    (sum_le_sum (s := s) (fun i _ => edge g C i h (x i)))

theorem identity (s : Finset I) (h : A) (z : ∀ i ∈ s, g i (localBest i) = 0) :
    cost g C s h (takeSite g localBest C h) + score g C s h = s.card * C := by
  unfold cost score
  rw [← sum_add_distrib]
  simpa only [sum_const, smul_eq_mul] using
    (sum_congr (s₁ := s) rfl (fun i hi => attains g localBest C i h (z i hi)))

theorem all_ties (s : Finset I) (h : A) (z : ∀ i ∈ s, g i (localBest i) = 0) :
    (∀ k x, cost g C s h (takeSite g localBest C h) ≤ cost g C s k x) ↔
    ∀ k, score g C s k ≤ score g C s h := by
  have H := identity g localBest C s h z
  constructor
  · intro p k
    have K := identity g localBest C s k z
    have R := p k (takeSite g localBest C k)
    omega
  · intro q k x
    have K := lower g C s k x
    have R := q k
    omega

omit [DecidableEq A] in
theorem present (s : Finset I) (h : A) (z : ∀ i ∈ s, g i (localBest i) = 0)
    (ne : s.Nonempty) (pos : 0 < C) (winner : ∀ k, score g C s k ≤ score g C s h) :
    ∃ i ∈ s, g i h < C := by
  obtain ⟨j, hj⟩ := ne
  have b : C - g j (localBest j) ≤ score g C s (localBest j) :=
    single_le_sum (f := fun i => C - g i (localBest j)) (fun _ _ => Nat.zero_le _) hj
  have p := winner (localBest j)
  rw [z j hj] at b
  by_contra miss
  have zero : score g C s h = 0 := by
    apply sum_eq_zero
    intro i hi
    exact Nat.sub_eq_zero_of_le (le_of_not_gt (fun lt => miss ⟨i,hi,lt⟩))
  omega

omit [DecidableEq A] in
theorem stable [DecidableEq I] (s : Finset I) (h : A) (j : I) (fresh : j ∉ s)
    (gap : ∀ k, k ≠ h → score g C s k + C < score g C s h) :
    ∀ k, k ≠ h → score g C (insert j s) k < score g C (insert j s) h := by
  intro k diff
  have p := gap k diff
  unfold score at *
  rw [sum_insert fresh, sum_insert fresh]
  omega

end EquiSymbol.RepeatedShapes
