import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.BigOperators.Ring
import Mathlib.Data.Real.Basic
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Tactic.NormNum

/-!
An address model over intervals. Masked starts and endpoints have zero mass.
The position distribution is normalized before the conditional end. This
result concerns the most probable address, irrespective of the number
of intervals containing identical ink.
-/
namespace EquiSymbol.Visible

open Finset
noncomputable section

variable {I J : Type}

theorem normalized [Fintype I] [Fintype J] (p : I → ℝ) (r : I → J → ℝ)
    (hp : ∑ i, p i = 1) (hr : ∀ i, p i ≠ 0 → ∑ j, r i j = 1) :
    ∑ i, ∑ j, p i * r i j = 1 := by
  rw [← hp]
  refine sum_congr rfl ?_
  intro i _
  by_cases h : p i = 0
  · simp [h]
  · rw [← mul_sum, hr i h, mul_one]

theorem upper (x y : ℝ) (hx : 0 ≤ x) (hy : y ≤ 1) : x * y ≤ x :=
  mul_le_of_le_one_right hx hy

/-- The best omitted score is bounded by one marginal, even if almost all
    the conditional mass lies on one specific endpoint. -/
theorem prune (p : I → ℝ) (r : I → J → ℝ) (K : Set I) (best : ℝ)
    (hp : ∀ i, 0 ≤ p i) (hr : ∀ i j, r i j ≤ 1)
    (frontier : ∀ i, i ∉ K → p i < best)
    (i : I) (j : J) (h : best ≤ p i * r i j) : i ∈ K := by
  by_contra hn
  exact (not_lt_of_ge (h.trans (upper _ _ (hp i) (hr i j)))) (frontier i hn)

/-- Strictness retains *all* maximizing addresses. The order of ties
    can then be handled independently, including in another program. -/
theorem maxima (p : I → ℝ) (r : I → J → ℝ) (K : Set I) (best : ℝ)
    (hp : ∀ i, 0 ≤ p i) (hr : ∀ i j, r i j ≤ 1)
    (hit : ∃ a b, a ∈ K ∧ best ≤ p a * r a b)
    (frontier : ∀ i, i ∉ K → p i < best) (i : I) (j : J) :
    (∀ a b, p a * r a b ≤ p i * r i j) ↔
    i ∈ K ∧ ∀ a, a ∈ K → ∀ b, p a * r a b ≤ p i * r i j := by
  obtain ⟨u,v,inside,reach⟩ := hit
  constructor
  · intro h
    exact ⟨prune p r K best hp hr frontier i j (reach.trans (h u v)), fun a _ => h a⟩
  · rintro ⟨_,h⟩ a b
    by_cases f : a ∈ K
    · exact h a f b
    · exact (upper _ _ (hp a) (hr a b)).trans
        ((frontier a f).le.trans (reach.trans (h u inside v)))

theorem log_cut {p r best : ℝ} (end_log : r ≤ 0) (omitted : p < best) : p + r < best :=
  (add_le_of_nonpos_right end_log).trans_lt omitted

theorem keep_ties : (1:ℝ)/2*1 = 1/2 ∧ ¬ ((1:ℝ)/2*1 < 1/2) := by norm_num

theorem greedy_start_failure : (3:ℝ)/5 > 2/5 ∧ (3:ℝ)/5*(1/2) < 2/5*1 := by norm_num

theorem alias_failure : (4:ℝ)/10 > 3/10 ∧ (4:ℝ)/10 < 3/10 + 3/10 := by norm_num

end

/-!
The feedback law consumes a summary of the ink plus its width or a control
event. It must apply equally to preceding actions with different addresses.
-/
variable {W U A : Type}

theorem same_feedback (emit : A → W) (next : List W → U)
    {u v : List A} (same : u.map emit = v.map emit) (suffix : List A) :
    next ((u ++ suffix).map emit) = next ((v ++ suffix).map emit) := by
  rw [List.map_append, List.map_append, same]

theorem lose_order (f : W → ℕ) (a b c d : W) :
    (a, f a + f b + f c + f d, d) = (a, f a + f c + f b + f d, d) := by
  rw [Nat.add_right_comm (f a) (f b) (f c)]

end EquiSymbol.Visible
