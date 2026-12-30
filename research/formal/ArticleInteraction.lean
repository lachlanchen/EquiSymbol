import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith

/-!
A feature intervention common to all regions of a paper. No assumption
is made about how the nonlinear energy was learned. The score compares
each observation with its own erased view. A detached region can still
contain a correct answer. The bound below quantifies how little total
probability one can assign it in the presence of other detached regions.
-/

namespace EquiSymbol.ArticleInteraction

open Finset

variable {X I : Type}

noncomputable def link (erase : X → X) (f : X → ℝ) (x : X) : ℝ :=
  f x - f (erase x)

theorem fixed_point (erase : X → X) (f : X → ℝ) {x : X} (h : erase x = x) :
    link erase f x = 0 := by
  simp [link, h]

theorem projection (erase : X → X) (f : X → ℝ)
    (h : ∀ x, erase (erase x) = erase x) :
    link erase (link erase f) = link erase f := by
  funext x
  simp [link, h]

theorem bias_kernel (erase : X → X) (f g : X → ℝ) :
    link erase f = link erase g ↔
    ∀ x, f x - g x = f (erase x) - g (erase x) := by
  constructor
  · intro h x
    have e := congrFun h x
    unfold link at e
    linarith
  · intro h
    funext x
    unfold link
    linarith only [h x]

theorem additive_invariance (erase : X → X) (f g : X → ℝ)
    (h : ∀ x, g (erase x) = g x) : link erase (fun x => f x + g x) = link erase f := by
  rw [bias_kernel]
  intro x
  simp [h]

theorem unique_separation (erase : X → X) (f signal context : X → ℝ)
    (eq : ∀ x, f x = signal x + context x) (vanish : ∀ x, signal (erase x) = 0)
    (retain : ∀ x, context (erase x) = context x) :
    signal = link erase f ∧ context = f ∘ erase := by
  constructor <;> funext x <;> simp [link, Function.comp_def, eq, retain, vanish]

-- A stricter connection requirement is not in general a harmless filter.
-- All detached observations share the same numerator 1.
noncomputable def weight (score : I → ℝ) (ids : Finset I) : ℝ :=
  ∑ i ∈ ids, Real.exp (score i)

theorem weight_detached (score : I → ℝ) (ids : Finset I)
    (h : ∀ i ∈ ids, score i = 0) : weight score ids = (ids.card : ℝ) := by
  have e : weight score ids = ∑ _i ∈ ids, (1 : ℝ) := by
    apply Finset.sum_congr rfl
    intro i hi
    rw [h i hi, Real.exp_zero]
  simpa using e

theorem support_bound (score : I → ℝ) {valid detached gold : Finset I}
    (subset : detached ⊆ valid) (subgold : gold ⊆ detached)
    (nonempty : detached.Nonempty) (h : ∀ i ∈ detached, score i = 0) :
    weight score gold / weight score valid ≤ (gold.card : ℝ) / detached.card := by
  have ht : ∀ i ∈ gold, score i = 0 := fun i hi => h i (subgold hi)
  rw [weight_detached score gold ht]
  have hp : (0 : ℝ) < detached.card := by exact_mod_cast Finset.card_pos.mpr nonempty
  apply div_le_div_of_nonneg_left (Nat.cast_nonneg _) hp
  rw [← weight_detached score detached h]
  exact Finset.sum_le_sum_of_subset_of_nonneg subset (fun i _ _ => (Real.exp_pos _).le)

theorem partition [DecidableEq I] (score : I → ℝ) {valid detached : Finset I}
    (h : detached ⊆ valid) (fixed : ∀ i ∈ detached, score i = 0) :
    weight score valid = weight score (valid \ detached) + (detached.card : ℝ) := by
  rw [← weight_detached score detached fixed]
  exact (Finset.sum_sdiff h).symm

-- For a strict positive cutoff, comparison against every non-selected
-- connected region is already comparison against the whole complement.
theorem shortlist (score : I → ℝ) {valid connected selected : Finset I}
    (detached : ∀ i ∈ valid, i ∉ connected → score i = 0)
    (positive : ∀ i ∈ selected, 0 < score i)
    (beats : ∀ i ∈ selected, ∀ j ∈ connected, j ∉ selected → score j < score i) :
    ∀ i ∈ selected, ∀ j ∈ valid, j ∉ selected → score j < score i := by
  intro i hi j hj hrest
  by_cases h : j ∈ connected
  · exact beats i hi j h hrest
  · rw [detached j hj h]
    exact positive i hi

end EquiSymbol.ArticleInteraction
