import Mathlib.Data.Real.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

namespace EquiSymbolExit
open scoped BigOperators

/-- A finite collection of direct exits and normalized conditional exits has unit total mass. -/
theorem total_mass {C G S : Type*} [Fintype C] [Fintype G] [Fintype S]
    (direct : C → ℝ) (group : G → ℝ) (slot : G → S → ℝ)
    (h : (∑ c, direct c) + ∑ g, group g = 1) (hs : ∀ g, ∑ s, slot g s = 1) :
    (∑ c, direct c) + ∑ g, ∑ s, group g * slot g s = 1 := by
  simpa only [← Finset.mul_sum, hs, mul_one] using h

/-- Capacity-corrected neutral group mass gives the same neutral leaf mass as a direct exit. -/
theorem neutral_leaf (capacity total : ℝ) (hc : capacity ≠ 0) :
    capacity / total * (1 / capacity) = 1 / total := by
  by_cases ht : total = 0
  · simp [ht]
  · field_simp; ring

/-- A relabeling changes the index of a symbol without changing its predicted mass. -/
theorem relabel_probability {S C X : Type*} (perm : S ≃ S) (address : S → C)
    (law : X → C → ℝ) (x : X) (s : S) :
    law x ((address ∘ perm.symm) (perm s)) = law x (address s) := by simp

/-- When only conditional modeling changes, the shift in aggregate cross-entropy
is the group-mass-weighted shift in conditional cross-entropy. -/
theorem tail_regret {G : Type*} [Fintype G] (group localA localB : G → ℝ) (root : ℝ) :
    (root + ∑ g, group g * localA g) - (root + ∑ g, group g * localB g)
      = ∑ g, group g * (localA g - localB g) := by
  simp only [mul_sub, Finset.sum_sub_distrib]
  ring
end EquiSymbolExit
#print axioms EquiSymbolExit.total_mass
#print axioms EquiSymbolExit.neutral_leaf
#print axioms EquiSymbolExit.relabel_probability
#print axioms EquiSymbolExit.tail_regret
