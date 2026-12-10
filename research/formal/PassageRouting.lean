import Mathlib.Data.Real.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring
namespace PassageRouting
open scoped BigOperators

/-- A leaf conditional and its group mass recover the flat law exactly. -/
theorem leaf_factor (leaf group total : ℝ) (hg : group ≠ 0) :
    group / total * (leaf / group) = leaf / total := by
  by_cases ht : total = 0
  · simp [ht]
  · field_simp <;> ring

/-- Tilting a group acts only on its mass and retains its conditional. -/
theorem leaf_reweight (leaf group scale norm : ℝ) (hg : group ≠ 0) :
    (scale * group / norm) * (leaf / group) = scale * leaf / norm := by
  by_cases hn : norm = 0
  · simp [hn]
  · field_simp <;> ring

/-- The root cannot distinguish two leaves which share the same group. -/
theorem within_group_odds (a b t n : ℝ) (ht : t ≠ 0) (hn : n ≠ 0) :
    (t * a / n) / (t * b / n) = a / b := by
  by_cases hb : b = 0
  · simp [hb]
  · field_simp <;> ring
end PassageRouting
#print axioms PassageRouting.leaf_factor
#print axioms PassageRouting.leaf_reweight
#print axioms PassageRouting.within_group_odds
