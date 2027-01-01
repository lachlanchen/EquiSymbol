import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-!
A glyph camera can assign two different labels to one address. The internal
address has the original probability. Reporting a physical label requires
maximizing *after* the split. All results here concern individual frames,
except the last counterexample about repeated symbols on neighbouring frames.
-/
namespace EquiSymbol.ScriptTwins
noncomputable section

variable {I : Type*}

def form (z : ℝ) (v : Bool) := if v then z else 1 - z

/-- At an unsplit address the second label is a dummy with mass zero. -/
def mass (p : I → ℝ) (a : I → Bool) (z : ℝ) (i : I) (v : Bool) :=
  if a i then p i * form z v else if v then 0 else p i

theorem preserves (p : I → ℝ) (a : I → Bool) (z : ℝ) (i : I) :
    mass p a z i false + mass p a z i true = p i := by
  cases h : a i <;> simp [mass, form, h]
  ring

theorem normalized (S : Finset I) (p : I → ℝ) (a : I → Bool) (z : ℝ)
    (total : ∑ i ∈ S, p i = 1) :
    ∑ i ∈ S, (mass p a z i false + mass p a z i true) = 1 := by
  simp only [preserves, total]

theorem bounds (p : I → ℝ) (a : I → Bool) {z : ℝ} (h : 0 ≤ z) (k : z ≤ 1)
    (i : I) (n : 0 ≤ p i) (v : Bool) :
    0 ≤ mass p a z i v ∧ mass p a z i v ≤ p i := by
  cases g : a i
  · cases v <;> simp [mass, g, n]
  · have f : 0 ≤ form z v ∧ form z v ≤ 1 := by
      cases v <;> simp [form] <;> constructor <;> linarith
    simp only [mass, g, if_true]
    exact ⟨mul_nonneg n f.1, (mul_le_mul_of_nonneg_left f.2 n).trans_eq (mul_one _)⟩

/-- No refinement can improve a competitor beyond its parent. -/
theorem unchanged (p : I → ℝ) (a : I → Bool) {z : ℝ} (h : 0 ≤ z) (k : z ≤ 1)
    (nonneg : ∀ i, 0 ≤ p i) (m : I) (single : a m = false) (top : ∀ i, p i ≤ p m)
    (i : I) (v : Bool) : mass p a z i v ≤ mass p a z m false := by
  have t := (bounds p a h k i (nonneg i) v).2.trans (top i)
  simpa only [mass, single, Bool.false_eq_true, if_false] using t

/-- If the best parent splits, all split labels are dominated by its better
variant. Only unsplit addresses need to be compared with this candidate. -/
theorem two_candidates (p : I → ℝ) (a : I → Bool) {z : ℝ} (h : 0 ≤ z) (k : z ≤ 1)
    (nonneg : ∀ i, 0 ≤ p i) (m t : I) (split : a m = true)
    (top : ∀ i, p i ≤ p m) (single : a t = false)
    (best : ∀ i, a i = false → p i ≤ p t)
    (w : Bool) (style : ∀ v, form z v ≤ form z w) (i : I) (v : Bool) :
    mass p a z i v ≤ max (mass p a z m w) (mass p a z t false) := by
  cases e : a i
  · apply le_max_of_le_right
    rw [show mass p a z t false = p t from by simp [mass, single]]
    exact (bounds p a h k i (nonneg i) v).2.trans (best i e)
  · apply le_max_of_le_left
    simp only [mass, e, split, if_true]
    have f : 0 ≤ form z w := by cases w <;> simp [form] <;> linarith
    exact (mul_le_mul_of_nonneg_left (style v) (nonneg i)).trans
      (mul_le_mul_of_nonneg_right (top i) f)

/-- A strict factor-of-two lead in the parent scores cannot be overturned. -/
theorem protected_parent (p : I → ℝ) (a : I → Bool) {z : ℝ} (h : 0 ≤ z) (k : z ≤ 1)
    (nonneg : ∀ i, 0 ≤ p i) (m i : I) (gap : 2 * p i < p m) (v : Bool) :
    mass p a z i v < max (mass p a z m false) (mass p a z m true) := by
  apply lt_of_le_of_lt (bounds p a h k i (nonneg i) v).2
  by_contra! trouble
  have u := (le_max_left _ _).trans trouble
  have w := (le_max_right _ _).trans trouble
  linarith [preserves p a z m]

theorem reversal :
    let p : Bool → ℝ := fun i => if i then 3/5 else 2/5
    p false < p true ∧ ∀ v, mass p id (1/2) true v < mass p id (1/2) false false := by
  dsimp
  constructor
  · norm_num
  · intro v
    cases v <;> norm_num [mass, form]

/-- Two nonblank frames suffice. Each distinct adjacent letter survives. -/
def collapse {α : Type*} [DecidableEq α] (x y : α) : List α :=
  if x = y then [x] else [x,y]

theorem collapse_order :
    let base : Bool × Bool → Bool := Prod.fst
    (collapse (false,false) (false,true)).map base ≠
      collapse (base (false,false)) (base (false,true)) := by
  decide

end
end EquiSymbol.ScriptTwins
