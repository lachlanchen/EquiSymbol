import Mathlib.Algebra.Order.BigOperators.Ring.Finset

/-! Apparent spaces at an isotropic lower sampling scale.
Ticks k count 1/128. One merged patch spans 32 camera pixels.
These are statements about geometry before interpolation, without optical
or linguistic assumptions. -/
namespace EquiSymbol.PageBudget

def ceilQ (a d : ℕ) : ℕ := (a+d-1)/d

theorem ceil_le {a d n : ℕ} (hd : 0 < d) :
    ceilQ a d ≤ n ↔ a ≤ n*d := by
  rw [ceilQ, ← Nat.lt_succ_iff, Nat.div_lt_iff_lt_mul hd, Nat.succ_mul]
  omega

def keep (d target k : ℕ) := min d (ceilQ (128*target) k)

/-- A short gap survives intact. A longer one must receive its specified
clearance under the common minimum sampling scale. -/
theorem clearance {d t k n : ℕ} (hk : 0 < k) :
    keep d t k ≤ n ↔ d ≤ n ∨ 128*t ≤ n*k := by
  rw [keep, min_le_iff, ceil_le hk]

theorem exact_clearance {d t k : ℕ} (hk : 0 < k) :
    keep d t k = d ∨ 128*t ≤ keep d t k*k := by
  rcases (clearance (d:=d) (t:=t) hk).mp (le_refl (keep d t k)) with a|b
  · exact Or.inl (Nat.le_antisymm (min_le_left _ _) a)
  · exact Or.inr b

variable {ι : Type} [Fintype ι]

def extent (a : ℕ) (x : ι → ℕ) := a + ∑ i, x i

theorem shortest {d t x : ι → ℕ} {a k : ℕ} (hk : 0 < k)
    (h : ∀ i, d i ≤ x i ∨ 128*t i ≤ x i*k) :
    extent a (fun i => keep (d i) (t i) k) ≤ extent a x := by
  apply Nat.add_le_add_left
  exact Finset.sum_le_sum (fun i _ => (clearance hk).mpr (h i))

theorem shortest_unique {d t x : ι → ℕ} {a k : ℕ} (hk : 0 < k)
    (h : ∀ i, d i ≤ x i ∨ 128*t i ≤ x i*k)
    (e : extent a (fun i => keep (d i) (t i) k) = extent a x) :
    (fun i => keep (d i) (t i) k) = x := by
  funext j
  have le : ∀ i, keep (d i) (t i) k ≤ x i :=
    fun i => (clearance hk).mpr (h i)
  by_contra ne
  have hlt := Finset.sum_lt_sum (s := Finset.univ) (fun i _ => le i)
    ⟨j, Finset.mem_univ j, lt_of_le_of_ne (le j) ne⟩
  exact (ne_of_lt hlt) (Nat.add_left_cancel e)

def need (w k : ℕ) := ceilQ (w*k) 4096

theorem enough {w k n : ℕ} : need w k ≤ n ↔ w*k ≤ n*4096 :=
  ceil_le (by decide)

theorem axis_bound {a w k n : ℕ} (ha : a ≤ w)
    (h : w*k ≤ n*4096) : need a k ≤ n := by
  exact enough.mpr (le_trans (Nat.mul_le_mul_right k ha) h)

theorem grid_bound {a b w h k cols rows budget : ℕ}
    (ha : a ≤ w) (hb : b ≤ h)
    (x : w*k ≤ cols*4096) (y : h*k ≤ rows*4096)
    (p : cols*rows ≤ budget) :
    need a k * need b k ≤ budget := by
  exact le_trans (Nat.mul_le_mul (axis_bound ha x) (axis_bound hb y)) p

theorem grid_attained {a b k budget : ℕ}
    (cost : need a k * need b k ≤ budget) :
    ∃ c r : ℕ, a*k ≤ c*4096 ∧ b*k ≤ r*4096 ∧ c*r ≤ budget := by
  exact ⟨need a k, need b k, enough.mp le_rfl, enough.mp le_rfl, cost⟩

/-- Tight certificate: nothing satisfying either the geometry or the budget
can improve on a reader attaining the highest tick left by the lower bounds. -/
theorem certificate {a b : ℕ → ℕ} {B top : ℕ}
    (ruled : ∀ j, top < j → j ≤ 512 → B < need (a j) j * need (b j) j)
    {k w h c r : ℕ} (cap : k ≤ 512)
    (minw : a k ≤ w) (minh : b k ≤ h)
    (x : w*k ≤ c*4096) (y : h*k ≤ r*4096)
    (p : c*r ≤ B) : k ≤ top := by
  by_contra gt
  exact (not_le.mpr (ruled k (lt_of_not_ge gt) cap)) (grid_bound minw minh x y p)

/-- Integer gaps matter. Three long spaces and 32 occupied positions
need two patches at tick 31 and one patch at tick 32. -/
theorem not_monotone :
    need (32+3*keep 96 8 31) 31 = 2 ∧ need (32+3*keep 96 8 32) 32 = 1 := by
  decide

end EquiSymbol.PageBudget
