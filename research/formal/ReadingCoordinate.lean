import Mathlib.Data.Real.Archimedean
import Mathlib.Algebra.BigOperators.Ring
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum

/-! The readout uses the first boundary at which the prefix reaches
j + 1/2. Interpolation within its bin returns a physical cut centre.
The loss bounds the number of lost or surplus addresses between gaps.
It cannot certify the identity of a glyph or the answer to a question. -/

noncomputable section
namespace EquiSymbol.ReadingCoordinate

def passed (x : ℝ) : ℤ := ⌊x + 1/2⌋

theorem crossed (x y : ℝ) (k : ℤ) :
    (passed x ≤ k ∧ k < passed y) ↔
    x < (k : ℝ) + 1/2 ∧ (k : ℝ) + 1/2 ≤ y := by
  have a : passed x ≤ k ↔ passed x < k + 1 := by omega
  have b : k < passed y ↔ k + 1 ≤ passed y := by omega
  rw [a, b, passed, passed, Int.floor_lt, Int.le_floor, Int.cast_add, Int.cast_one]
  exact and_congr (by constructor <;> intro h <;> linarith)
    (by constructor <;> intro h <;> linarith)

theorem half (x : ℝ) (k : ℤ) (e : |x - k| < 1/2) : passed x = k := by
  rcases abs_lt.mp e with ⟨a, b⟩
  apply Int.floor_eq_iff.mpr
  constructor <;> linarith

/-- Each interval between two certified adjacent gaps contains exactly
its own half-level, irrespective of the errors inside that interval. -/
theorem one (x y : ℝ) (i j : ℤ)
    (l : |x - i| < 1/2) (r : |y - (i+1 : ℤ)| < 1/2) :
    (x < (j : ℝ) + 1/2 ∧ (j : ℝ) + 1/2 ≤ y) ↔ j = i := by
  rw [← crossed, half x i l, half y (i+1) r]
  omega

/-- At a positive half-unit error the next reading can arrive early. -/
theorem sharp (k : ℤ) : passed (k + 1/2) = k + 1 := by
  unfold passed
  apply Int.floor_eq_iff.mpr
  rw [Int.cast_add, Int.cast_one]
  constructor <;> linarith

theorem prefix_bound (x : ℝ) (k : ℤ) :
    |((passed x : ℤ) : ℝ) - k| ≤ 2 * |x - k| := by
  by_cases h : |x - k| < 1/2
  · rw [half _ _ h, sub_self, abs_zero]
    linarith [abs_nonneg (x - k)]
  · have a : (passed x : ℝ) ≤ x + 1/2 := Int.floor_le _
    have b : x + 1/2 < (passed x : ℝ) + 1 := Int.lt_floor_add_one _
    exact abs_le.mpr ⟨by linarith [neg_le_abs (x - k)],
                    by linarith [le_abs_self (x - k)]⟩

def smooth (d : ℝ) : ℝ :=
  if |d| < 1/5 then (5/2)*d^2 else |d| - 1/10

/-- Smooth L1 at beta = 0.20 controls even the number of surplus
crossings, with the sharp constant attained at positive half error. -/
theorem control (x : ℝ) (k : ℤ) :
    |(passed x : ℝ) - k| ≤ (5/2)*smooth (x-k) := by
  unfold smooth
  split
  · rename_i h
    rw [half x k (by linarith), sub_self, abs_zero]
    nlinarith [sq_nonneg (x - k)]
  · rename_i h
    by_cases d : |x - k| < 1/2
    · rw [half _ _ d, sub_self, abs_zero]
      linarith
    · linarith [prefix_bound x k]

theorem interval_bound (x y : ℝ) (i j : ℤ) :
    |((passed y : ℝ) - passed x) - ((j : ℝ) - i)| ≤
      (5/2)*(smooth (x-i) + smooth (y-j)) := by
  rcases abs_le.mp (control x i) with ⟨a, b⟩
  rcases abs_le.mp (control y j) with ⟨c, d⟩
  exact abs_le.mpr ⟨by linarith, by linarith⟩

theorem row_bound (x : ℕ → ℝ) (i : ℕ → ℤ) (n : ℕ) :
    ∑ r ∈ Finset.range n, |(passed (x r) : ℝ) - i r| ≤
      (5/2)* ∑ r ∈ Finset.range n, smooth (x r-i r) := by
  rw [Finset.mul_sum]
  exact Finset.sum_le_sum fun r _ => control (x r) (i r)

/-- A crossing has one interpolation fraction inside the bin. -/
theorem address (x y v : ℝ) (a : x < v) (b : v ≤ y) :
    ∃! f : ℝ, (0 < f ∧ f ≤ 1) ∧ x + f*(y-x) = v := by
  have p : 0 < y-x := by linarith
  refine ⟨(v-x)/(y-x), ⟨⟨div_pos (by linarith) p,
    (div_le_iff₀ p).mpr (by linarith)⟩, ?_⟩, ?_⟩
  · rw [div_mul_cancel₀ _ (ne_of_gt p)]
    linarith
  · rintro f ⟨_, e⟩
    apply (eq_div_iff (ne_of_gt p)).mpr
    linarith

end EquiSymbol.ReadingCoordinate
