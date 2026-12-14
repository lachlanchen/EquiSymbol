import Mathlib.Algebra.BigOperators.Intervals
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.BigOperators.Ring
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
Conditional span decoding on a stream of physical glyphs.
Indices are zero-based and stop positions in the probability law are inclusive.
-/
namespace EquiSymbol.Horizon

variable {n : ℕ} {p : ℕ → ℝ} {q : ℕ → ℕ → ℝ}

theorem rowSum (i : ℕ) (h : ∑ j ∈ Finset.Ico i n, q i j = 1) :
    ∑ j ∈ Finset.Ico i n, p i * q i j = p i := by
  rw [← Finset.mul_sum, h, mul_one]

theorem normalized (hp : ∑ i ∈ Finset.range n, p i = 1)
    (hq : ∀ i < n, ∑ j ∈ Finset.Ico i n, q i j = 1) :
    ∑ i ∈ Finset.range n, ∑ j ∈ Finset.Ico i n, p i * q i j = 1 := by
  refine Eq.trans (Finset.sum_congr rfl ?_) hp
  exact fun i hi => rowSum i (hq i (Finset.mem_range.mp hi))

theorem rowBound {i j : ℕ} (ij : i ≤ j) (jn : j < n)
    (hp : 0 ≤ p i) (hq : ∀ k ∈ Finset.Ico i n, 0 ≤ q i k)
    (unit : ∑ k ∈ Finset.Ico i n, q i k = 1) : p i * q i j ≤ p i := by
  have hj : q i j ≤ 1 := by
    exact (Finset.single_le_sum hq (Finset.mem_Ico.mpr ⟨ij, jn⟩)).trans unit.le
  exact mul_le_of_le_one_right hp hj

/-- No unseen answer can reach the incumbent. Once all touched rows are checked,
the entire maximizer set is known, even with a lexical tie policy. -/
theorem frontier (seen : ℕ → Prop) (best : ℝ)
    (hp : ∀ i < n, 0 ≤ p i)
    (hq : ∀ i < n, ∀ k ∈ Finset.Ico i n, 0 ≤ q i k)
    (unit : ∀ i < n, ∑ k ∈ Finset.Ico i n, q i k = 1)
    (checked : ∀ i j, i ≤ j → j < n → seen i → p i * q i j ≤ best)
    (cut : ∀ i < n, ¬seen i → p i < best)
    (i j : ℕ) (ij : i ≤ j) (jn : j < n) :
    p i * q i j ≤ best ∧ (p i * q i j = best → seen i) := by
  by_cases yes : seen i
  · exact ⟨checked i j ij jn yes,fun _ => yes⟩
  · have hi := lt_of_le_of_lt ij jn
    have lt := (rowBound ij jn (hp i hi) (hq i hi) (unit i hi)).trans_lt (cut i hi yes)
    exact ⟨lt.le,fun he => False.elim (lt.ne he)⟩

/-- Given only a start marginal, there is a conditional row attaining it. -/
theorem sharp (i : ℕ) (hi : i < n) : ∃ q : ℕ → ℝ, (∀ k, 0 ≤ q k) ∧
    (∑ k ∈ Finset.Ico i n, q k = 1) ∧ p i * q i = p i := by
  refine ⟨fun k => if k=i then 1 else 0, ?_, ?_, by simp⟩
  · intro k
    by_cases same : k = i <;> simp [same]
  · simp [hi]

/-- If the unscored frontier has any mass strictly above the incumbent, even
strictly positive smoothed rows can beat it. U is the base law. -/
theorem smoothWin (x b u t : ℝ) (hu : 0 ≤ u) (ht : 0 ≤ t)
    (hx : 0 ≤ x) (gap : t*x < x-b) : b < x * ((1-t)+t*u) := by
  nlinarith [mul_nonneg hx (mul_nonneg ht hu)]

theorem smoothSum (i : ℕ) (hi : i < n) (U : ℕ → ℝ) (t : ℝ)
    (hU : ∑ k ∈ Finset.Ico i n, U k = 1) :
    ∑ k ∈ Finset.Ico i n, ((if k = i then 1-t else 0) + t * U k) = 1 := by
  rw [Finset.sum_add_distrib,← Finset.mul_sum,hU]
  simp [hi]

theorem visible (s w : ℕ) (hw : 0 < w) (h : s+w ≤ n) :
    s ≤ s+w-1 ∧ s+w-1 < n ∧ (s+w-1)-s+1=w := by omega

theorem digits (s : ℕ) (h : s < 64^3) :
    s / 4096 < 64 ∧ ((s / 4096) * 64 + (s / 64) % 64) * 64 + s % 64 = s := by
  omega

theorem encodable (s w : ℕ) (hw : 0 < w) (h : s+w ≤ 64^3) :
    s < 64^3 ∧ w-1 < 64^3 ∧ w-1+1=w := by omega

end EquiSymbol.Horizon
