import Mathlib.Algebra.BigOperators.Ring
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Data.Fintype.BigOperators

/-!
Visual alphabets whose members have several illustrations. None of the
statements assumes that a vector is sufficient to recover a written word.
-/

noncomputable section
namespace EquiSymbol.Examples

open scoped BigOperators

variable {D I J : Type} [Fintype D]

def score (x y : D → ℝ) : ℝ := ∑ k, x k * y k

def unitRow (x : D → ℝ) := score x x = 1

def gap (x y : D → ℝ) : ℝ := ∑ k, (x k - y k)^2

theorem expansion (x y : D → ℝ) :
    gap x y = score x x + score y y - 2 * score x y := by
  unfold score gap
  rw [Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro k _
  ring

theorem equal_radius (q x y : D → ℝ) (a : unitRow x) (b : unitRow y) :
    gap q x < gap q y ↔ score q y < score q x := by
  rw [expansion, expansion, a, b]
  constructor <;> intro h <;> linarith

theorem separating (x y : D → ℝ) (h : x ≠ y) : 0 < gap x y := by
  obtain ⟨k,hk⟩ := Function.ne_iff.mp h
  apply Finset.sum_pos'
  · exact fun i _ => sq_nonneg _
  · exact ⟨k,Finset.mem_univ k,sq_pos_of_ne_zero (sub_ne_zero.mpr hk)⟩

variable [Fintype J]

def loss (views : J → D → ℝ) (y : D → ℝ) := ∑ j, gap (views j) y

/-- The change made by reassigning the stored picture of a family. -/
theorem cost (v : J → D → ℝ) (x y : D → ℝ) (hx : unitRow x) (hy : unitRow y) :
    loss v y - loss v x = 2 * score (fun k => ∑ j, v j k) (x-y) := by
  unfold loss
  rw [← Finset.sum_sub_distrib]
  have a : score (fun k => ∑ j, v j k) (x-y) = ∑ j, score (v j) (x-y) := by
    unfold score
    simp only [Finset.sum_mul]
    exact Finset.sum_comm
  rw [a, Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro j _
  rw [expansion, expansion, hx, hy]
  unfold score
  simp only [Pi.sub_apply,mul_sub,Finset.sum_sub_distrib]
  ring

/-- When the sum is nonzero, its direction uniquely minimizes total squared
distance among unit keys. A cancelling sum leaves every direction tied. -/
theorem mean_optimal (v : J → D → ℝ) (x y : D → ℝ) (c : ℝ)
    (sum : ∀ k, (∑ j, v j k) = c * x k) (hx : unitRow x) (hy : unitRow y) :
    loss v y - loss v x = c * gap x y := by
  rw [cost v x y hx hy, expansion, hx, hy]
  have a : score (fun k => ∑ j, v j k) (x-y) = c * (score x x - score x y) := by
    unfold score
    rw [← Finset.sum_sub_distrib,Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro k _
    simp only [sum k,Pi.sub_apply]
    ring
  rw [a,hx]
  ring

theorem unique_mean (v : J → D → ℝ) (x y : D → ℝ) {c : ℝ} (hc : 0 < c)
    (sum : ∀ k, (∑ j, v j k) = c * x k)
    (hx : unitRow x) (hy : unitRow y) (hne : x ≠ y) :
    loss v x < loss v y := by
  apply sub_pos.mp
  rw [mean_optimal v x y c sum hx hy]
  exact mul_pos hc (separating x y hne)

/-- A zero sum provides no preference among unit keys. -/
theorem tied_if_zero (v : J → D → ℝ) (x y : D → ℝ)
    (sum : ∀ k, (∑ j, v j k) = 0) (hx : unitRow x) (hy : unitRow y) :
    loss v y = loss v x := by
  apply sub_eq_zero.mp
  rw [mean_optimal v x y 0 (by intro k; rw [sum k,zero_mul]) hx hy,zero_mul]

def top (s : I → ℝ) (i : I) := ∀ j, s j ≤ s i

def uniqueTop (s : I → ℝ) (i : I) := ∀ j, j ≠ i → s j < s i

/-- No tie-breaking convention is needed for the complete set of winners. -/
theorem transport (s : I → ℝ) (e : I ≃ I) (i : I) :
    top (s ∘ e.symm) (e i) ↔ top s i := by
  constructor
  · intro h j
    simpa using h (e j)
  · intro h j
    simpa using h (e.symm j)

theorem transport_unique (s : I → ℝ) (e : I ≃ I) (i : I) (h : uniqueTop s i) :
    uniqueTop (s ∘ e.symm) (e i) := by
  intro j ne
  have hne : e.symm j ≠ i := fun eq => ne (by rw [← eq, e.apply_symm_apply])
  simpa using h (e.symm j) hne

theorem envelope (s approx radius : I → ℝ)
    (error : ∀ i, |s i - approx i| ≤ radius i)
    (i : I) (margin : ∀ j, j ≠ i → approx j + radius j < approx i - radius i) :
    uniqueTop s i := by
  intro j ne
  have b := abs_le.mp (error i)
  have a := abs_le.mp (error j)
  linarith only [a.2,b.1,margin j ne]

theorem pixel_retention {P : Type} (raw : I → P) (e : I ≃ I) (i : I) :
    (raw ∘ e.symm) (e i) = raw i := by simp

end EquiSymbol.Examples
end
