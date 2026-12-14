import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Algebra.BigOperators.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! The image of a quantized tied output layer is separable by its own
linear eye. All equalities are real. No rank or strict monotonicity
assumption on the eye or the quantizer is required. -/
namespace EquiSymbol.Cursive

variable {P H : Type} [Fintype P] [Fintype H]

noncomputable def eye (A : H → P → ℝ) (x : P → ℝ) (h : H) : ℝ :=
  ∑ i, A h i * x i

noncomputable def pen (A : H → P → ℝ) (b : P → ℝ) (u : H → ℝ) (i : P) : ℝ :=
  b i + ∑ j, A j i * u j

noncomputable def stamp (A : H → P → ℝ) (b : P → ℝ) (f : ℝ → ℝ)
    (u : H → ℝ) (i : P) : ℝ := f (pen A b u i)

theorem noNegative (f : ℝ → ℝ) (h : Monotone f) (s t : ℝ) :
    0 ≤ (s-t)*(f s-f t) := by
  rcases le_total s t with le | ge
  · exact mul_nonneg_of_nonpos_of_nonpos (sub_nonpos.mpr le) (sub_nonpos.mpr (h le))
  · exact mul_nonneg (sub_nonneg.mpr ge) (sub_nonneg.mpr (h ge))

theorem strictPixel (f : ℝ → ℝ) (h : Monotone f) (s t : ℝ)
    (ne : f s ≠ f t) : 0 < (s-t)*(f s-f t) := by
  have q : s ≠ t := fun e => ne (congrArg f e)
  exact lt_of_le_of_ne (noNegative f h s t)
    (mul_ne_zero (sub_ne_zero.mpr q) (sub_ne_zero.mpr ne)).symm

theorem dual (A : H → P → ℝ) (b : P → ℝ) (u v : H → ℝ) (x y : P → ℝ) :
    (∑ j, (u j-v j)*(eye A x j-eye A y j)) =
    ∑ i, (pen A b u i - pen A b v i)*(x i-y i) := by
  unfold eye pen
  simp only [add_sub_add_left_eq_sub, ← Finset.sum_sub_distrib,
    Finset.mul_sum, Finset.sum_mul]
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by ring

theorem strictWork (A : H → P → ℝ) (b : P → ℝ) (f : ℝ → ℝ)
    (h : Monotone f) (u v : H → ℝ) (distinct : stamp A b f u ≠ stamp A b f v) :
    0 < ∑ j, (u j-v j)*(eye A (stamp A b f u) j-eye A (stamp A b f v) j) := by
  rw [dual A b]
  have different : ∃ i, stamp A b f u i ≠ stamp A b f v i := by
    by_contra no
    exact distinct (funext fun i => Classical.byContradiction fun n => no ⟨i,n⟩)
  obtain ⟨i,q⟩ := different
  exact Finset.sum_pos' (fun j _ => noNegative f h _ _)
    ⟨i, Finset.mem_univ i, strictPixel f h _ _ q⟩

/-- The eye can be very low rank. It separates *distinguishable outputs*. -/
theorem readOwn (A : H → P → ℝ) (b : P → ℝ) (f : ℝ → ℝ)
    (h : Monotone f) (u v : H → ℝ) :
    eye A (stamp A b f u) = eye A (stamp A b f v) ↔ stamp A b f u = stamp A b f v := by
  refine ⟨fun same => ?_, fun same => congrArg (eye A) same⟩
  by_contra different
  have work := strictWork A b f h u v different
  simp [same] at work

/-- Rounding errors in the two inner products cannot change a strict sign
if their sum is smaller than the true margin. -/
theorem workingMargin (exactWork measured e : ℝ)
    (bound : |exactWork-measured| ≤ e) (strict : e < exactWork) :
    0 < measured := by linarith [(abs_le.mp bound).2]

theorem nullPenalty (A : H → P → ℝ) (b : P → ℝ) (u v : H → ℝ) (x y : P → ℝ)
    (lost : eye A x = eye A y) :
    (∑ i, (pen A b u i - pen A b v i)*(x i-y i)) = 0 := by
  rw [← dual]
  simp [lost]

theorem arithmetic : 537019 + 96*256 = (561595:ℕ) ∧
    537019 * 100 ≤ (54752710:ℕ) ∧ 54752710 < (537019 * 102:ℕ) := by
  decide

end EquiSymbol.Cursive
