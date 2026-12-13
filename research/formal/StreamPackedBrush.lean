import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
A character code and the learned atoms are separate objects. Scores may be
computed before or after expanding the atoms. A strict margin certifies
the winner only. It does not imply that the winner is the true reading.
-/

noncomputable section
namespace EquiSymbol.PackedBrush
open scoped BigOperators RealInnerProductSpace

variable {B D K C : Type} [Fintype B] [Fintype D]

def select (table : B → K → D → ℝ) (key : C → B → K) (c : C) (b : B) :=
  table b (key c b)

def cached (x : B → D → ℝ) (table : B → K → D → ℝ) (b : B) (k : K) :=
  ∑ i, x b i * table b k i

/-- The single scalar may include both temperature and the reciprocal norm
of the complete row. No orthogonality of the learned atoms is required. -/
theorem lookup (x : B → D → ℝ) (a b : B → K → D → ℝ)
    (s t : C → B → K) (c : C) (r : ℝ) :
    r * (∑ j, ∑ i, x j i * (select a s c j i + select b t c j i)) =
      r * (∑ j, (cached x a j (s c j) + cached x b j (t c j))) := by
  simp only [select, cached, mul_add, Finset.sum_add_distrib]

/-- The gradient on a shared atom is the sum of the gradients of the
decoded coordinates that reference it. Addresses here are fixed. -/
theorem aggregate [Fintype K] [DecidableEq K] [Fintype C]
    (g : C → ℝ) (v : K → ℝ) (i : C → K) :
    (∑ c, g c * v (i c)) = ∑ k, (∑ c, if i c = k then g c else 0) * v k := by
  simp only [Finset.sum_mul, ite_mul, zero_mul]
  rw [Finset.sum_comm]
  simp

variable {V : Type} [NormedAddCommGroup V] [InnerProductSpace ℝ V]

/-- The bound includes a change of activation as well as a change of key. -/
theorem perturb (x y w v : V) (hx : ‖x‖ ≤ 1) (hv : ‖v‖ ≤ 1) :
    |⟪x, w⟫ - ⟪y, v⟫| ≤ ‖w - v‖ + ‖x - y‖ := by
  have ha := (abs_real_inner_le_norm x (w - v)).trans
      (mul_le_mul_of_nonneg_right hx (norm_nonneg (w - v)))
  have hb := (abs_real_inner_le_norm (x - y) v).trans
      (mul_le_mul_of_nonneg_left hv (norm_nonneg (x - y)))
  rw [inner_sub_right, one_mul] at ha
  rw [inner_sub_left, mul_one] at hb
  rw [show ⟪x, w⟫ - ⟪y, v⟫ =
        (⟪x, w⟫ - ⟪x, v⟫) + (⟪x, v⟫ - ⟪y, v⟫) by ring]
  exact (abs_add _ _).trans (add_le_add ha hb)

theorem preserve (x y : V) (w v : C → V) (c : C)
    (hx : ‖x‖ ≤ 1) (hv : ∀ i, ‖v i‖ ≤ 1)
    (margin : ∀ j, j ≠ c → 32 * (‖w c - v c‖ + ‖w j - v j‖ + 2 * ‖x - y‖) <
      32 * ⟪x, w c⟫ - 32 * ⟪x, w j⟫) :
    ∀ j, j ≠ c → 32 * ⟪y, v j⟫ < 32 * ⟪y, v c⟫ := by
  intro j hj
  have a := (abs_le.mp (perturb x y (w c) _ hx (hv c))).2
  have b := (abs_le.mp (perturb x y (w j) _ hx (hv j))).1
  linarith [margin j hj]

/-- Uniform certificate for a fixed activation and an error bound on all keys. -/
theorem uniform (x : V) (w v : C → V) (c : C) (ε : ℝ)
    (hx : ‖x‖ ≤ 1) (hv : ∀ i, ‖v i‖ ≤ 1)
    (radius : ∀ i, ‖w i - v i‖ ≤ ε)
    (gap : ∀ j, j ≠ c → 64 * ε < 32 * ⟪x, w c⟫ - 32 * ⟪x, w j⟫) :
    ∀ j, j ≠ c → 32 * ⟪x, v j⟫ < 32 * ⟪x, v c⟫ := by
  apply preserve x x w v c hx hv
  intro j hj
  rw [sub_self, norm_zero]
  linarith [gap j hj, radius j, radius c]

end EquiSymbol.PackedBrush
