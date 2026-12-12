import Mathlib.Algebra.BigOperators.Ring
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring
import Mathlib.Data.Fintype.BigOperators

/-!
Each column of a dictionary is a free vector plus a fixed image map
applied to a learned vector. The cost adjoint includes both roles
of a tied table. No stochastic or independence assumption is needed.
-/

noncomputable section
namespace EquiSymbol.Transfer

open scoped BigOperators

variable {I K : Type} [Fintype I] [Fintype K]

def dot (x y : I → ℝ) := ∑ i, x i * y i

def liftMap (a : ℝ) (s : I → K → ℝ) (w : K → ℝ) (i : I) :=
  a * ∑ k, s i k * w k

def cot (a : ℝ) (s : I → K → ℝ) (g : I → ℝ) (k : K) :=
  a * ∑ i, s i k * g i

def fold (a : ℝ) (s : I → K → ℝ) (e : I → ℝ) (w : K → ℝ) (i : I) :=
  e i + liftMap a s w i

def step (η : ℝ) (x g : I → ℝ) (i : I) := x i - η * g i

def direction (a : ℝ) (s : I → K → ℝ) (g : I → ℝ) :=
  fold a s g (cot a s g)

theorem transpose (a : ℝ) (s : I → K → ℝ) (u : K → ℝ) (g : I → ℝ) :
    dot g (liftMap a s u) = dot (cot a s g) u := by
  unfold liftMap cot dot
  simp_rw [Finset.mul_sum,Finset.sum_mul]
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl (fun _ _ => Finset.sum_congr rfl (fun _ _ => by ring))

/-- Exact pullback of a linear functional on a folded column. -/
theorem pullback (a : ℝ) (s : I → K → ℝ) (g de : I → ℝ) (dw : K → ℝ) :
    dot g (fold a s de dw) = dot g de + dot (cot a s g) dw := by
  rw [← transpose]
  unfold dot fold
  simp_rw [mul_add,Finset.sum_add_distrib]

/-- Simultaneous updates on both sets of trainable parameters. -/
theorem simultaneous (η a : ℝ) (s : I → K → ℝ) (e g : I → ℝ) (w : K → ℝ) :
    fold a s (step η e g) (step η w (cot a s g)) =
      step η (fold a s e w) (direction a s g) := by
  funext i
  unfold direction fold liftMap step
  have q : (∑ k, s i k * (w k - η * cot a s g k)) =
      (∑ k, s i k * w k) - η * (∑ k, s i k * cot a s g k) := by
    rw [Finset.mul_sum,← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl (fun _ _ => by ring)
  rw [q]
  ring

/-- Information can travel between different rows through their dot product. -/
theorem row_kernel (a : ℝ) (s : I → K → ℝ) (g : I → ℝ) (i : I) :
    direction a s g i = g i + a^2 * ∑ j, dot (s i) (s j) * g j := by
  unfold direction fold liftMap cot dot
  congr 1
  simp_rw [Finset.sum_mul, Finset.mul_sum]
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl (fun _ _ => Finset.sum_congr rfl (fun _ _ => by ring))

/-- A validation column can have either sign of transfer. -/
theorem transfer (a : ℝ) (s : I → K → ℝ) (g h : I → ℝ) :
    dot h (direction a s g) = dot h g + dot (cot a s h) (cot a s g) :=
  pullback a s h g (cot a s g)

theorem nonnegative (x : I → ℝ) : 0 ≤ dot x x :=
  Finset.sum_nonneg fun i _ => mul_self_nonneg (x i)

theorem training_benefit (a : ℝ) (s : I → K → ℝ) (g : I → ℝ) :
    dot g g ≤ dot g (direction a s g) := by
  rw [transfer]
  exact le_add_of_nonneg_right (nonnegative _)

theorem definite (a : ℝ) (s : I → K → ℝ) (g : I → ℝ) (i : I) (nz : g i ≠ 0) :
    0 < dot g (direction a s g) := by
  refine lt_of_lt_of_le ?_ (training_benefit a s g)
  have entry := Finset.single_le_sum (f := fun j => g j * g j)
    (fun j _ => mul_self_nonneg (g j)) (Finset.mem_univ i)
  exact lt_of_lt_of_le (mul_self_pos.mpr nz) entry

/-- A real adverse direction is possible even with normalized feature rows and
    disjoint support of the training and validation gradients. -/
theorem adverse :
    ∃ (s : Bool → Unit → ℝ) (g h : Bool → ℝ),
      (∀ i, dot (s i) (s i) = 1) ∧ dot h g = 0 ∧
      dot h (direction (1/4) s g) = -(1/16) := by
  refine ⟨fun i _ => if i then 1 else -1,
          fun i => if i then 1 else 0, fun i => if i then 0 else 1, ?_⟩
  rw [transfer]
  refine ⟨?_,?_,?_⟩
  · intro i
    cases i <;> simp [dot]
  · simp [dot,Fintype.sum_bool]
  · simp [dot,cot,Fintype.sum_bool]
    ring

end EquiSymbol.Transfer
