import Mathlib.Data.Real.Basic
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum

/-! When can prediction of a visual mean justify a location?
Use a linear witness for the difference between two regions. Constant offsets
cancel on normalized measures. Residual oscillation is paid only once. -/

noncomputable section
namespace EquiSymbol.VisualQuote

variable {I J : Type} [Fintype I] [Fintype J]

def law (p : I → ℝ) : Prop := (∀ i, 0 ≤ p i) ∧ ∑ i, p i = 1
def mean (p d : I → ℝ) := ∑ i, p i * d i
def center (p : I → ℝ) (x : I → J → ℝ) (j : J) := ∑ i, p i * x i j
def square (v : J → ℝ) := ∑ j, v j * v j
def dot (u v : J → ℝ) := ∑ j, u j * v j

theorem transfer (p : I → ℝ) (x : I → J → ℝ) (v : J → ℝ) :
    dot v (center p x) = mean p (fun i => dot v (x i)) := by
  unfold dot center mean
  simp only [Finset.mul_sum]
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by ring

theorem upper {p : I → ℝ} (hp : law p) {d : I → ℝ} {b : ℝ}
    (h : ∀ i, d i ≤ b) : mean p d ≤ b := by
  calc
    mean p d ≤ ∑ i, p i * b := Finset.sum_le_sum fun i _ =>
      mul_le_mul_of_nonneg_left (h i) (hp.1 i)
    _ = b := by rw [← Finset.sum_mul, hp.2, one_mul]

theorem lower {p : I → ℝ} (hp : law p) {d : I → ℝ} {a : ℝ}
    (h : ∀ i, a ≤ d i) : a ≤ mean p d := by
  calc
    a = ∑ i, p i * a := by rw [← Finset.sum_mul, hp.2, one_mul]
    _ ≤ mean p d := Finset.sum_le_sum fun i _ =>
      mul_le_mul_of_nonneg_left (h i) (hp.1 i)

theorem split (p d : I → ℝ) (x : I → J → ℝ) (v : J → ℝ) :
    mean p (fun i => d i - dot v (x i)) = mean p d - dot v (center p x) := by
  rw [transfer]
  unfold mean
  simp only [mul_sub, Finset.sum_sub_distrib]

/-- Let d be the indicator of a competing rectangle minus that of the
chosen rectangle. p is the student's law and t the target, so mean p d ≤ 0. -/
theorem regret {p t : I → ℝ} (hp : law p) (ht : law t)
    (x : I → J → ℝ) (v : J → ℝ) (d : I → ℝ) {a b : ℝ}
    (lo : ∀ i, a ≤ d i - dot v (x i))
    (hi : ∀ i, d i - dot v (x i) ≤ b)
    (selected : mean p d ≤ 0) :
    mean t d ≤ dot v (fun j => center t x j - center p x j) + (b-a) := by
  have h := lower hp (d := fun i => d i - dot v (x i)) lo
  have k := upper ht (d := fun i => d i - dot v (x i)) hi
  rw [split] at h k
  have sub : dot v (fun j => center t x j - center p x j) =
      dot v (center t x) - dot v (center p x) := by
    unfold dot
    simp only [mul_sub, Finset.sum_sub_distrib]
  rw [sub]
  linarith

theorem prediction_bound (v e : J → ℝ) (scale : ℝ) :
    2 * scale * dot v e ≤ square v + scale^2 * square e := by
  unfold dot square
  rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
  exact Finset.sum_le_sum fun j _ => by nlinarith [sq_nonneg (v j - scale * e j)]

theorem loss_certificate {p t : I → ℝ} (hp : law p) (ht : law t)
    (x : I → J → ℝ) (v : J → ℝ) (d : I → ℝ) {a b : ℝ}
    (lo : ∀ i, a ≤ d i - dot v (x i))
    (hi : ∀ i, d i - dot v (x i) ≤ b)
    (selected : mean p d ≤ 0) {s : ℝ} (hs : 0 < s) :
    2 * s * (mean t d - (b-a)) ≤
      square v + s^2 * square (fun j => center t x j - center p x j) := by
  have bound := regret hp ht x v d lo hi selected
  have step : mean t d - (b-a) ≤ dot v (fun j => center t x j - center p x j) := by
    linarith
  exact le_trans (mul_le_mul_of_nonneg_left step (mul_nonneg (by norm_num) hs.le))
    (prediction_bound v _ s)

theorem indistinguishable :
    ∃ (p t : Bool → ℝ) (x : Bool → Bool → ℝ) (d : Bool → ℝ),
      law p ∧ law t ∧ center p x = center t x ∧ mean p d = -1 ∧ mean t d = 1 := by
  refine ⟨(fun i => if i then 0 else 1), (fun i => if i then 1 else 0),
          (fun _ _ => 0), (fun i => if i then 1 else -1), ?_⟩
  norm_num [law, mean]
  funext j
  simp [center]

end EquiSymbol.VisualQuote
