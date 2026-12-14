import Mathlib.Algebra.BigOperators.Ring
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! The alternatives are distinct visible images. A branch indexes a nonempty
set of such images and the sets may have different sizes. Scores here are
real. Geometry is local to a decision, not a global low-dimensional simplex. -/
namespace EquiSymbol.WholeInk

variable {I : Type} [Fintype I]
variable {J : I → Type} [∀ i, Fintype (J i)]

theorem total (p : I → ℝ) (q : (i : I) → J i → ℝ)
    (hp : ∑ i, p i = 1) (hq : ∀ i, ∑ j, q i j = 1) :
    (∑ i, ∑ j, p i * q i j) = 1 := by
  simp_rw [← Finset.mul_sum, hq, mul_one]
  exact hp

theorem neutral (count volume : ℝ) (positive : count ≠ 0) :
    volume * count * (1/count) = volume := by
  field_simp

theorem requiredPrior (p w n : ℝ) (size : n ≠ 0) :
    p * (1/n) = w ↔ p = n * w := by
  rw [← mul_div_assoc, mul_one, div_eq_iff size, mul_comm w]

theorem unequal (n p : ℝ) (big : 1 < n) (mass : 0 < p) :
    p * (1/n) < p := by
  rw [← mul_div_assoc, mul_one, div_lt_iff (lt_trans zero_lt_one big)]
  exact lt_mul_of_one_lt_right mass big

theorem upper (p : ℝ) (nonneg : 0 ≤ p) (q : I → ℝ)
    (valid : ∀ k, 0 ≤ q k) (unit : ∑ k, q k = 1) (j : I) :
    p * q j ≤ p := by
  have le : q j ≤ ∑ k, q k := Finset.single_le_sum (f:=q)
    (fun k _ => valid k) (Finset.mem_univ j)
  calc
    p * q j ≤ p * 1 := mul_le_mul_of_nonneg_left (le.trans_eq unit) nonneg
    _ = p := mul_one _

omit [Fintype I] in
theorem keepAllModes (p : I → ℝ) (q : (i : I) → J i → ℝ)
    (nonneg : ∀ i, 0 ≤ p i) (valid : ∀ i j, 0 ≤ q i j)
    (unit : ∀ i, ∑ j, q i j = 1) (cut : ℝ)
    (a : I) (b : J a) (witness : cut ≤ p a * q a b)
    (i : I) (j : J i)
    (win : ∀ k (l : J k), p k * q k l ≤ p i * q i j) : cut ≤ p i :=
  (witness.trans (win a b)).trans (upper _ (nonneg i) (q i) (valid i) (unit i) j)

omit [Fintype I] in
theorem sufficient (cut : ℝ) (p s : I → ℝ) (dominates : ∀ i, s i ≤ p i)
    (k : I) (witness : cut ≤ s k)
    (kept : ∀ i, cut ≤ p i → s i ≤ s k) : ∀ i, s i ≤ s k := by
  intro i
  rcases le_total cut (p i) with ge | le
  · exact kept i ge
  · exact (dominates i).trans (le.trans witness)

theorem greedyCanLose :
    (3:ℝ)/5 > 2/5 ∧ ((3:ℝ)/5)*(1/2) < (2/5)*1 := by
  constructor <;> linarith

variable [DecidableEq I]
noncomputable def simple (m : ℝ) (i k : I) : ℝ :=
  (if i = k then 1 else 0) - m

theorem equalDistance (i j : I) (diff : i ≠ j) (m : ℝ) :
    (∑ k, (simple m i k - simple m j k)^2) = 2 := by
  have eq : ∀ k, (simple m i k - simple m j k)^2 =
      (if i = k then (1:ℝ) else 0) + (if j = k then (1:ℝ) else 0) := by
    intro k
    by_cases u : i = k
    · subst k
      simp [simple,Ne.symm diff]
    · by_cases v : j = k <;> simp only [simple, if_neg u] <;> simp only [v, if_true, if_false] <;> ring
  simp_rw [eq, Finset.sum_add_distrib]
  simp
  norm_num

theorem centered (m : ℝ) (x : I → ℝ) (i : I) :
    (∑ k, simple m i k * x k) = x i - m * ∑ k, x k := by
  simp [simple, sub_mul, Finset.sum_sub_distrib, Finset.mul_sum]

theorem count :
    256*96+48*96+192*48+256*48=50688 ∧
    494086+50688=544774 ∧ 544774*100 ≤ (54752710:ℕ) ∧
    54752710 < (544774*101:ℕ) := by decide

end EquiSymbol.WholeInk
