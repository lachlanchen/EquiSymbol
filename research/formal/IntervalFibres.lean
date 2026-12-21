import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum

/-!
A coarse address is an ordered pair of visual runs. Its fibre consists
of the legally cuttable contiguous intervals with these boundary runs.
Its size need not equal that of any other fibre. The page and its
partition into runs are fixed in this calculation.
-/

noncomputable section
namespace EquiSymbol.IntervalFibres
open Finset Real

variable {I : Type} {J : I → Type} [∀ i, Fintype (J i)]

def z (q : ∀ i, J i → ℝ) (i : I) : ℝ := ∑ j, q i j

def lift (p : I → ℝ) (q : ∀ i, J i → ℝ) (i : I) (j : J i) : ℝ :=
  p i * q i j / z q i

variable {p : I → ℝ} {q r : ∀ i, J i → ℝ}

theorem positive {i : I} (j : J i) (h : ∀ i j, 0 < q i j) :
    0 < z q i := by
  exact sum_pos (fun k _ => h i k) ⟨j, mem_univ _⟩

theorem marginal (p : I → ℝ) {i : I} (h : 0 < z q i) :
    ∑ j, lift p q i j = p i := by
  unfold lift
  rw [← sum_div, ← mul_sum]
  exact mul_div_cancel_right₀ (p i) h.ne'

theorem total [Fintype I] (h : ∀ i, 0 < z q i) (one : ∑ i, p i = 1) :
    ∑ i, ∑ j, lift p q i j = 1 := by
  simp_rw [fun i => marginal p (h i)]
  exact one

theorem ratios (p : I → ℝ) (q : ∀ i, J i → ℝ) {i : I} (j k : J i) :
    lift p q i j * q i k = lift p q i k * q i j := by
  unfold lift
  ring

/-- A specified marginal and the local conditional odds force each mass. -/
theorem uniquely {i : I} (h : 0 < z q i) (mass : ∑ j, r i j = p i)
    (odds : ∀ j k, r i j * q i k = r i k * q i j) (j : J i) :
    r i j = lift p q i j := by
  apply (eq_div_iff h.ne').2
  unfold z
  rw [mul_sum, ← mass, sum_mul]
  exact sum_congr rfl fun k _ => odds j k

/-- A multiplicative factor may depend arbitrarily on the coarse address. -/
theorem local_scale (a : I → ℝ) {i : I} (ha : 0 < a i)
    (hq : 0 < z q i) (p : I → ℝ) (j : J i) :
    lift p (fun k l => a k * q k l) i j = lift p q i j := by
  have hz : z (fun k l => a k * q k l) i = a i * z q i :=
    (mul_sum univ (q i) (a i)).symm
  unfold lift
  rw [hz]
  field_simp
  ring

theorem constant_energy {i : I} {c : ℝ} (h : ∀ j, q i j = c) :
    z q i = Fintype.card (J i) * c := by
  simp [z, h]

variable [Fintype I]

def pool (p : I → ℝ) (q : ∀ i, J i → ℝ) := ∑ i, p i * z q i

def flat (p : I → ℝ) (q : ∀ i, J i → ℝ) (i : I) (j : J i) : ℝ :=
  p i * q i j / pool p q

theorem flat_mass (p : I → ℝ) (q : ∀ i, J i → ℝ) (i : I) :
    ∑ j, flat p q i j = p i * z q i / pool p q := by
  unfold flat
  rw [← sum_div, ← mul_sum]
  rfl

theorem flat_total (h : 0 < pool p q) :
    ∑ i, ∑ j, flat p q i j = 1 := by
  simp_rw [flat_mass]
  rw [← sum_div]
  exact div_self h.ne'

theorem flat_keeps_iff {i : I} (hp : 0 < p i) (h : 0 < pool p q) :
    (∑ j, flat p q i j = p i) ↔ z q i = pool p q := by
  rw [flat_mass, div_eq_iff h.ne', mul_right_inj' hp.ne']

theorem flat_as_lift {i : I} (h : 0 < z q i) (j : J i) (p : I → ℝ) :
    flat p q i j = lift (fun k => p k * z q k / pool p q) q i j := by
  unfold flat lift
  by_cases hh : pool p q = 0
  · simp [hh]
  field_simp
  ring

def divergence (r s : ∀ i, J i → ℝ) :=
    ∑ i, ∑ j, r i j * (log (r i j) - log (s i j))

/-- Within any one pair, reweighting does not depend on the exact cut. -/
theorem cost_shift (hp : ∀ i, 0 < p i) (hq : ∀ i j, 0 < q i j)
    (h : 0 < pool p q) (i : I) (j : J i) :
    log (lift p q i j) - log (flat p q i j) =
      log (pool p q) - log (z q i) := by
  have k := (mul_pos (hp i) (hq i j)).ne'
  unfold lift flat
  rw [log_div k (positive j hq).ne', log_div k h.ne']
  ring

/-- This equality also holds when the comparison distribution contains zeros. -/
theorem relative_cost (hp : ∀ i, 0 < p i) (hq : ∀ i j, 0 < q i j)
    (h : 0 < pool p q) (mass : ∀ i, ∑ j, r i j = p i) :
    divergence r (flat p q) = divergence r (lift p q) +
      ∑ i, p i * (log (pool p q) - log (z q i)) := by
  unfold divergence
  rw [← sum_add_distrib]
  apply sum_congr rfl
  intro i _
  conv_rhs =>
    rhs
    lhs
    rw [← mass i]
  rw [sum_mul, ← sum_add_distrib]
  apply sum_congr rfl
  intro j _
  rw [← cost_shift hp hq h i j]
  ring

/-- The extra cost of any rearrangement is exactly its distance from the lift. -/
theorem pythagoras (hp : ∀ i, 0 < p i) (hq : ∀ i j, 0 < q i j)
    (h : 0 < pool p q) (hz : ∀ i, 0 < z q i)
    (mass : ∀ i, ∑ j, r i j = p i) :
    divergence r (flat p q) = divergence r (lift p q) +
      divergence (lift p q) (flat p q) := by
  rw [relative_cost hp hq h mass, relative_cost hp hq h (fun i => marginal p (hz i))]
  simp [divergence]

omit [Fintype I] [∀ i, Fintype (J i)] in
theorem log_gap {x y : ℝ} (hx : 0 < x) (hy : 0 < y) :
    x - y ≤ x * (log x - log y) := by
  have g := mul_le_mul_of_nonneg_left (log_le_sub_one_of_pos (div_pos hy hx)) hx.le
  rw [log_div hy.ne' hx.ne', mul_sub x (y / x), mul_div_cancel₀ _ hx.ne'] at g
  linarith

omit [Fintype I] [∀ i, Fintype (J i)] in
theorem strict_gap {x y : ℝ} (hx : 0 ≤ x) (hy : 0 < y) (d : x ≠ y) :
    x - y < x * (log x - log y) := by
  rcases hx.eq_or_lt with hz | ht
  · rw [← hz, zero_mul]
    linarith
  have h : y / x ≠ 1 := fun e => d ((div_eq_one_iff_eq ht.ne').mp e).symm
  have g := mul_lt_mul_of_pos_left (log_lt_sub_one_of_pos (div_pos hy ht) h) ht
  rw [log_div hy.ne' ht.ne', mul_sub x (y / x), mul_div_cancel₀ _ ht.ne'] at g
  linarith

omit [Fintype I] [∀ i, Fintype (J i)] in
theorem weak_gap {x y : ℝ} (hx : 0 ≤ x) (hy : 0 < y) :
    x - y ≤ x * (log x - log y) := by
  by_cases h : x = y
  · simp [h]
  exact (strict_gap hx hy h).le

/-- Strict positivity for any two different laws of equal total mass.
Only the second one needs full support. -/
theorem separation {s : ∀ i, J i → ℝ} (hr : ∀ i j, 0 ≤ r i j)
    (hs : ∀ i j, 0 < s i j)
    (h : ∑ i, ∑ j, r i j = ∑ i, ∑ j, s i j) (d : r ≠ s) :
    0 < divergence r s := by
  have w : ∃ i, ∃ j, r i j ≠ s i j := by
    by_contra hn
    push_neg at hn
    exact d (funext fun i => funext (hn i))
  obtain ⟨i,j,hij⟩ := w
  have he : ∑ i, ∑ j, (r i j - s i j) = 0 := by
    simp_rw [sum_sub_distrib]
    exact sub_eq_zero.mpr h
  rw [← he]
  apply sum_lt_sum
  · intro a _
    exact sum_le_sum fun b _ => weak_gap (hr a b) (hs a b)
  · refine ⟨i,mem_univ _,sum_lt_sum (fun b _ => weak_gap (hr i b) (hs i b)) ?_⟩
    exact ⟨j,mem_univ _,strict_gap (hr i j) (hs i j) hij⟩

/-- Among all nonnegative laws preserving coarse masses, only the lift
minimizes KL to the joint softmax. -/
theorem unique_projection (hp : ∀ i, 0 < p i) (hq : ∀ i j, 0 < q i j)
    (h : 0 < pool p q) (hz : ∀ i, 0 < z q i)
    (mass : ∀ i, ∑ j, r i j = p i) (hr : ∀ i j, 0 ≤ r i j)
    (d : r ≠ lift p q) :
    divergence (lift p q) (flat p q) < divergence r (flat p q) := by
  have he : ∑ i, ∑ j, r i j = ∑ i, ∑ j, lift p q i j := by
    simp_rw [mass, fun i => marginal p (hz i)]
  have hl : ∀ i j, 0 < lift p q i j := fun i j =>
    div_pos (mul_pos (hp i) (hq i j)) (hz i)
  rw [pythagoras hp hq h hz mass]
  exact lt_add_of_pos_left _ (separation hr hl he d)

end EquiSymbol.IntervalFibres
