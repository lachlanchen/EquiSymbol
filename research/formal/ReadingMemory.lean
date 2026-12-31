import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
What must a reusable visual position remember? We distinguish the key of a
class, its language value, and the visual observations. Equality of language
values alone imposes no condition on the keys. All equalities here are real.
-/
noncomputable section
namespace EquiSymbol.ReadingMemory
open Finset Real
variable {I D : Type} [Fintype I] [Fintype D]

def meanKey (k : I → D → ℝ) (p : I → ℝ) (j : D) : ℝ :=
  ∑ i, p i * k i j

def score (x : D → ℝ) (k : I → D → ℝ) (i : I) : ℝ :=
  ∑ j, x j * k i j

/-- Compare readings for the same ink alphabet. A fixed log-prior cancels.
    The common shift need not be stored when keeping the camera descriptor. -/
def contrast (k : I → D → ℝ) (p q : I → ℝ) (x : D → ℝ) (a : ℝ) : Prop :=
  ∀ i, log (p i) - log (q i) = score x k i + a

omit [Fintype I] in
theorem subtract_heads (k : I → D → ℝ) (p q base : I → ℝ) (u v : D → ℝ)
    (a b : ℝ) (hp : ∀ i, log (p i) = score u k i + base i - a)
    (hq : ∀ i, log (q i) = score v k i + base i - b) :
    contrast k p q (fun j => u j - v j) (b - a) := by
  intro i
  rw [hp, hq]
  have h : score (fun j => u j - v j) k i = score u k i - score v k i := by
    unfold score
    rw [← sum_sub_distrib]
    apply sum_congr rfl
    intro j _
    exact sub_mul _ _ _
  rw [h]
  ring

/-- The symmetrized divergence is the cost of changing the state
    paired with the change of the expected key. No rank hypothesis. -/
theorem key_identity (k : I → D → ℝ) (p q : I → ℝ) (x : D → ℝ) (a : ℝ)
    (mass : ∑ i, p i = ∑ i, q i) (h : contrast k p q x a) :
    ∑ i, (p i - q i) * (log (p i) - log (q i)) =
    ∑ j, x j * (meanKey k p j - meanKey k q j) := by
  have eq : ∀ i, (p i - q i) * (log (p i) - log (q i)) =
      (∑ j, x j * (p i * k i j - q i * k i j)) + (p i - q i) * a := by
    intro i
    rw [h i, score, mul_add, mul_sum]
    congr 1
    apply sum_congr rfl
    intro j _
    ring
  simp_rw [eq]
  rw [sum_add_distrib, ← sum_mul, sum_sub_distrib, mass, sub_self, zero_mul,
      add_zero, sum_comm]
  apply sum_congr rfl
  intro j _
  unfold meanKey
  rw [← sum_sub_distrib, mul_sum]

theorem coordinate {x y : ℝ} (px : 0 < x) (py : 0 < y) :
    0 ≤ (x-y) * (log x-log y) := by
  rcases le_total x y with h|h
  · exact mul_nonneg_of_nonpos_of_nonpos (sub_nonpos.mpr h)
      (sub_nonpos.mpr (Real.log_le_log px h))
  · exact mul_nonneg (sub_nonneg.mpr h) (sub_nonneg.mpr (Real.log_le_log py h))

theorem equal_coordinate (p q : I → ℝ)
    (hp : ∀ i, 0 < p i) (hq : ∀ i, 0 < q i)
    (t : ∑ i, (p i - q i) * (log (p i) - log (q i)) = 0)
    (i : I) : p i = q i := by
  have u := single_le_sum
    (f := fun i => (p i - q i) * (log (p i) - log (q i)))
    (fun j _ => coordinate (hp j) (hq j)) (mem_univ i)
  rw [t] at u
  rcases mul_eq_zero.mp (le_antisymm u (coordinate (hp i) (hq i))) with r|r
  · exact sub_eq_zero.mp r
  · exact Real.log_injOn_pos (hp i) (hq i) (sub_eq_zero.mp r)

/-- A compact state identifies every future single-mark match on this
    log-linear family exactly when it identifies the mean *key*. -/
theorem all_questions (k : I → D → ℝ) (p q : I → ℝ) (x : D → ℝ) (a : ℝ)
    (hp : ∀ i, 0 < p i) (hq : ∀ i, 0 < q i)
    (mass : ∑ i, p i = ∑ i, q i) (h : contrast k p q x a) :
    meanKey k p = meanKey k q ↔ p = q := by
  refine ⟨?_, fun e => by rw [e]⟩
  intro e
  have t := key_identity k p q x a mass h
  simp only [e, sub_self, mul_zero, sum_const_zero] at t
  funext i
  exact equal_coordinate p q hp hq t i

/-- If a descriptor is retained up to a direction perpendicular to all
    key differences, queries at every future address have the same answer. -/
theorem invisible_offset (k : I → D → ℝ) (p q : I → ℝ) (x : D → ℝ) (a b : ℝ)
    (hp : ∀ i, 0 < p i) (hq : ∀ i, 0 < q i)
    (mass : ∑ i, p i = ∑ i, q i)
    (h : contrast k p q x a) (flat : ∀ i, score x k i = b) :
    p = q := by
  funext i
  have t : ∑ j, (p j - q j) * (log (p j) - log (q j)) = 0 := by
    simp_rw [show ∀ j, log (p j) - log (q j) = score x k j + a from h, flat]
    rw [← sum_mul, sum_sub_distrib, mass, sub_self, zero_mul]
  exact equal_coordinate p q hp hq t i

/-- This test is exact on the same finite positive family. -/
theorem retained_iff (k : I → D → ℝ) (p q : I → ℝ) (x : D → ℝ) (a : ℝ)
    (hp : ∀ i, 0 < p i) (hq : ∀ i, 0 < q i)
    (mass : ∑ i, p i = ∑ i, q i)
    (h : contrast k p q x a) :
    p = q ↔ ∃ b : ℝ, ∀ i, score x k i = b := by
  constructor
  · intro same
    refine ⟨-a, ?_⟩
    intro i
    have z := h i
    rw [same, sub_self] at z
    linarith
  · rintro ⟨b,flat⟩
    exact invisible_offset k p q x a b hp hq mass h flat

/-- For equal-length equidistant keys, an affine readout of the average
    recovers one probability exactly, without an inverse optimization. -/
theorem equidistant_readout [DecidableEq I] (k : I → D → ℝ) (p : I → ℝ)
    (i : I) (base diag : ℝ) (sep : diag ≠ base) (mass : ∑ j, p j = 1)
    (gram : ∀ j, score (k i) k j = base + if j=i then diag-base else 0) :
    ((∑ d, k i d * meanKey k p d) - base) / (diag-base) = p i := by
  have h : ∑ d, k i d * meanKey k p d = ∑ j, p j * score (k i) k j := by
    unfold meanKey score
    simp_rw [mul_sum]
    rw [sum_comm]
    apply sum_congr rfl
    intro j _
    apply sum_congr rfl
    intro d _
    ring
  rw [h]
  simp_rw [gram, mul_add, mul_ite, mul_zero]
  rw [sum_add_distrib, ← sum_mul, mass, one_mul, sum_ite_eq', if_pos (mem_univ i)]
  apply (div_eq_iff (sub_ne_zero.mpr sep)).2
  ring

end EquiSymbol.ReadingMemory
