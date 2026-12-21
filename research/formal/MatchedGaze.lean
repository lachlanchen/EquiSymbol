import Mathlib.Data.Real.Basic
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

/-! The value of giving a question its own view of an image.
Repeated crops have a single column. Nothing assumes a given text decoder,
a calibrated location model or access to the unobserved scores. -/

noncomputable section
namespace EquiSymbol.MatchedGaze

variable {I C : Type} [Fintype I]

def gap (p : Equiv.Perm I) (v : I → C) (s : I → C → ℝ) : ℝ :=
  ∑ i, (s i (v i) - s i (v (p i)))

/-- Any permutation of the selected regions cancels both marginals, including
    a systematic advantage for a crop shape or for a question type. -/
theorem additive (p : Equiv.Perm I) (v : I → C) (s : I → C → ℝ)
    (a : I → ℝ) (b : C → ℝ) :
    gap p v (fun i c => s i c - a i - b c) = gap p v s := by
  have h : (∑ i, b (v (p i))) = ∑ i, b (v i) := Equiv.sum_comp p (fun i => b (v i))
  simp only [gap, Finset.sum_sub_distrib]
  rw [h]
  ring

/-- Compare the mean over all other donors with a donor drawn from the
    whole page. The rescaling accounts for the chance of drawing oneself. -/
theorem independent (n chosen others : ℝ) (hn : n ≠ 0) (h : n - 1 ≠ 0) :
    (n - 1) / n * (chosen - others / (n - 1)) =
      chosen - (others + chosen) / n := by
  field_simp
  ring

variable [Fintype C] [DecidableEq C]

def flow (p : Equiv.Perm I) (v : I → C) (x : I × C) : ℝ :=
  (if x.2 = v x.1 then 1 else 0) - (if x.2 = v (p x.1) then 1 else 0)

def norm (w : C → ℝ) (s : I → C → ℝ) : ℝ :=
  ∑ x : I × C, (w x.2 * s x.1 x.2) ^ 2

def budget (p : Equiv.Perm I) (v : I → C) (w : C → ℝ) : ℝ :=
  ∑ x : I × C, (flow p v x / w x.2) ^ 2

theorem representation (p : Equiv.Perm I) (v : I → C) (s : I → C → ℝ) :
    gap p v s = ∑ x : I × C, flow p v x * s x.1 x.2 := by
  rw [Fintype.sum_prod_type]
  simp [gap, flow, sub_mul, Finset.sum_sub_distrib, ite_mul]

theorem scale (p : Equiv.Perm I) (v : I → C) (w : C → ℝ)
    (hw : ∀ c, w c ≠ 0) (s : I → C → ℝ) :
    gap p v s =
      ∑ x : I × C, flow p v x / w x.2 * (w x.2 * s x.1 x.2) := by
  rw [representation]
  refine Finset.sum_congr rfl fun x _ => ?_
  rw [← mul_assoc, div_mul_cancel₀ _ (hw _)]

/-- Lower bound the full interaction energy from two cells per question.
    For the empirical donor distribution take w c = sqrt(multiplicity c). -/
theorem lower (p : Equiv.Perm I) (v : I → C) (w : C → ℝ)
    (hw : ∀ c, w c ≠ 0) (s : I → C → ℝ) (a : I → ℝ) (b : C → ℝ) :
    (gap p v s) ^ 2 ≤ budget p v w * norm w (fun i c => s i c - a i - b c) := by
  rw [← additive p v s a b, scale p v w hw]
  exact Finset.sum_mul_sq_le_sq_mul_sq Finset.univ
    (fun x => flow p v x / w x.2) (fun x => w x.2 * (s x.1 x.2 - a x.1 - b x.2))

def witness (p : Equiv.Perm I) (v : I → C) (w : C → ℝ) (i : I) (c : C) : ℝ :=
  (flow p v (i,c) / w c) / w c

/-- The constant in the bound is attained even with repeated rectangles. -/
theorem sharp (p : Equiv.Perm I) (v : I → C) (w : C → ℝ) (hw : ∀ c, w c ≠ 0) :
    gap p v (witness p v w) = budget p v w ∧ norm w (witness p v w) = budget p v w := by
  rw [scale p v w hw]
  constructor
  · refine Finset.sum_congr rfl fun x _ => ?_
    simp [witness, mul_div_cancel₀ _ (hw x.2), sq]
  · refine Finset.sum_congr rfl fun x _ => ?_
    simp [witness, mul_div_cancel₀ _ (hw x.2)]

/-- Identical views consume no part of the interaction bound. For distinct
    views only two reciprocal multiplicities are charged. -/
theorem cost (p : Equiv.Perm I) (v : I → C) (w : C → ℝ) :
    budget p v w =
      ∑ i, if v i = v (p i) then 0 else
        (1 / w (v i)) ^ 2 + (1 / w (v (p i))) ^ 2 := by
  unfold budget
  rw [Fintype.sum_prod_type]
  refine Finset.sum_congr rfl fun i _ => ?_
  by_cases h : v i = v (p i)
  · simp [flow, h]
  · have one (c : C) :
        (flow p v (i,c) / w c) ^ 2 =
          (if c = v i then (1 / w c) ^ 2 else 0) +
          (if c = v (p i) then (1 / w c) ^ 2 else 0) := by
      by_cases e : c = v i
      · subst c
        simp [flow, h]
      · by_cases z : c = v (p i)
        · subst c
          simp [flow, e, neg_div]
        · simp [flow, e, z]
    simp only [one, Finset.sum_add_distrib]
    simp [h]

end EquiSymbol.MatchedGaze
