import Mathlib.Data.Fintype.BigOperators
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
The displacement law uses subprobabilities. Temporal matching can
decline to match, while a shift by two can go off the page. Neither
case creates a new, visible output category. They return probability
to the standard content pointer.
-/

namespace EquiSymbol.PageLaw
noncomputable section
open scoped BigOperators

variable {I J : Type} [Fintype I] [Fintype J]

/-- Applying a nonnegative selector to any family of defective rows
    never increases mass. Includes masking coordinates at a boundary. -/
theorem contract (a : I → ℝ) (p : I → J → ℝ) (h : ∀ i, 0 ≤ a i)
    (hp : ∀ i, ∑ j, p i j ≤ 1) :
    (∑ j, ∑ i, a i * p i j) ≤ ∑ i, a i := by
  rw [Finset.sum_comm]
  apply Finset.sum_le_sum
  intro i _
  rw [← Finset.mul_sum]
  exact mul_le_of_le_one_right (h i) (hp i)

/-- The five channels together can allocate up to 99 per cent. The
    input for each channel may already be deficient from null attention. -/
theorem allocated (a : Fin 5 → ℝ) (p : Fin 5 → J → ℝ)
    (h : ∀ i, 0 ≤ a i) (bound : ∑ i, a i ≤ 99/100)
    (hp : ∀ i, ∑ j, p i j ≤ 1) :
    (∑ j, ∑ i, a i * p i j) ≤ 99/100 :=
  le_trans (contract a p h hp) bound

def fused (b t : I → ℝ) (i : I) : ℝ :=
  t i + (1 - ∑ k, t k) * b i

theorem total (b t : I → ℝ) (law : ∑ i, b i = 1) :
    ∑ i, fused b t i = 1 := by
  unfold fused
  rw [Finset.sum_add_distrib, ← Finset.mul_sum, law, mul_one]
  ring

theorem retained (b t : I → ℝ) (i : I) (h : 0 ≤ b i)
    (ht : 0 ≤ t i) (bound : ∑ k, t k ≤ 99/100) :
    b i / 100 ≤ fused b t i := by
  have u : 1/100 ≤ 1 - ∑ k, t k := by linarith
  have a := mul_le_mul_of_nonneg_right u h
  unfold fused
  linarith

/-- An output glyph may have multiple visible recordings at distinct positions. -/
theorem retain_aliases (b t : I → ℝ) (s : Finset I) (h : ∀ i, 0 ≤ b i)
    (ht : ∀ i, 0 ≤ t i) (bound : ∑ k, t k ≤ 99/100) :
    (∑ i ∈ s, b i)/100 ≤ ∑ i ∈ s, fused b t i := by
  rw [Finset.sum_div]
  exact Finset.sum_le_sum (fun i _ => retained b t i (h i) (ht i) bound)

/-- With fixed word gate and content pointer, worst finite excess
    log loss on the identified glyph is bounded independently of page length. -/
theorem regret (b t : I → ℝ) (s : Finset I) (h : ∀ i, 0 ≤ b i)
    (ht : ∀ i, 0 ≤ t i) (bound : ∑ k, t k ≤ 99/100)
    (pos : 0 < ∑ i ∈ s, b i) :
    -Real.log (∑ i ∈ s, fused b t i) ≤
      -Real.log (∑ i ∈ s, b i) + Real.log 100 := by
  have num : (0:ℝ) < 100 := by norm_num
  have d := Real.log_le_log (div_pos pos num) (retain_aliases b t s h ht bound)
  rw [Real.log_div pos.ne' num.ne'] at d
  linarith

/-- A local certificate for a whole decoded reply. The gate probability is g.
    This condition checks the worst possible aggregate of all other pictures
    and every text action, then requires a second certified decision to stop. -/
theorem whole (g v next competitor stop alternate : ℝ)
    (enough : 1/2 < g*v) (ordinary : competitor ≤ 1-g)
    (image : next ≤ g*(1-v)) (gate : g ≤ 1) (sub : g*v ≤ g)
    (certainty : 1/2 < stop) (rest : alternate ≤ 1-stop) :
    competitor < g*v ∧ next < g*v ∧ alternate < stop := by
  refine ⟨?_, ?_, ?_⟩ <;> linarith

end
end EquiSymbol.PageLaw
