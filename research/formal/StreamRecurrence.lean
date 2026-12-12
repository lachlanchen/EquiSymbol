import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-!
A bitmap acts as an address. It gives a finite set of distinct observations.
Writing a single posterior as prior × likelihood / normalizer is an assumption.
The multiplication of likelihoods requires conditional independence given
a single common reading. Neither assumption follows from shape identity.
-/

noncomputable section
namespace EquiSymbol.Recurrence
open scoped BigOperators
variable {A I : Type} (p : A → ℝ) (q : I → A → ℝ)

def pooled (S : Finset I) (a : A) :=
  p a * ∏ i ∈ S, (q i a / p a)

def likelihood (L : I → A → ℝ) (S : Finset I) (a : A) :=
  p a * ∏ i ∈ S, L i a

theorem no_evidence (a : A) : pooled p q ∅ a = p a := by
  simp [pooled]

theorem one (a : A) (i : I) (pa : 0 < p a) :
    pooled p q {i} a = q i a := by
  simp only [pooled,Finset.prod_singleton]
  exact mul_div_cancel₀ _ pa.ne'

theorem shared_factor (L : I → A → ℝ) (Z : I → ℝ)
    (prior : ∀ a, 0 < p a) (factor : ∀ i a, q i a = p a * L i a / Z i)
    (S : Finset I) (a : A) :
    pooled p q S a = likelihood p L S a / ∏ i ∈ S, Z i := by
  have each (i : I) : q i a / p a = L i a / Z i := by
    rw [factor,div_right_comm, mul_div_cancel_left₀ _ (prior a).ne']
  simp only [pooled, likelihood,each, Finset.prod_div_distrib, mul_div_assoc]

theorem same_order (L : I → A → ℝ) (Z : I → ℝ)
    (prior : ∀ a, 0 < p a) (normal : ∀ i, 0 < Z i)
    (factor : ∀ i a, q i a = p a * L i a / Z i) (S : Finset I) (a b : A) :
    pooled p q S a ≤ pooled p q S b ↔
    likelihood p L S a ≤ likelihood p L S b := by
  rw [shared_factor p q L Z prior factor, shared_factor p q L Z prior factor]
  exact div_le_div_right (Finset.prod_pos fun i _ => normal i)

theorem same_normalized [Fintype A] (L : I → A → ℝ) (Z : I → ℝ)
    (prior : ∀ a, 0 < p a) (normal : ∀ i, 0 < Z i)
    (factor : ∀ i a, q i a = p a * L i a / Z i) (S : Finset I) (a : A) :
    pooled p q S a / (∑ b, pooled p q S b) =
    likelihood p L S a / (∑ b, likelihood p L S b) := by
  simp_rw [shared_factor p q L Z prior factor]
  rw [← Finset.sum_div]
  exact div_div_div_cancel_right₀ (Finset.prod_pos fun i _ => normal i).ne' _ _

theorem log_formula (S : Finset I) (a : A) (pa : 0 < p a)
    (positive : ∀ i ∈ S, 0 < q i a) :
    Real.log (pooled p q S a) =
    (∑ i ∈ S, Real.log (q i a)) - ((S.card : ℝ) - 1) * Real.log (p a) := by
  have nz : ∀ i ∈ S, q i a / p a ≠ 0 :=
    fun i hi => (div_pos (positive i hi) pa).ne'
  rw [pooled,Real.log_mul pa.ne' (Finset.prod_ne_zero_iff.mpr nz),Real.log_prod _ _ nz]
  have localEq : (∑ i ∈ S, Real.log (q i a / p a)) =
      ∑ i ∈ S, (Real.log (q i a) - Real.log (p a)) :=
    Finset.sum_congr rfl fun i hi => Real.log_div (positive i hi).ne' pa.ne'
  rw [localEq,Finset.sum_sub_distrib,Finset.sum_const,nsmul_eq_mul]
  ring

theorem neutral [DecidableEq I] (S : Finset I) (i : I) (a : A)
    (pa : 0 < p a) (fresh : i ∉ S) (flat : q i a = p a) :
    pooled p q (insert i S) a = pooled p q S a := by
  simp [pooled,Finset.prod_insert fresh, flat, pa.ne']

theorem duplicate [DecidableEq I] (S : Finset I) (i : I) (a : A)
    (seen : i ∈ S) :
    pooled p q (insert i S) a = pooled p q S a := by
  rw [Finset.insert_eq_of_mem seen]

/-- Two distinct observations can each favour the common alternative,
    while their correctly pooled evidence favours the rarer one. -/
theorem strict_reversal :
    (3/5 : ℝ) * (3/5) > (2/5) * (2/5) ∧
    (3/5 : ℝ) * (3/5) / (4/5) < (2/5) * (2/5) / (1/5) := by
  norm_num

/-- Shared metadata or a pixel-only inverse cannot force a single reading
    on every use if the same image denotes distinct symbols. -/
theorem ambiguity {P : Type} (draw : A → P) (decode : P → A)
    {a b : A} (same : draw a = draw b) (different : a ≠ b) :
    decode (draw a) ≠ a ∨ decode (draw b) ≠ b := by
  by_cases h : decode (draw a) = a
  · right
    rw [← same, h]
    exact different
  · exact Or.inl h

end EquiSymbol.Recurrence
