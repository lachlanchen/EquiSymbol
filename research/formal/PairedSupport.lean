import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Data.Finset.Lattice
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-!
A reader may reveal a proposed quote unchanged or withhold it completely.
H is a correct proposal, M a miss on an answerable page, A an absent answer.
The conditional supervision below is over H,A pairs on the same passage.
-/
noncomputable section
namespace EquiSymbol.PairedSupport
open Finset

/-- Unnormalized mass of the assignment H on the left, A on the right. -/
def pair (h a h' a' : ℝ) : ℝ :=
  Real.exp h * Real.exp a' / (Real.exp h * Real.exp a' + Real.exp h' * Real.exp a)

/-- Conditional on one H and one A, all row normalizers cancel, including
their miss terms. This is the conditional law used as the pair objective. -/
theorem pair_from_normalized (h a h' a' z z' : ℝ) (hz : 0 < z) (hz' : 0 < z') :
    ((Real.exp h / z)*(Real.exp a' / z')) /
      ((Real.exp h / z)*(Real.exp a' / z') + (Real.exp h' / z')*(Real.exp a / z))
      = pair h a h' a' := by
  unfold pair
  field_simp
  ring

theorem as_margin (h a h' a' : ℝ) :
    pair h a h' a' = 1 / (1 + Real.exp ((h'-a') - (h-a))) := by
  have step : (h'-a') - (h-a) = h'+a - (h+a') := by ring
  rw [step, Real.exp_sub, Real.exp_add, Real.exp_add]
  unfold pair
  field_simp

def loss (x y : ℝ) : ℝ := Real.log (1+Real.exp (y-x))

theorem exactly_log_loss (h a h' a' : ℝ) :
    - Real.log (pair h a h' a') = loss (h-a) (h'-a') := by
  rw [as_margin,one_div,Real.log_inv,neg_neg]
  rfl

theorem shared_offset_invisible (x y b : ℝ) :
    loss (x+b) (y+b) = loss x y := by
  unfold loss
  rw [show y+b-(x+b)=y-x by ring]

theorem feasible_cut (x y : ℝ) : (∃ t, t ≤ x ∧ y < t) ↔ y < x := by
  constructor
  · rintro ⟨t, pos, neg⟩
    exact lt_of_lt_of_le neg pos
  · exact fun h => ⟨x,le_rfl,h⟩

/-- The pair loss bounds the count of pairs which no common cutoff
could possibly solve, even allowing the cutoff to vary across pairs. -/
theorem inversion_bound {I : Type*} (s : Finset I) (x y : I → ℝ) :
    ((s.filter fun i => x i ≤ y i).card : ℝ) * Real.log 2 ≤
        ∑ i ∈ s, loss (x i) (y i) := by
  have nonneg (i : I) : 0 ≤ loss (x i) (y i) :=
    Real.log_nonneg (by linarith [Real.exp_pos (y i - x i)])
  calc
    _ = ∑ _i ∈ s.filter (fun i => x i ≤ y i), Real.log 2 := by simp
    _ ≤ ∑ i ∈ s.filter (fun i => x i ≤ y i), loss (x i) (y i) := by
      apply sum_le_sum
      intro i hi
      have h := (mem_filter.mp hi).2
      have e := Real.add_one_le_exp (y i-x i)
      exact Real.log_le_log (by norm_num) (by linarith)
    _ ≤ _ := sum_le_sum_of_subset_of_nonneg (filter_subset _ _) (fun i _ _ => nonneg i)

/-- Losing the absolute offset is consequential even at arbitrarily good
pair losses. A shared shift can put every member above the cutoff. -/
theorem force_both (x y t : ℝ) : ∃ b, t ≤ x+b ∧ t ≤ y+b ∧ loss (x+b) (y+b) = loss x y := by
  refine ⟨t - min x y, ?_, ?_, shared_offset_invisible ..⟩
  · linarith [min_le_left x y]
  · linarith [min_le_right x y]

/-- Stability for a pre-specified pair of questions and uncertain scores.
The lower endpoint is open because equality releases the absent answer. -/
theorem robust_cut (x y δ : ℝ) (hd : 0 ≤ δ) :
    (∃ t, ∀ a b, |a-x| ≤ δ → |b-y| ≤ δ → t ≤ a ∧ b < t) ↔ 2*δ < x-y := by
  constructor
  · rintro ⟨t,ht⟩
    have r := ht (x-δ) (y+δ) (abs_le.mpr (by constructor <;> linarith))
      (abs_le.mpr (by constructor <;> linarith))
    linarith [r.1,r.2]
  · intro h
    refine ⟨x-δ, ?_⟩
    intro a b ha hb
    exact ⟨by linarith [(abs_le.mp ha).1],by linarith [(abs_le.mp hb).2]⟩

/-- An individual cutoff works for the entire collection if the smallest
hit score exceeds the largest negative, a stronger condition than a different
cutoff on every pair. -/
theorem universal_cut {I : Type*} (s : Finset I) (hne : s.Nonempty) (x y : I → ℝ) :
    (∃ t, ∀ i ∈ s, t ≤ x i ∧ y i < t) ↔ ∀ i ∈ s, ∀ j ∈ s, y i < x j := by
  constructor
  · rintro ⟨t,h⟩ i hi j hj
    exact lt_of_lt_of_le (h i hi).2 (h j hj).1
  · intro h
    obtain ⟨j,hj,m⟩ := exists_min_image s x hne
    exact ⟨x j,fun i hi => ⟨m i hi, h i hi j hj⟩⟩

/-- Whenever some hits must be retained, there is no need to discretize
or search the whole real line. An observed score realizes the identical
vector of decisions, including all ties. -/
theorem observed_boundary {I : Type*} (s : Finset I) (x : I → ℝ)
    (t : ℝ) (h : ∃ j ∈ s, t ≤ x j) :
    ∃ j ∈ s, ∀ i ∈ s, (t ≤ x i ↔ x j ≤ x i) := by
  obtain ⟨j,hj,hx⟩ := h
  have hn : (s.filter fun i => t ≤ x i).Nonempty :=
    ⟨j,mem_filter.mpr ⟨hj,hx⟩⟩
  obtain ⟨k,hk,m⟩ := exists_min_image _ x hn
  obtain ⟨hp,hq⟩ := mem_filter.mp hk
  exact ⟨k,hp,fun i hi => ⟨fun hz => m i (mem_filter.mpr ⟨hi,hz⟩),fun hz => hq.trans hz⟩⟩

/-- Removing the denominator eliminates numerical comparisons of almost
equal weighted scores on the calibration set. -/
theorem objective_order (H D H' D' P A : ℝ) (p : 0 < P) (a : 0 < A) :
    ((H / P + D / A) / 2 ≤ (H' / P + D' / A) / 2) ↔
      H*A+D*P ≤ H'*A+D'*P := by
  field_simp
  exact div_le_div_right (by positivity)

end EquiSymbol.PairedSupport
