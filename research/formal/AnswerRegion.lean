import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.Topology.MetricSpace.Contracting
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! A binary occupancy law on an arbitrary finite graph with at most
four neighbours per site. The oracle is a field, never the reference mask. -/
namespace EquiSymbol.AnswerRegion
open Finset
open scoped NNReal

noncomputable section

def occupancy (x : ℝ) := Real.exp x / (1 + Real.exp x)

theorem balance (x p : ℝ) :
    p = occupancy x ↔ (1 - p) * Real.exp x = p := by
  have hp : 0 < 1 + Real.exp x := by positivity
  rw [occupancy, eq_div_iff hp.ne']
  constructor <;> intro h <;> linarith

theorem internal (x : ℝ) : 0 < occupancy x ∧ occupancy x < 1 := by
  unfold occupancy
  constructor
  · positivity
  · exact (div_lt_one (by positivity : 0 < 1 + Real.exp x)).mpr (by linarith)

theorem slope (x : ℝ) :
    HasDerivAt occupancy (Real.exp x / (1 + Real.exp x)^2) x := by
  have denom : 1 + Real.exp x ≠ 0 := by positivity
  have d := (Real.hasDerivAt_exp x).div ((Real.hasDerivAt_exp x).const_add 1) denom
  rw [show Real.exp x * (1 + Real.exp x) - Real.exp x * Real.exp x = Real.exp x by ring] at d
  exact d

theorem quarter (x y : ℝ) :
    ‖occupancy x - occupancy y‖ ≤ (1/4:ℝ) * ‖x-y‖ := by
  have bound (z : ℝ) : ‖Real.exp z / (1+Real.exp z)^2‖ ≤ (1/4:ℝ) := by
    rw [Real.norm_eq_abs, abs_of_pos (by positivity)]
    apply (div_le_iff₀ (by positivity : 0 < (1+Real.exp z)^2)).mpr
    linarith only [sq_nonneg (Real.exp z - 1)]
  exact Convex.norm_image_sub_le_of_norm_hasDerivWithin_le
    (fun z _ => (slope z).hasDerivWithinAt) (fun z _ => bound z)
    (convex_univ : Convex ℝ (Set.univ : Set ℝ)) (Set.mem_univ y) (Set.mem_univ x)

variable {I : Type} [Fintype I]

def drive (G : I → Finset I) (b p : I → ℝ) (i : I) :=
  b i + (3/8:ℝ) * ∑ j ∈ G i, (2*p j - 1)

def step (G : I → Finset I) (b p : I → ℝ) : I → ℝ :=
  fun i => occupancy (drive G b p i)

theorem local_gain (G : I → Finset I) (b p q : I → ℝ)
    (h : ∀ i, (G i).card ≤ 4) (i : I) :
    ‖drive G b p i - drive G b q i‖ ≤ 3 * ‖p-q‖ := by
  have count : ((G i).card:ℝ) ≤ 4 := by exact_mod_cast h i
  have each (j : I) : ‖(2*p j - 1)-(2*q j - 1)‖ ≤ 2 * ‖p-q‖ := by
    rw [sub_sub_sub_cancel_right, ← mul_sub, norm_mul, Real.norm_of_nonneg (by norm_num : (0:ℝ) ≤ 2)]
    exact mul_le_mul_of_nonneg_left (norm_le_pi_norm (p-q) j) (by norm_num)
  unfold drive
  rw [add_sub_add_left_eq_sub, ← mul_sub, ← Finset.sum_sub_distrib, norm_mul,
    Real.norm_of_nonneg (by norm_num : (0:ℝ) ≤ 3/8)]
  have hsum := norm_sum_le (G i) (fun j => (2*p j - 1)-(2*q j - 1))
  have next := hsum.trans (sum_le_sum (s:=G i) (fun j _ => each j))
  rw [sum_const, nsmul_eq_mul] at next
  linarith only [next.trans (mul_le_mul_of_nonneg_right count (by positivity : 0 ≤ 2 * ‖p-q‖))]

theorem contraction (G : I → Finset I) (b : I → ℝ)
    (h : ∀ i, (G i).card ≤ 4) :
    ContractingWith (3/4 : ℝ≥0) (step G b) := by
  refine ⟨by apply NNReal.coe_lt_coe.mp; norm_num, LipschitzWith.of_dist_le_mul ?_⟩
  intro p q
  rw [dist_eq_norm,dist_eq_norm]
  push_cast
  apply (pi_norm_le_iff_of_nonneg (by positivity)).mpr
  intro i
  refine (quarter (drive G b p i) (drive G b q i)).trans ?_
  linarith only [local_gain G b p q h i]

theorem equilibrium (G : I → Finset I) (b : I → ℝ)
    (h : ∀ i, (G i).card ≤ 4) :
    ∃! p, step G b p = p := by
  have a := contraction G b h
  exact ⟨_,a.fixedPoint_isFixedPt,fun _ hx => a.fixedPoint_unique hx⟩

theorem residual (G : I → Finset I) (b p q : I → ℝ)
    (h : ∀ i, (G i).card ≤ 4) (target : step G b q = q) :
    ‖p-q‖ ≤ 4 * ‖p-step G b p‖ := by
  have a := contraction G b h
  have w := a.dist_fixedPoint_le p
  rw [← a.fixedPoint_unique target,dist_eq_norm,dist_eq_norm] at w
  push_cast at w
  rw [show ∀ z : ℝ, z / (1-3/4) = 4*z by intro z; ring] at w
  exact w

theorem same_mask (G : I → Finset I) (b p q : I → ℝ)
    (h : ∀ i, (G i).card ≤ 4) (target : step G b q = q) (i : I)
    (margin : 4 * ‖p-step G b p‖ < |p i - 1/2|) :
    1/2 ≤ p i ↔ 1/2 ≤ q i := by
  have near := lt_of_le_of_lt ((norm_le_pi_norm (p-q) i).trans
    (residual G b p q h target)) margin
  rw [Pi.sub_apply, Real.norm_eq_abs] at near
  by_cases c : 1/2 ≤ p i
  · rw [abs_of_nonneg (sub_nonneg.mpr c)] at near
    exact iff_of_true c (by linarith [(abs_lt.mp near).2])
  · rw [abs_of_neg (sub_neg.mpr (lt_of_not_ge c))] at near
    exact iff_of_false c (by linarith [(abs_lt.mp near).1])

/-- A change to all local fields with maximum magnitude d can change
the equilibrium probabilities by at most d, even through the edges. -/
theorem field_stability (G : I → Finset I) (b c p q : I → ℝ)
    (h : ∀ i, (G i).card ≤ 4) (base : step G b p = p) (target : step G c q = q) :
    ‖p-q‖ ≤ ‖b-c‖ := by
  have perturb : ‖step G b p - step G c p‖ ≤ (1/4:ℝ) * ‖b-c‖ := by
    apply (pi_norm_le_iff_of_nonneg (by positivity)).mpr
    intro i
    refine (quarter (drive G b p i) (drive G c p i)).trans ?_
    unfold drive
    rw [add_sub_add_right_eq_sub]
    exact mul_le_mul_of_nonneg_left (norm_le_pi_norm (b-c) i) (by norm_num)
  rw [base] at perturb
  linarith only [residual G c p q h target, perturb]

/-- Simultaneous uncertainty about the field and the iterative solution. -/
theorem uncertain_mask (G : I → Finset I) (b c p q : I → ℝ)
    (h : ∀ i, (G i).card ≤ 4) (target : step G c q = q) (i : I)
    (margin : 4 * ‖p-step G b p‖ + ‖b-c‖ < |p i - 1/2|) :
    1/2 ≤ p i ↔ 1/2 ≤ q i := by
  obtain ⟨m, hm, _⟩ := equilibrium G b h
  have tri := dist_triangle p m q
  simp only [dist_eq_norm] at tri
  have total := tri.trans (add_le_add
    (residual G b p m h hm) (field_stability G b c m q h hm target))
  have near := lt_of_le_of_lt ((norm_le_pi_norm (p-q) i).trans total) margin
  rw [Pi.sub_apply, Real.norm_eq_abs] at near
  by_cases z : 1/2 ≤ p i
  · rw [abs_of_nonneg (sub_nonneg.mpr z)] at near
    exact iff_of_true z (by linarith [(abs_lt.mp near).2])
  · rw [abs_of_neg (sub_neg.mpr (lt_of_not_ge z))] at near
    exact iff_of_false z (by linarith [(abs_lt.mp near).1])

end
end EquiSymbol.AnswerRegion
