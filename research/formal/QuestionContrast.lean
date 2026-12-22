import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum

/-!
Two requests on one scene. At the first different action, the two
root-to-leaf paths first disagree at a node of a visual tree. Call its
two observed child subtrees X and Y. An address i in X has weight a i
on question one and c i on question two. An address j in Y has weight
d j on question one and b j on question two.

For conditionally independent answers, a i * b j is the probability of
one ordering of the two addresses and c i * d j the other. Common
history factors cancel. The comparison conditions on observing one
event from each subtree, without revealing the two addresses. It need
not condition on any of the answer suffix after the divergence.
-/

namespace EquiSymbol.QuestionContrast

noncomputable section

def orientation (u v : ℝ) : ℝ := u / (u + v)

def risk (u v r : ℝ) : ℝ := u * (1 - r)^2 + v * r^2

theorem calibrated (u v r : ℝ) (h : 0 < u + v) :
    risk u v r - risk u v (orientation u v) =
      (u + v) * (r - orientation u v)^2 := by
  unfold risk orientation
  field_simp [ne_of_gt h]
  ring

theorem unique_minimum (u v r : ℝ) (h : 0 < u + v) :
    risk u v r ≤ risk u v (orientation u v) ↔ r = orientation u v := by
  rw [← sub_nonpos, calibrated u v r h]
  constructor
  · intro le
    by_contra ne
    exact (not_lt.mpr le) (mul_pos h (sq_pos_of_ne_zero (sub_ne_zero.mpr ne)))
  · intro e
    simp [e]

theorem half (u v : ℝ) (h : 0 < u + v) :
    1 / 2 < orientation u v ↔ v < u := by
  unfold orientation
  rw [lt_div_iff h]
  constructor <;> intro e <;> linarith

theorem common (u v t : ℝ) (h : t ≠ 0) :
    orientation (t * u) (t * v) = orientation u v := by
  unfold orientation
  rw [← mul_add, mul_div_mul_left _ _ h]

/-- Question factors r,s and branch factors x,y cancel simultaneously. -/
theorem no_nuisance (a b c d r s x y : ℝ) (h : r * s * x * y ≠ 0) :
    orientation ((r*x*a) * (s*y*b)) ((s*x*c) * (r*y*d)) =
      orientation (a*b) (c*d) := by
  convert common (a*b) (c*d) (r*s*x*y) h using 2 <;> ring

theorem blind (x y : ℝ) (h : 0 < x*y) :
    orientation (x*y) (x*y) = 1 / 2 := by
  unfold orientation
  have hh : 0 < x*y + x*y := add_pos h h
  rw [div_eq_div_iff (ne_of_gt hh) (by norm_num : (2:ℝ) ≠ 0)]
  ring

variable {X Y : Type} [Fintype X] [Fintype Y]

def total (u : X → Y → ℝ) := ∑ i, ∑ j, u i j

theorem product (a : X → ℝ) (b : Y → ℝ) :
    total (fun i j => a i*b j) = (∑ i, a i) * (∑ j, b j) := by
  rw [total, Finset.sum_mul]
  simp only [Finset.mul_sum]

theorem sum_risk (u v : X → Y → ℝ) (r : ℝ) :
    total (fun i j => risk (u i j) (v i j) r) = risk (total u) (total v) r := by
  simp only [total, risk, Finset.sum_mul, Finset.sum_add_distrib]

theorem center (u v : X → Y → ℝ) (h : ∀ i j, 0 < u i j + v i j) :
    total (fun i j => (u i j + v i j) * orientation (u i j) (v i j)) =
      total u := by
  unfold total
  refine Finset.sum_congr rfl (fun i _ => Finset.sum_congr rfl ?_)
  intro j _
  exact mul_div_cancel₀ _ (ne_of_gt (h i j))

def regret (u v : X → Y → ℝ) (r : ℝ) (i : X) (j : Y) :=
  (u i j + v i j) * (r - orientation (u i j) (v i j))^2

def fine (u v : X → Y → ℝ) :=
  total (fun i j => risk (u i j) (v i j) (orientation (u i j) (v i j)))

def pooled (u v : X → Y → ℝ) := orientation (total u) (total v)

/-- The exact penalty for concealing the identities of both actions. -/
theorem pooling_penalty (u v : X → Y → ℝ) (h : ∀ i j, 0 < u i j + v i j)
    (r : ℝ) :
    risk (total u) (total v) r - fine u v = total (regret u v r) := by
  rw [← sum_risk]
  unfold fine total
  rw [← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl (fun i _ => ?_)
  rw [← Finset.sum_sub_distrib]
  exact Finset.sum_congr rfl (fun j _ => calibrated _ _ r (h i j))

theorem decomposition (u v : X → Y → ℝ) (h : ∀ i j, 0 < u i j + v i j)
    (hh : 0 < total u + total v) (r : ℝ) :
    risk (total u) (total v) r - fine u v =
      total (regret u v (pooled u v)) +
      (total u + total v) * (r - pooled u v)^2 := by
  rw [← pooling_penalty u v h, pooled, ← calibrated _ _ r hh]
  ring

theorem lossless (u v : X → Y → ℝ) (h : ∀ i j, 0 < u i j + v i j) :
    risk (total u) (total v) (pooled u v) = fine u v ↔
     ∀ i j, orientation (u i j) (v i j) = pooled u v := by
  rw [← sub_eq_zero, pooling_penalty u v h, total]
  have nh (i : X) (j : Y) : 0 ≤ regret u v (pooled u v) i j :=
    mul_nonneg (h i j).le (sq_nonneg _)
  rw [Finset.sum_eq_zero_iff_of_nonneg
    (fun i _ => Finset.sum_nonneg (fun j _ => nh i j))]
  constructor
  · intro zero i j
    have g := (Finset.sum_eq_zero_iff_of_nonneg (fun j _ => nh i j)).mp
      (zero i (Finset.mem_univ i)) j (Finset.mem_univ j)
    by_contra ne
    exact (ne_of_gt (mul_pos (h i j)
      (sq_pos_of_ne_zero (sub_ne_zero.mpr (Ne.symm ne))))) g
  · intro all i _
    exact Finset.sum_eq_zero (fun j _ => by simp [regret, all])

/-- For each pair of addresses, clearing denominators gives an exact
test for lossless aggregation in terms of unnormalised masses. -/
theorem same_iff (a b c d : ℝ) (h : 0 < a+b) (k : 0 < c+d) :
    orientation a b = orientation c d ↔ a*d = b*c := by
  unfold orientation
  rw [div_eq_div_iff (ne_of_gt h) (ne_of_gt k)]
  constructor <;> intro e <;> nlinarith

/-- The pooled optimum can be trained without enumerating all pairs. -/
theorem event_rule (a c : X → ℝ) (b d : Y → ℝ) :
    pooled (fun i j => a i*b j) (fun i j => c i*d j) =
      orientation ((∑ i, a i) * (∑ j, b j)) ((∑ i, c i) * (∑ j, d j)) := by
  rw [pooled, product, product]

theorem visible_optimal (a c : X → ℝ) (b d : Y → ℝ) (r : ℝ)
    (h : 0 < (∑ i, a i)*(∑ j, b j) + (∑ i, c i)*(∑ j, d j)) :
    let U := fun i j => a i*b j
    let V := fun i j => c i*d j
    risk (total U) (total V) r ≤ risk (total U) (total V) (pooled U V) ↔
      r = orientation ((∑ i, a i)*(∑ j, b j)) ((∑ i, c i)*(∑ j, d j)) := by
  dsimp only
  rw [event_rule, product, product]
  exact unique_minimum _ _ r h

/-- Conditioning on an unordered pair gives no incentive to fix a
common preference for an unrelated answer, however large. -/
theorem confident_and_wrong (u : ℝ) (h : 1 < u) :
    u < 2*u ∧ (1:ℝ) < 2*u ∧
    1 - orientation (u*u) (1*1) = 1/(u^2+1) := by
  refine ⟨by linarith,by linarith,?_⟩
  unfold orientation
  rw [← pow_two, one_mul]
  have k : 0 < u^2+1 := by positivity
  field_simp [ne_of_gt k]

/-- The first address in a subtree can vote in the opposite direction
from the subtree, even with strictly positive weights. -/
theorem reversal :
    (1:ℝ)/2 < orientation (4*3) (1*1) ∧
    orientation ((4+1)*3) ((1+20)*1) < 1/2 := by
  norm_num [orientation]

/-- Signed change of the Brier loss at two odds. No absolute
normalisation is needed to determine which assignment improves it. -/
theorem stronger (u v r s : ℝ) (uv : 0 < u+v) (le : r < s)
    (saf : s ≤ orientation u v) : risk u v s < risk u v r := by
  have k : (s - orientation u v)^2 < (r - orientation u v)^2 := by
    nlinarith [mul_pos (sub_pos.mpr le) (sub_pos.mpr (lt_of_lt_of_le le saf))]
  linarith only [mul_lt_mul_of_pos_left k uv, calibrated u v r uv, calibrated u v s uv]

end
end EquiSymbol.QuestionContrast
