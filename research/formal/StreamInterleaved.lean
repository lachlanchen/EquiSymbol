import Mathlib.Algebra.BigOperators.Ring
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.LinearCombination
import Mathlib.Tactic.Linarith
import Mathlib.Data.Fintype.BigOperators

/-!
The language action space consists of text (including stop) and a disjoint
set of pictures. Different source positions may denote exactly the same
physical picture. A local label is never a learned embedding index.

The ceiling applies to input-equivalent requests. Neither an exchange of
two drawings nor a decoder with a visual side channel is assumed invariant.
-/

noncomputable section
namespace EquiSymbol.Interleaved
open scoped BigOperators
variable {J R T D U X : Type} [Fintype J] [Fintype R] [Fintype T] [DecidableEq R]

def pooled (address : J → R) (p : J → ℝ) (r : R) :=
  ∑ j, if address j = r then p j else 0

theorem conserve (address : J → R) (p : J → ℝ) :
    ∑ r, pooled address p r = ∑ j, p j := by
  unfold pooled
  rw [Finset.sum_comm]
  simp

theorem normalized (address : J → R) (p : J → ℝ) (q : T → ℝ) (g : ℝ)
    (hp : ∑ j, p j = 1) (hq : ∑ t, q t = 1) :
    (∑ t, (1-g) * q t) + ∑ r, g * pooled address p r = 1 := by
  rw [← Finset.mul_sum, ← Finset.mul_sum, conserve, hp, hq]
  ring

omit [Fintype R] in
theorem positive (address : J → R) (p : J → ℝ)
    (hp : ∀ j, 0 ≤ p j) (j : J) :
    p j ≤ pooled address p (address j) := by
  have h := Finset.single_le_sum (f := fun i => if address i = address j then p i else 0)
    (fun i _ => by by_cases eq : address i = address j <;> simp [eq,hp]) (Finset.mem_univ j)
  simpa [pooled] using h

omit [Fintype R] in
theorem permutation (address : J → R) (p : J → ℝ) (σ : R ≃ R) (r : R) :
    pooled (σ ∘ address) p (σ r) = pooled address p r := by
  simp [pooled]

omit [Fintype R] in
theorem reindex [Fintype X] (address : J → R) (p : J → ℝ) (e : X ≃ J) (r : R) :
    pooled (address ∘ e) (p ∘ e) r = pooled address p r := by
  exact Equiv.sum_comp e (fun j => if address j = r then p j else 0)

theorem contract (address : J → R) (p q : J → ℝ) :
    ∑ r, |pooled address p r - pooled address q r| ≤ ∑ j, |p j - q j| := by
  rw [← conserve address (fun j => |p j - q j|)]
  refine Finset.sum_le_sum (fun r _ => ?_)
  unfold pooled
  rw [← Finset.sum_sub_distrib]
  apply le_trans (Finset.abs_sum_le_sum_abs _ _)
  refine Finset.sum_le_sum (fun j _ => ?_)
  by_cases h : address j = r <;> simp [h]

theorem preserve_winner (address : J → R) (p q : J → ℝ) (a b : R)
    (gap : (∑ j, |p j - q j|) < pooled address p a - pooled address p b)
    (diff : a ≠ b) :
    pooled address q b < pooled address q a := by
  let f := fun r => |pooled address p r - pooled address q r|
  have two : f a + f b ≤ ∑ r, f r := by
    have h := Finset.sum_le_sum_of_subset_of_nonneg
      (Finset.subset_univ ({a,b} : Finset R)) (f := f)
      (fun i _ _ => by exact abs_nonneg _)
    simpa [diff] using h
  have h := lt_of_le_of_lt (le_trans two (contract address p q)) gap
  dsimp [f] at h
  linarith [le_abs_self (pooled address p a - pooled address q a),
    neg_le_abs (pooled address p b - pooled address q b)]

variable [Fintype D] [Fintype U] [DecidableEq J]

def project (h : J → U → ℝ) (k : J → D → ℝ) (q : D → ℝ) (u : U) :=
  ∑ d, q d * (∑ j, k j d * h j u)

theorem direct (h : J → U → ℝ) (k : J → D → ℝ) (q : D → ℝ)
    (ortho : ∀ i j, (∑ u, h i u * h j u) = if i = j then 1 else 0) (a : J) :
    ∑ u, project h k q u * h a u = ∑ d, q d * k a d := by
  unfold project
  simp_rw [Finset.sum_mul]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl (fun d _ => ?_)
  simp_rw [mul_assoc, ← Finset.mul_sum]
  congr 1
  simp_rw [Finset.sum_mul]
  rw [Finset.sum_comm]
  simp_rw [mul_assoc, ← Finset.mul_sum, ortho]
  simp

-- On two queries with different intended actions, how far do we have to
-- depart from the first output law to answer them both?
theorem swap_gap (p q : R → ℝ) (a b : R) (different : a ≠ b)
    (nonneg : ∀ r, 0 ≤ q r) (subprob : ∑ r, q r ≤ 1) :
    p a + q b - 1 ≤ p a - q a := by
  have h := Finset.sum_le_sum_of_subset_of_nonneg
    (Finset.subset_univ ({a,b} : Finset R)) (f := q)
    (fun i _ _ => nonneg i)
  have hh : q a + q b ≤ ∑ r, q r := by simpa [different] using h
  linarith

theorem blind_pair (p : R → ℝ) (a b : R) (different : a ≠ b)
    (nonneg : ∀ r, 0 ≤ p r) (subprob : ∑ r, p r ≤ 1) :
    p a + p b ≤ 1 := by
  linarith [swap_gap p p a b different nonneg subprob]

-- Frequencies of the distinct correct addresses among requests with the
-- same token string. Errors in spelling, extra text and missing stops can
-- be placed outside the set of successful rows, hence the subprobability.
omit [DecidableEq R] in
theorem blind_ceiling (count p : R → ℝ) (m : ℝ) (hm : 0 ≤ m)
    (upper : ∀ r, count r ≤ m) (hp : ∀ r, 0 ≤ p r) (unit : ∑ r, p r ≤ 1) :
    ∑ r, count r * p r ≤ m := by
  calc
    _ ≤ ∑ r, m * p r := Finset.sum_le_sum (fun r _ => mul_le_mul_of_nonneg_right (upper r) (hp r))
    _ = m * ∑ r, p r := (Finset.mul_sum _ _ _).symm
    _ ≤ m := by simpa using mul_le_mul_of_nonneg_left unit hm

theorem tight (count : R → ℝ) (r : R) :
    ∑ i, count i * (if i = r then (1 : ℝ) else 0) = count r := by
  simp

-- A stochastic image-conditioned decoder must depart from every
-- input-blind reference distribution by at least its excess hits.
omit [DecidableEq R] in
theorem required_shift (count p q : R → ℝ) (m : ℝ) (hm : 0 ≤ m)
    (hc : ∀ r, 0 ≤ count r) (upper : ∀ r, count r ≤ m)
    (hp : ∀ r, 0 ≤ p r) (unit : ∑ r, p r ≤ 1) :
    (∑ r, count r * q r) - m ≤ ∑ r, count r * |q r - p r| := by
  have start := blind_ceiling count p m hm upper hp unit
  apply le_trans (sub_le_sub_left start (∑ r, count r * q r))
  rw [← Finset.sum_sub_distrib]
  refine Finset.sum_le_sum (fun r _ => ?_)
  rw [← mul_sub]
  exact mul_le_mul_of_nonneg_left (le_abs_self _) (hc r)

end EquiSymbol.Interleaved
end
