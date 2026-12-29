import Mathlib.Data.Nat.Dist
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-!
One mark may be registered at several possible sites. Disjoint regions
separate choices of site from decisions about which marks to print.
-/

noncomputable section
namespace EquiSymbol.Reflow
open Finset

/-- Strict nearest ownership prevents two marks from spending one event. -/
def Near (ticks : Finset ℕ) (x : ℕ) :=
  ((range (x+2)).filter fun t => Nat.dist x t ≤ 1 ∧
    ∀ y ∈ ticks, y ≠ x → Nat.dist x t < Nat.dist y t)

theorem self_site (ticks : Finset ℕ) (x : ℕ) : x ∈ Near ticks x := by
  simp only [Near, mem_filter, mem_range, Nat.dist_self]
  refine ⟨by omega, by omega, ?_⟩
  intro y _ h
  unfold Nat.dist
  omega

theorem unique (ticks : Finset ℕ) {x y t : ℕ} (u : x ∈ ticks) (v : y ∈ ticks)
    (p : t ∈ Near ticks x) (q : t ∈ Near ticks y) : x = y := by
  by_contra h
  simp only [Near, mem_filter] at p q
  exact lt_asymm (p.2.2 _ v (Ne.symm h)) (q.2.2 _ u h)

variable {I J : Type} [DecidableEq J]

def empty (a : J → ℝ) (t : Finset J) := ∏ j ∈ t, (1 + a j)⁻¹

/-- The probability of a single success, with the other sites quiet. -/
def atSite (a q : J → ℝ) (t : Finset J) (x : J) :=
    (a x * q x / (1 + a x)) * empty a (t.erase x)

theorem one_site (a q : J → ℝ) (t : Finset J) (x : J) (hx : x ∈ t) :
    atSite a q t x = empty a t * (a x * q x) := by
  unfold atSite empty
  rw [← prod_erase_mul t (fun j => (1 + a j)⁻¹) hx, div_eq_mul_inv]
  ring

theorem region_sum (a q : J → ℝ) (t : Finset J) :
    ∑ x ∈ t, atSite a q t x = empty a t * ∑ x ∈ t, a x * q x := by
  rw [mul_sum]
  exact sum_congr rfl fun x hx => one_site a q t x hx

variable [Fintype I] [DecidableEq I]

/-- Sum all physical placements, including the no-event factor on every
unassigned background site. No assumption about equality of shape laws. -/
theorem all_placements (r : I → Finset J) (a : J → ℝ) (q : I → J → ℝ) (bg : Finset J)
    (regions : Set.PairwiseDisjoint (↑(univ : Finset I)) r)
    (outside : Disjoint bg (univ.biUnion r)) :
    empty a bg * (∑ x ∈ Fintype.piFinset r, ∏ i, atSite a (q i) (r i) (x i)) =
      empty a (bg ∪ univ.biUnion r) * ∏ i, ∑ j ∈ r i, a j * q i j := by
  rw [← prod_univ_sum r (fun i j => atSite a (q i) (r i) j)]
  simp_rw [region_sum]
  rw [prod_mul_distrib]
  unfold empty
  rw [prod_union outside, prod_biUnion regions, mul_assoc]

omit [DecidableEq J] in
theorem separate_choices (r : I → Finset J)
    (regions : Set.PairwiseDisjoint (↑(univ : Finset I)) r) (x : I → J)
    (hx : x ∈ Fintype.piFinset r) : Function.Injective x := by
  intro i j h
  by_contra ne
  have aj := Fintype.mem_piFinset.mp hx j
  rw [← h] at aj
  exact disjoint_left.mp (regions (mem_univ i) (mem_univ j) ne)
    (Fintype.mem_piFinset.mp hx i) aj

/-- Enlarging a feasible address set weakly increases the likelihood.
This observation alone cannot justify changing the deployment. -/
theorem region_bound (t : Finset J) (a q : J → ℝ) (x : J) (hx : x ∈ t)
    (p : ∀ j ∈ t, 0 ≤ a j) (g : ∀ j ∈ t, 0 ≤ q j) :
    atSite a q t x ≤ ∑ j ∈ t, atSite a q t j := by
  rw [one_site _ _ _ _ hx, region_sum]
  have h : 0 ≤ empty a t := by
    apply prod_nonneg
    intro j hj
    have := p j hj
    positivity
  exact mul_le_mul_of_nonneg_left (single_le_sum (f := fun j => a j * q j)
    (fun j hj => mul_nonneg (p j hj) (g j hj)) hx) h

omit [DecidableEq J] in
/-- Normalize after accounting for all local address paths. -/
theorem responsibility (t : Finset J) (a q : J → ℝ)
    (h : 0 < ∑ j ∈ t, a j * q j) :
    (∑ j ∈ t, a j * q j / (∑ k ∈ t, a k * q k)) = 1 := by
  rw [← sum_div, div_self h.ne']

/-- Differentiate the negative log probability in one event logit.
The second term is the posterior responsibility of that site. -/
theorem location_gradient (z q r C : ℝ) (hq : 0 < q) (hr : 0 ≤ r) :
    HasDerivAt (fun u => Real.log (1+Real.exp u) + C - Real.log (Real.exp u * q+r))
      (Real.exp z/(1+Real.exp z) - Real.exp z*q/(Real.exp z*q+r)) z := by
  have left : HasDerivAt (fun u : ℝ => 1+Real.exp u) (Real.exp z) z := by
    simpa using (hasDerivAt_const z (1:ℝ)).add (Real.hasDerivAt_exp z)
  have right := ((Real.hasDerivAt_exp z).mul_const q).add_const r
  exact ((left.log (by positivity)).add_const C).sub (right.log (by positivity))

/-- A site should be encouraged exactly when naming the requested mark
there is easier than the total competing odds in its region. -/
theorem sign_law (a q r : ℝ) (ha : 0 < a) (hq : 0 < q) (hr : 0 ≤ r) :
    a/(1+a) - a*q/(a*q+r) < 0 ↔ r < q := by
  rw [sub_neg, div_lt_div_iff (by positivity) (by positivity)]
  constructor
  · intro h
    apply (mul_lt_mul_left ha).mp
    nlinarith only [h]
  · intro h
    nlinarith only [mul_lt_mul_of_pos_left h ha]

end EquiSymbol.Reflow
