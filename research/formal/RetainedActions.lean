import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-!
Directed relative entropy before and after pooling actions, and the exact
minimum cost of reaching a weighted tie with a specified rival. All
variables in a sum range over the common positive support. Empty branches
and impossible addresses can be removed from both distributions.
-/

noncomputable section
open Real Finset
namespace EquiSymbol.RetainedActions

variable {I : Type}

def term (x u : ℝ) := x * (log x - log u)
def gap (x u : ℝ) := u - x + term x u
def bound (x y r : ℝ) :=
  term x (r * ((x+y)/(1+r))) + term y ((x+y)/(1+r))

theorem branch (s : Finset I) (p q : I → ℝ) {x u : ℝ}
    (hx : 0 < x) (hu : 0 < u)
    (hp : ∀ i ∈ s, 0 < p i) (hq : ∀ i ∈ s, 0 < q i)
    (mass : ∑ i ∈ s, p i = 1) :
    ∑ i ∈ s, term (x * p i) (u * q i) =
    term x u + x * ∑ i ∈ s, term (p i) (q i) := by
  calc
    _ = ∑ i ∈ s, (term x u * p i + x * term (p i) (q i)) := by
      refine sum_congr rfl fun i hi => ?_
      unfold term
      rw [log_mul hx.ne' (hp i hi).ne', log_mul hu.ne' (hq i hi).ne']
      ring
    _ = _ := by rw [sum_add_distrib, ← mul_sum, ← mul_sum, mass, mul_one]

theorem tangent {x u a : ℝ} (hx : 0 < x) (hu : 0 < u) (ha : 0 < a) :
    gap x a + (1 - x / a) * (u - a) ≤ gap x u := by
  have h := mul_le_mul_of_nonneg_left
    (log_le_sub_one_of_pos (div_pos hu ha)) hx.le
  rw [log_div hu.ne' ha.ne'] at h
  have e : x * (u / a - 1) = x / a * (u - a) := by
    field_simp
  rw [e] at h
  unfold gap term
  linarith

theorem nonnegative {x u : ℝ} (hx : 0 < x) (hu : 0 < u) : 0 ≤ gap x u := by
  simpa [gap, term, div_self hx.ne'] using tangent hx hu hx

theorem pooling (s : Finset I) (p q : I → ℝ) {x u : ℝ}
    (hx : 0 < x) (hu : 0 < u)
    (hp : ∀ i ∈ s, 0 < p i) (hq : ∀ i ∈ s, 0 < q i)
    (mass : ∑ i ∈ s, p i = x) (other : ∑ i ∈ s, q i = u) :
    term x u ≤ ∑ i ∈ s, term (p i) (q i) := by
  have h : ∀ i ∈ s, p i * (log x - log u) + (p i - (x / u) * q i)
      ≤ term (p i) (q i) := by
    intro i hi
    have a := hp i hi
    have b := hq i hi
    have w := mul_le_mul_of_nonneg_left
      (log_le_sub_one_of_pos (div_pos (mul_pos hx b) (mul_pos hu a))) a.le
    rw [log_div (mul_pos hx b).ne' (mul_pos hu a).ne',
        log_mul hx.ne' b.ne', log_mul hu.ne' a.ne', mul_sub _ _ (1 : ℝ), mul_one] at w
    have k : p i * (x * q i / (u * p i)) = x / u * q i := by
      field_simp
      ring
    rw [k] at w
    unfold term
    linarith
  have hs := sum_le_sum h
  rw [sum_add_distrib, ← sum_mul, sum_sub_distrib, ← mul_sum, mass, other,
    div_mul_cancel₀ _ hu.ne', sub_self, add_zero] at hs
  exact hs

theorem tie {x y r : ℝ} (hr : 0 < r) :
    let b := (x+y)/(1+r)
    r * b + b = x + y ∧ gap x (r * b) + gap y b = bound x y r := by
  dsimp only
  have e : r * ((x+y)/(1+r)) + ((x+y)/(1+r)) = x+y := by
    field_simp
    ring
  exact ⟨e, by unfold gap bound; linarith⟩

/-- The competitor's weight divided by the incumbent's weight is r.
At equality the incumbent can lose under an adverse tie rule. -/
theorem reversal {x y u v r : ℝ}
    (hx : 0 < x) (hy : 0 < y) (hu : 0 < u) (hv : 0 < v)
    (hr : 0 < r) (was : r*y ≤ x) (now : u ≤ r*v) :
    bound x y r ≤ gap x u + gap y v := by
  let b := (x+y)/(1+r)
  have hb : 0 < b := by dsimp [b]; positivity
  have h := tie (x := x) (y := y) hr
  change r*b + b = x+y ∧ gap x (r*b) + gap y b = bound x y r at h
  have e : (1-x/(r*b))*(u-r*b) + (1-y/b)*(v-b) =
      (x-r*y)*(r*v-u) / ((1+r)*(r*b)) := by
    have k : x = (1+r)*b-y := by linarith [h.1]
    rw [k]
    field_simp
    ring
  have q := div_nonneg (mul_nonneg (sub_nonneg.mpr was) (sub_nonneg.mpr now))
    (show 0 ≤ (1+r)*(r*b) by positivity)
  rw [← e] at q
  linarith only [tangent hx hu (mul_pos hr hb), tangent hy hv hb, h.2, q]

/-- Write a finite distribution as an incumbent, a rival, and the rest.
This bound also works when the remaining addresses change arbitrarily. -/
theorem retained (s : Finset I) (p q : I → ℝ) {x y u v r : ℝ}
    (hx : 0 < x) (hy : 0 < y) (hu : 0 < u) (hv : 0 < v)
    (hr : 0 < r) (was : r*y ≤ x)
    (hp : ∀ i ∈ s, 0 < p i) (hq : ∀ i ∈ s, 0 < q i)
    (mass : x+y+(∑ i ∈ s, p i) = u+v+(∑ i ∈ s, q i))
    (budget : term x u + term y v + (∑ i ∈ s, term (p i) (q i)) < bound x y r) :
    r*v < u := by
  by_contra! now
  have h : 0 ≤ ∑ i ∈ s, gap (p i) (q i) :=
    sum_nonneg fun i hi => nonnegative (hp i hi) (hq i hi)
  unfold gap at h
  rw [sum_add_distrib, sum_sub_distrib] at h
  have e := reversal hx hy hu hv hr was now
  unfold gap at e
  linarith only [budget, mass, h, e]

theorem attained (s : Finset I) (p : I → ℝ) {x y r : ℝ} (hr : 0 < r) :
    let b := (x+y)/(1+r)
    r*b+b+(∑ i ∈ s, p i) = x+y+(∑ i ∈ s, p i) ∧
    term x (r*b) + term y b + (∑ i ∈ s, term (p i) (p i)) = bound x y r := by
  dsimp only
  rw [(tie (x := x) (y := y) hr).1]
  simp [bound, term]

end EquiSymbol.RetainedActions
