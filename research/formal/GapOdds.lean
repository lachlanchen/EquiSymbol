import Mathlib.Data.Real.Basic
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity

/-!
One invisible site in an observed line. A particular correction competes
with preserving the whole line. When a subject is deliberately inserted,
we want a location, summing away the original identity at every position.
-/

noncomputable section
namespace EquiSymbol.GapOdds
open Finset

variable {A S B : Type*}

/-- A contextual score supplied only the two open halves of a line.
The functions can include encoders of any depth. -/
def gap (x : ℕ → A) (i : ℕ)
    (left : (Fin i → A) → S) (right : (ℕ → A) → S) (join : S → S → B) : B :=
  join (left fun j => x j.val) (right fun j => x (i + j + 1))

theorem no_self_read (x y : ℕ → A) (i : ℕ) (h : ∀ j, j ≠ i → x j = y j)
    (left : (Fin i → A) → S) (right : (ℕ → A) → S) (join : S → S → B) :
    gap x i left right join = gap y i left right join := by
  have hl : (fun j : Fin i => x j.val) = (fun j : Fin i => y j.val) := by
    funext j
    exact h _ (ne_of_lt j.isLt)
  have hr : (fun j : ℕ => x (i+j+1)) = (fun j : ℕ => y (i+j+1)) := by
    funext j
    exact h _ (by omega)
  unfold gap
  rw [hl, hr]

/-- r is the prior mass assigned to this position. c is the probability
of the received mark under this repair. u and v are the two conditionals. -/
def weight (r c u v : ℝ) : ℝ := r * c * u / v

/-- Bayes' numerator, using only two probabilities at the same gap. -/
theorem conditional_identity (r c p q z : ℝ) (hp : 0 < p) (hz : 0 < z) :
    p * weight r c (q/z) (p/z) = r * c * q := by
  unfold weight
  field_simp

/-- The same factor applies to a decision to keep the entire line. -/
theorem versus_unchanged (r c p q z t : ℝ) (hp : 0 < p) (hz : 0 < z) :
    t < weight r c (q/z) (p/z) ↔ t*p < r*c*q := by
  rw [← conditional_identity r c p q z hp hz, mul_comm t p]
  exact (mul_lt_mul_left hp).symm

theorem versus_another (r c s d p q z a b : ℝ)
    (hp : 0 < p) (hz : 0 < z) (hb : 0 < b) :
    weight r c (q/z) (p/z) < weight s d (a/b) (p/b) ↔ r*c*q < s*d*a := by
  rw [← conditional_identity r c p q z hp hz, ← conditional_identity s d p a b hp hb]
  exact (mul_lt_mul_left hp).symm

/-- A score ratio does not require computing either softmax normaliser. -/
theorem same_scale (r c u v z : ℝ) (hz : 0 < z) :
    weight r c (u/z) (v/z) = weight r c u v := by
  by_cases hv : v=0
  · simp [weight, hv]
  unfold weight
  field_simp

/-- Sum away the unobserved clean glyph. For an inserted subject the
observation channel is independent of that hidden glyph. -/
theorem insertion (s : Finset A) (q : A → ℝ) (r c v : ℝ)
    (h : ∑ a ∈ s, q a = 1) :
    (∑ a ∈ s, weight r c (q a) v) = r*c/v := by
  unfold weight
  rw [← sum_div, ← mul_sum, h, mul_one]

theorem uniform_rank {u v r c : ℝ} (hu : 0<u) (hv : 0<v) (hr : 0<r) (hc : 0<c) :
    r*c/u < r*c/v ↔ v < u := by
  rw [div_lt_div_iff hu hv]
  exact mul_lt_mul_left (mul_pos hr hc)

/-- Two alternatives at one site can each lose to the highest-weight
single edit but win upon marginalising over the unobserved letter. -/
theorem marginal_and_joint_differ :
    (3:ℝ)/10 < 4/10 ∧ 3/10 + (3:ℝ)/10 > 4/10 + 1/10 := by
  constructor <;> linarith

/-- Normalising a whole activity field is immaterial for ranking. -/
theorem normalise (s : Finset A) (w : A → ℝ) (h : 0 < ∑ k ∈ s, w k) :
    ∑ k ∈ s, (w k / ∑ j ∈ s, w j) = 1 := by
  rw [← sum_div, div_self h.ne']

/-- Uniform relative errors on clean and observed probabilities yield
a two-factor loss on each side, even with a zero channel coefficient. -/
theorem stable_bound {a u v U V k : ℝ}
    (ha : 0 ≤ a) (hu : 0 ≤ u) (hv : 0 < v) (hV : 0 < V)
    (hk : 0 < k) (hn : U ≤ k*u) (hd : v ≤ k*V) :
    a*U/V ≤ k^2 * (a*u/v) := by
  rw [← mul_div_assoc, div_le_div_iff hV hv]
  have h1 := mul_le_mul_of_nonneg_left hn ha
  calc
    _ ≤ a * (k*u) * v := mul_le_mul_of_nonneg_right h1 hv.le
    _ ≤ a * (k*u) * (k*V) := mul_le_mul_of_nonneg_left hd (by positivity)
    _ = _ := by ring

/-- Comparing all competitors with a strict margin survives the two-sided error. -/
theorem robust_winner {w W : A → ℝ} {k : ℝ} (hk : 0 < k)
    (hi : ∀ i, W i ≤ k^2 * w i) (lo : ∀ i, w i ≤ k^2 * W i)
    (i : A) (gapBound : ∀ j, j ≠ i → k^4 * w j < w i) :
    ∀ j, j ≠ i → W j < W i := by
  intro j ne
  apply (mul_lt_mul_left (pow_pos hk 2)).mp
  calc
    _ ≤ k^2 * (k^2 * w j) := mul_le_mul_of_nonneg_left (hi j) (sq_nonneg k)
    _ = k^4 * w j := by ring
    _ < w i := gapBound j ne
    _ ≤ _ := lo i

/-- No normalised posterior mass is lost when the hidden glyph is forgotten. -/
theorem marginal_total (positions : Finset S) (letters : Finset A)
    (w : S → A → ℝ) (keep : ℝ)
    (h : 0 < keep + ∑ i ∈ positions, ∑ y ∈ letters, w i y) :
    let z := keep + ∑ i ∈ positions, ∑ y ∈ letters, w i y
    keep/z + ∑ i ∈ positions, ∑ y ∈ letters, w i y/z = 1 := by
  dsimp only
  simp_rw [← sum_div]
  rw [← add_div, div_self h.ne']

end EquiSymbol.GapOdds
