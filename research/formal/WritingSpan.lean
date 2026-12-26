import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! Predicting how a reply will occupy its display. A normal-equation
certificate for the squared-error fit, a sharp bound for two requests,
and the paired obstruction for an adaptive writer on the same page. -/

namespace EquiSymbol.WritingSpan
noncomputable section

variable {I J : Type*}

def energy (s : Finset I) (u : I → ℝ) := ∑ i ∈ s, (u i)^2
def inner (s : Finset I) (u v : I → ℝ) := ∑ i ∈ s, u i * v i

theorem expansion (s : Finset I) (u v : I → ℝ) :
    energy s (fun i => u i + v i) = energy s u + energy s v + 2 * inner s u v := by
  unfold energy inner
  rw [Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intros
  ring

/-- e is the residual at the proposed fit. d is a change in coefficients.
The free intercept contributes to the change in predictions, h, but has
no separate penalty. The hypothesis is the normal equation tested in
this direction. No assumption of independent features is needed. -/
theorem ridge_gap (s : Finset I) (t : Finset J) (e h : I → ℝ) (w d : J → ℝ)
    (normal : inner s e h + inner t w d = 0) :
    energy s (fun i => e i + h i) + energy t (fun j => w j + d j) -
      (energy s e + energy t w) = energy s h + energy t d := by
  rw [expansion, expansion]
  linarith

/-- With a numerically inexact fit, no alternative can improve it by
more than the squared normal residual (after centering the data). -/
theorem certified_fit (s : Finset I) (t : Finset J) (e h : I → ℝ) (w d r : J → ℝ)
    (stationarity : inner s e h + inner t w d = inner t d r) :
    energy s e + energy t w ≤
      energy s (fun i => e i + h i) + energy t (fun j => w j + d j) + energy t r := by
  have a : 0 ≤ energy s h := Finset.sum_nonneg fun _ _ => sq_nonneg _
  have b : 0 ≤ energy t (fun j => d j + r j) :=
    Finset.sum_nonneg fun _ _ => sq_nonneg _
  rw [expansion] at b
  rw [expansion, expansion]
  linarith

def step (x : ℝ) : Bool := if (1:ℝ)/2 < x then true else false
def target (y : Bool) : ℝ := if y then 1 else 0

theorem half_error {x : ℝ} {y : Bool} (h : step x ≠ y) :
    1 ≤ 4 * (x - target y)^2 := by
  cases y
  · simp [step] at h
    simp only [target, Bool.false_eq_true, ↓reduceIte]
    rw [← one_div] at h
    nlinarith [sq_nonneg (x - 1/2)]
  · simp [step] at h
    simp only [target, ↓reduceIte]
    rw [← one_div] at h
    nlinarith [sq_nonneg (x - 1/2)]

/-- Both answers must be correct. If the oracle route is right for the
pair and the learned pair is wrong, the same fourfold constant works.
There is no independence requirement on the two questions. -/
theorem paired_bound (ok : Bool → Bool → Prop) (x z : ℝ) (y w : Bool)
    (good : ok y w) (miss : ¬ ok (step x) (step z)) :
    1 ≤ 4 * ((x - target y)^2 + (z - target w)^2) := by
  by_cases h : step x = y
  · have k : step z ≠ w := fun eq => miss (by rw [h, eq]; exact good)
    linarith [half_error k, sq_nonneg (x - target y)]
  · linarith [half_error h, sq_nonneg (z - target w)]

theorem four_is_sharp (a : ℝ)
    (bound : ∀ (x z : ℝ), (step x ≠ true ∨ step z ≠ false) →
      1 ≤ a * ((x - target true)^2 + (z - target false)^2)) : 4 ≤ a := by
  have h := bound (1/2) 0 (Or.inl (by simp [step]))
  simp [target] at h
  rw [← one_div] at h
  linarith

/-- A question can require the rotation, require the original, accept
both, or be unsolvable. The default wins a tie. -/
structure Item where
  score : ℝ
  plain : Bool
  turned : Bool

def correct (i : Item) (t : ℝ) : Prop :=
  (if t < i.score then i.turned else i.plain) = true

theorem stable (i : Item) (t u : ℝ)
    (h : |t-u| < |i.score-t|) : correct i u ↔ correct i t := by
  obtain ⟨p,q⟩ := abs_lt.mp h
  by_cases b : t < i.score
  · rw [abs_of_pos (sub_pos.mpr b)] at q
    rw [abs_of_pos (sub_pos.mpr b)] at p
    simp [correct, b, show u < i.score by linarith]
  · rw [abs_of_nonpos (by linarith : i.score - t ≤ 0)] at q
    simp [correct, b, show ¬ u < i.score by linarith]

/-- When the two questions require opposite readers there is an exact
half-open interval of thresholds. A tie can save only the plain branch. -/
theorem opposite (a b : Item) (pa : a.plain = false) (ta : a.turned = true)
    (pb : b.plain = true) (tb : b.turned = false) (t : ℝ) :
    (correct a t ∧ correct b t) ↔ b.score ≤ t ∧ t < a.score := by
  simp [correct, pa, ta, pb, tb, and_comm]

theorem feasible (a b : Item) (pa : a.plain = false) (ta : a.turned = true)
    (pb : b.plain = true) (tb : b.turned = false) :
    (∃ t, correct a t ∧ correct b t) ↔ b.score < a.score := by
  constructor
  · rintro ⟨t,h⟩
    obtain ⟨u,v⟩ := (opposite a b pa ta pb tb t).mp h
    exact lt_of_le_of_lt u v
  · intro h
    exact ⟨b.score,(opposite a b pa ta pb tb _).mpr ⟨le_rfl,h⟩⟩

def margin (p q t : ℝ) := min (p - t) (t - q)

theorem best (p q t : ℝ) : margin p q t ≤ (p-q)/2 := by
  have a : margin p q t ≤ p-t := min_le_left _ _
  have b : margin p q t ≤ t-q := min_le_right _ _
  linarith

theorem midpoint (p q : ℝ) : margin p q ((p+q)/2) = (p-q)/2 := by
  unfold margin
  rw [show p - (p+q)/2 = (p-q)/2 by ring, show (p+q)/2 - q = (p-q)/2 by ring, min_self]

end
end EquiSymbol.WritingSpan
