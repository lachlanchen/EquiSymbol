import Mathlib.Data.Real.Basic
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
Which part of a picture responds when the subject changes? Which changes of
the book can replace a returned illustration? The first question is spatial,
the second concerns an entire reply including its address and stop.
-/
namespace EquiSymbol.VisibleSubject

open Finset

variable {I X Y A : Type}

/-- A pair of independent redraws of one role, at a fixed pixel. -/
theorem replica_variance (s : Finset I) (w f : I → ℝ)
    (hw : ∑ i ∈ s, w i = 1) :
    (∑ i ∈ s, ∑ j ∈ s, w i * w j * (f i - f j)^2) =
      2 * ((∑ i ∈ s, w i * (f i)^2) - (∑ i ∈ s, w i * f i)^2) := by
  have aux (i : I) :
      (∑ j ∈ s, w i * w j * (f i - f j)^2) =
        w i * (f i)^2 - (2 * (∑ j ∈ s, w j * f j)) * (w i * f i)
          + (∑ j ∈ s, w j * f j^2) * w i := by
    conv_rhs => lhs; lhs; rw [← mul_one (w i * (f i)^2), ← hw]
    rw [mul_sum, mul_sum, sum_mul, sum_mul, ← sum_sub_distrib, ← sum_add_distrib]
    apply sum_congr rfl
    intro j _
    ring
  rw [sum_congr rfl (fun i _ => aux i), sum_add_distrib, sum_sub_distrib,
    ← mul_sum, ← mul_sum, hw]
  ring

def diff (a b : I → ℝ) (i : I) : ℝ := (a i - b i)^2

theorem common_light (a b c : I → ℝ) (v : ℝ) (i : I) :
    diff (fun j => v * a j + c j) (fun j => v * b j + c j) i =
      v^2 * diff a b i := by
  unfold diff
  ring

theorem unchanged (a b : I → ℝ) (i : I) :
    diff a b i = 0 ↔ a i = b i := by
  simp [diff, sub_eq_zero]

noncomputable def centre (s : Finset I) (p x : I → ℝ) : ℝ :=
  (∑ i ∈ s, p i * x i) / ∑ i ∈ s, p i

/-- Compute along either axis. A common additive illumination field disappears.
    The input intensities are those after any shared acquisition process. -/
theorem same_centre (s : Finset I) (a b c x : I → ℝ) {v : ℝ} (hv : v ≠ 0) :
    centre s (diff (fun j => v * a j + c j) (fun j => v * b j + c j)) x =
    centre s (diff a b) x := by
  unfold centre
  simp only [common_light, mul_assoc, ← mul_sum]
  exact mul_div_mul_left _ _ (pow_ne_zero 2 hv)

/-- Centre is the least-squares point representing the changed ink.
    This statement concerns the training target, not the network's loss. -/
theorem centre_excess (s : Finset I) (p x : I → ℝ) (z : ℝ)
    (hp : 0 < ∑ i ∈ s, p i) :
    (∑ i ∈ s, p i * (x i - z)^2) =
    (∑ i ∈ s, p i * (x i - centre s p x)^2) +
      (∑ i ∈ s, p i) * (z - centre s p x)^2 := by
  have eq : (∑ i ∈ s, p i * x i) = (∑ i ∈ s, p i) * centre s p x := by
    unfold centre
    rw [mul_div_cancel₀ _ hp.ne']
  let c := centre s p x
  have d (i : I) : p i * (x i - z)^2 = p i * (x i - c)^2 +
      p i * (z - c)^2 + (p i * x i - p i * c) * (2 * (c - z)) := by ring
  rw [sum_congr rfl (fun i _ => d i), sum_add_distrib, sum_add_distrib,
    ← sum_mul, ← sum_mul, sum_sub_distrib, ← sum_mul, eq]
  change _ + (_ * c - _ * c) * _ = _
  rw [sub_self, zero_mul, add_zero]

/-- A two-sided certificate for the displacement of a target. Assign radius
    r to true ink, radius d to corruption. The budget b can be supplied
    by the residual mass of the corrupted pixels times (d-r). -/
theorem centre_bound (s : Finset I) (p x excess : I → ℝ) (u r : ℝ)
    (hp : 0 < ∑ i ∈ s, p i)
    (h : ∀ i ∈ s, |p i * (x i - u)| ≤ p i * r + excess i) :
    |centre s p x - u| ≤ r + (∑ i ∈ s, excess i) / ∑ i ∈ s, p i := by
  have aux := (abs_sum_le_sum_abs (fun i => p i * (x i - u)) s).trans (sum_le_sum h)
  simp only [mul_sub, sum_sub_distrib, sum_add_distrib, ← sum_mul] at aux
  unfold centre
  rw [div_sub' _ _ _ hp.ne', abs_div, abs_of_pos hp, div_le_iff₀ hp,
      add_mul, div_mul_cancel₀ _ hp.ne', mul_comm r]
  exact aux

/-- A proposal is already an addressed stream. An edition only restricts it.
    It may never relabel, replace or regenerate its payload. -/
def release (allowed : X → Bool) (record : Option (X × A)) : Option (X × A) :=
  record.filter (fun item => allowed item.1)

theorem visible_iff (allowed : X → Bool) (record : Option (X × A)) (x : X) (a : A) :
    release allowed record = some (x,a) ↔ record = some (x,a) ∧ allowed x = true := by
  cases record with
  | none => simp [release]
  | some v =>
    rcases v with ⟨y,b⟩
    by_cases h : allowed y = true
    · simp [release, Option.filter, h]
      rintro rfl _
      exact h
    · simp [release, Option.filter, h]
      rintro rfl _
      simpa using h

theorem nested (s t : X → Bool) (r : Option (X × A)) :
    release s (release t r) = release (fun x => s x && t x) r := by
  cases r with
  | none => rfl
  | some v =>
    cases h : s v.1 <;> cases k : t v.1 <;> simp [release,Option.filter,h,k]

/-- The law for all restrictions characterises decision before consultation. -/
theorem separation (f : (X → Bool) → Option (X × A)) :
    (∀ s t, f (fun x => s x && t x) = release s (f t)) ↔
    ∃ r, ∀ s, f s = release s r := by
  constructor
  · intro h
    refine ⟨f (fun _ => true), fun s => ?_⟩
    simpa using h s (fun _ => true)
  · rintro ⟨r,g⟩ s t
    rw [g,g,nested]

theorem no_substitution (s : X → Bool) (r : Option (X × A))
    {x y : X} {a b : A} (h : release s r = some (x,a)) (k : r = some (y,b)) :
    x = y ∧ a = b := by
  have z := (visible_iff _ _ _ _).mp h
  exact Prod.mk.inj (Option.some.inj (z.1.symm.trans k))

/-- Every emission under a missing entry is also a reading error. -/
theorem missing_must_be_wrong (s : X → Bool) (r : Option (X × A)) (y : X)
    (absent : s y = false) {x : X} {a : A} (k : release s r = some (x,a)) :
    x ≠ y := by
  intro g
  subst x
  have eq := ((visible_iff _ _ _ _).mp k).2
  rw [absent] at eq
  contradiction

end EquiSymbol.VisibleSubject
