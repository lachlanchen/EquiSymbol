import Mathlib.Algebra.Order.Field.Basic
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! A whole-answer sensitivity certificate from one greedy trace. -/

namespace EquiSymbol.VisibleCopy
noncomputable section
variable {P A S : Type}

def pool [DecidableEq A] (locations : Finset P) (mark : P → A) (prob : P → ℝ) (x : A) :=
  ∑ i ∈ locations, if mark i = x then prob i else 0

theorem total [DecidableEq A] (L : Finset P) (U : Finset A) (m : P → A)
    (p : P → ℝ) (inside : ∀ i ∈ L, m i ∈ U) :
    (∑ x ∈ U, pool L m p x) = ∑ i ∈ L, p i := by
  unfold pool
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro i hi
  simp [inside i hi]

def blend (G C : A → ℝ) (a : ℝ) (x : A) := (1 - a) * G x + a * C x

theorem blend_total (G C : A → ℝ) (a : ℝ) (U : Finset A)
    (hg : ∑ x ∈ U, G x = 1) (hc : ∑ x ∈ U, C x = 1) :
    ∑ x ∈ U, blend G C a x = 1 := by
  unfold blend
  rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum, hg, hc]
  ring

/-- Moving t of the way from the stored mixture F to generation G. -/
theorem scale_gate (G C : A → ℝ) (a t : ℝ) (x : A) :
    blend (blend G C a) G t x = blend G C ((1-t)*a) x := by
  unfold blend
  ring

/-- With no better endpoint competitor the sentinel is 1. -/
def radius (d e : ℝ) := if 0 < e then d / (d+e) else 1

theorem inside (d e t : ℝ) (hd : 0 ≤ d) (ht : 0 ≤ t)
    (before : t < radius d e) :
    0 < (1-t)*d - t*e ∨ (d = 0 ∧ (1-t)*d - t*e = 0) := by
  unfold radius at before
  split at before
  next he =>
    left
    have hs := (lt_div_iff (by linarith : 0 < d+e)).mp before
    linarith
  next he =>
    have h1 := mul_nonneg (sub_nonneg.mpr before.le) hd
    have h2 := mul_nonpos_of_nonneg_of_nonpos ht (le_of_not_gt he)
    rcases lt_or_eq_of_le (sub_nonneg.mpr (le_trans h2 h1)) with h | h
    · exact Or.inl h
    right
    refine ⟨?_, h.symm⟩
    by_contra ne
    have hp := mul_pos (sub_pos.mpr before) (lt_of_le_of_ne hd (Ne.symm ne))
    linarith

theorem outside (d e t : ℝ) (hd : 0 ≤ d) (ht : t ≤ 1)
    (after : radius d e < t) : (1-t)*d - t*e < 0 := by
  unfold radius at after
  split at after
  next he =>
    have hs := (div_lt_iff (by linarith : 0 < d+e)).mp after
    linarith
  next => linarith

variable [LinearOrder A]

def wins (F : A → ℝ) (x : A) :=
  ∀ y, F y < F x ∨ (F y = F x ∧ x ≤ y)

theorem unique (F : A → ℝ) (x y : A) (hx : wins F x) (hy : wins F y) :
    x = y := by
  rcases hx y with h | h <;> rcases hy x with k | k
  · exact False.elim (lt_asymm h k)
  · exact False.elim ((ne_of_lt h) k.1.symm)
  · exact False.elim ((ne_of_lt k) h.1.symm)
  · exact le_antisymm h.2 k.2

def crossing (F G : A → ℝ) (x y : A) := radius (F x - F y) (G y - G x)

theorem keep (F G : A → ℝ) (x : A) (t : ℝ) (ht : 0 ≤ t) (h : wins F x)
    (small : ∀ y, t < crossing F G x y) : wins (blend F G t) x := by
  intro y
  have ok : 0 ≤ F x - F y := by
    rcases h y with h1 | h1
    · exact sub_nonneg.mpr h1.le
    · exact sub_nonneg.mpr h1.1.le
  rcases inside _ _ _ ok ht (small y) with hp | ⟨he,hp⟩
  · left
    unfold blend
    linarith
  right
  constructor
  · unfold blend
    linarith
  · exact ((h y).resolve_left (by linarith)).2

theorem lose (F G : A → ℝ) (x y : A) (t : ℝ) (ht : t ≤ 1) (h : wins F x)
    (large : crossing F G x y < t) : ¬ wins (blend F G t) x := by
  have ok : 0 ≤ F x - F y := by
    rcases h y with h1 | h1
    · exact sub_nonneg.mpr h1.le
    · exact sub_nonneg.mpr h1.1.le
  have bad := outside _ _ _ ok ht large
  intro hw
  specialize hw y
  unfold blend at hw
  rcases hw with hp | hp
  · linarith
  · linarith [hp.1]

/-- A recorded decision can be a stop. The observed list ends at it or
    at a resource boundary. All rivals are evaluated on its own prefix. -/
def follows (push : S → A → S) (judge : S → A → Prop) : S → List A → Prop
  | _, [] => True
  | s, x :: xs => judge s x ∧ follows push judge (push s x) xs

variable (push : S → A → S) (F G : S → A → ℝ)

def trace (score : S → A → ℝ) := follows push (fun s => wins (score s))

theorem preserve_answer (t : ℝ) (ht : 0 ≤ t) (s : S) (xs : List A)
    (issued : trace push F s xs)
    (cert : follows push (fun u x => ∀ y, t < crossing (F u) (G u) x y) s xs) :
    trace push (fun u => blend (F u) (G u) t) s xs := by
  induction xs generalizing s with
  | nil => trivial
  | cons x xs ih =>
    change _ ∧ _ at issued cert ⊢
    exact ⟨keep (F s) (G s) x t ht issued.1 cert.1, ih (push s x) issued.2 cert.2⟩

theorem exit_answer (t : ℝ) (ht : t ≤ 1) (s : S) (xs : List A)
    (issued : trace push F s xs)
    (witness : ¬ follows push (fun u x => ∀ y, t ≤ crossing (F u) (G u) x y) s xs) :
    ¬ trace push (fun u => blend (F u) (G u) t) s xs := by
  intro repeated
  apply witness
  clear witness
  induction xs generalizing s with
  | nil => trivial
  | cons x xs ih =>
    change _ ∧ _ at issued repeated ⊢
    refine ⟨?_, ih (push s x) issued.2 repeated.2⟩
    intro y
    exact le_of_not_gt (fun h => lose (F s) (G s) x y t ht issued.1 h repeated.1)

end
end EquiSymbol.VisibleCopy
