import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-!
One site per column, with a possible vacancy. A real site cannot carry two
roles. A role can use at most one site. A weight is measured relative to
leaving its role vacant. No observation transcribed from a site is a key.
-/
noncomputable section
namespace EquiSymbol.AmountReader
open Finset

variable {R : Type} [DecidableEq R]
abbrev Site (R : Type) := R → ℝ
abbrev History (R : Type) := List (Option R)

/-- All allocations for n distinct sites. -/
def paths : ℕ → Finset R → Finset (History R)
  | 0, _ => {[]}
  | n+1, s =>
    (paths n s).image (List.cons none) ∪
      s.biUnion (fun r => (paths n (s.erase r)).image (List.cons (some r)))

/-- Check admissibility without any probabilities or book of strings. -/
def allowed : Finset R → History R → Prop
  | _, [] => True
  | s, none :: t => allowed s t
  | s, some r :: t => r ∈ s ∧ allowed (s.erase r) t

theorem admissible (s : Finset R) (n : ℕ) (h : History R) :
    h ∈ paths n s ↔ h.length = n ∧ allowed s h := by
  induction n generalizing s h with
  | zero =>
    cases h <;> simp [paths, allowed]
  | succ n ih =>
    cases h with
    | nil => simp [paths]
    | cons head tail =>
      cases head with
      | none => simp [paths, ih, allowed]
      | some r => simp [paths, ih, allowed, and_assoc, and_left_comm, and_comm]

theorem consumed (s : Finset R) (h : History R) (a : allowed s h)
    (r : R) (m : some r ∈ h) : r ∈ s := by
  induction h generalizing s with
  | nil => simp at m
  | cons k h ih =>
    cases k with
    | none => exact ih s a (by simpa using m)
    | some i =>
      rw [allowed] at a
      rcases List.mem_cons.mp m with e | ht
      · cases e
        exact a.1
      · exact mem_of_mem_erase (ih _ a.2 ht)

theorem once (s : Finset R) (r : R) (h : History R) (a : allowed s (some r :: h)) :
    some r ∉ h := by
  intro m
  exact not_mem_erase _ _ (consumed _ h a.2 r m)

/-- Full product for a proposed history. -/
def wt : List (Site R) → History R → ℝ
  | [], [] => 1
  | _ :: xs, none :: t => wt xs t
  | w :: xs, some r :: t => w r * wt xs t
  | _, _ => 0

/-- Each new layer reads only the preceding layer, indexed by subsets. -/
def mass : List (Site R) → Finset R → ℝ
  | [], _ => 1
  | w :: xs, s => mass xs s + ∑ r ∈ s, w r * mass xs (s.erase r)

lemma separate (n : ℕ) (s : Finset R) :
    Disjoint ((paths n s).image (List.cons none))
      (s.biUnion (fun r => (paths n (s.erase r)).image (List.cons (some r)))) := by
  apply disjoint_left.mpr
  intro x hx hy
  rcases mem_image.mp hx with ⟨h, _, rfl⟩
  simp at hy

theorem partition (xs : List (Site R)) (s : Finset R) :
    ∑ h ∈ paths xs.length s, wt xs h = mass xs s := by
  induction xs generalizing s with
  | nil => simp [paths, wt, mass]
  | cons w xs ih =>
    rw [List.length_cons, paths, sum_union (separate _ _)]
    rw [sum_image (by intro a _ b _ e; exact (List.cons.inj e).2)]
    rw [sum_biUnion]
    · simp only [wt, ih, mass]
      congr 1
      apply sum_congr rfl
      intro i _
      rw [sum_image (by intro a _ b _ e; exact (List.cons.inj e).2)]
      simp only [wt, ← mul_sum, ih]
    · intro r _ i _ ne
      apply disjoint_left.mpr
      intro h u v
      rcases mem_image.mp u with ⟨_, _, rfl⟩
      rcases mem_image.mp v with ⟨_, _, e⟩
      exact ne (Option.some.inj (List.cons.inj e).1.symm)

def Positive (xs : List (Site R)) : Prop := ∀ w ∈ xs, ∀ i, 0 ≤ w i

theorem vacant (xs : List (Site R)) (s : Finset R) (p : Positive xs) :
    1 ≤ mass xs s := by
  induction xs generalizing s with
  | nil => simp [mass]
  | cons w xs ih =>
    have q : Positive xs := fun v hv => p v (List.mem_cons_of_mem _ hv)
    rw [mass]
    apply le_add_of_le_of_nonneg (ih s q)
    apply sum_nonneg
    intro r _
    exact mul_nonneg (p w (by simp) _) (le_trans zero_le_one (ih _ q))

theorem normalized (xs : List (Site R)) (s : Finset R) (p : Positive xs) :
    ∑ h ∈ paths xs.length s, wt xs h / mass xs s = 1 := by
  rw [← sum_div, partition, div_self (ne_of_gt (lt_of_lt_of_le zero_lt_one (vacant xs s p)))]

/-- One term is the exact mass of *all* paths occupying the current site with i. -/
theorem occupied (xs : List (Site R)) (w : Site R) (s : Finset R) (i : R) :
    ∑ h ∈ (paths xs.length (s.erase i)).image (List.cons (some i)),
        wt (w :: xs) h / mass (w :: xs) s =
      w i * mass xs (s.erase i) / mass (w :: xs) s := by
  rw [← sum_div, sum_image (by intro a _ b _ e; exact (List.cons.inj e).2)]
  simp only [wt, ← mul_sum, partition]

theorem vacancy_update (xs : List (Site R)) (w : Site R) (s : Finset R)
    (i : R) (hi : i ∈ s) (d : ℝ) :
    mass ((fun r => if r = i then w r + d else w r) :: xs) s =
      mass (w :: xs) s + d * mass xs (s.erase i) := by
  rw [mass, mass]
  have key : ∀ r, (if r = i then w r + d else w r) * mass xs (s.erase r) =
        w r * mass xs (s.erase r) + if r = i then d * mass xs (s.erase i) else (0:ℝ) := by
    intro r
    by_cases eq : r = i
    · subst r; simp [add_mul]
    · simp [eq]
  simp only [key, sum_add_distrib]
  simp [hi, add_assoc]

/-- Renormalization improves the probability of every admitted path when a
positive mass would have gone to a collision. The weights have to be kept fixed. -/
theorem conditioning_gain {X : Type} [DecidableEq X] (a b : Finset X)
    (w : X → ℝ) (sub : a ⊆ b) (x : X) (hx : x ∈ a)
    (y : X) (hy : y ∈ b) (outside : y ∉ a)
    (nonneg : ∀ j ∈ b, 0 ≤ w j) (u : 0 < w x) (v : 0 < w y) :
    w x / ∑ j ∈ b, w j < w x / ∑ j ∈ a, w j := by
  have pos : 0 < ∑ j ∈ a, w j :=
    lt_of_lt_of_le u (single_le_sum (fun k h => nonneg k (sub h)) hx)
  have add : insert y a ⊆ b := insert_subset_iff.mpr ⟨hy, sub⟩
  have z := sum_le_sum_of_subset_of_nonneg add (fun k hk _ => nonneg k hk)
  rw [sum_insert outside] at z
  exact div_lt_div_of_pos_left u pos (by linarith)


/-- An attained optimum including vacancies. -/
def Optimum (xs : List (Site R)) (s : Finset R) (v : ℝ) : Prop :=
  (∃ h ∈ paths xs.length s, wt xs h = v) ∧
   ∀ h ∈ paths xs.length s, wt xs h ≤ v

theorem empty_optimum (s : Finset R) : Optimum [] s 1 := by
  simp [Optimum, paths, wt]

/-- The maximum recurrence used for decoding, allowing arbitrary tied choices. -/
theorem best_step (xs : List (Site R)) (w : Site R) (s : Finset R)
    (prev : Finset R → ℝ) (ih : ∀ a, Optimum xs a (prev a))
    (nonneg : ∀ i, 0 ≤ w i) (v : ℝ)
    (vacancy : prev s ≤ v)
    (occupied_le : ∀ i ∈ s, w i * prev (s.erase i) ≤ v)
    (chosen : prev s = v ∨ ∃ i ∈ s, w i * prev (s.erase i) = v) :
    Optimum (w :: xs) s v := by
  constructor
  · rcases chosen with hv | ⟨i, hi, h⟩
    · rcases (ih s).1 with ⟨p, hp, e⟩
      refine ⟨none :: p, ?_, ?_⟩
      · rw [List.length_cons, paths]
        exact mem_union_left _ (mem_image_of_mem _ hp)
      · rw [wt, e, hv]
    · rcases (ih (s.erase i)).1 with ⟨p, hp, e⟩
      refine ⟨some i :: p, ?_, ?_⟩
      · rw [List.length_cons, paths]
        exact mem_union_right _ (mem_biUnion.mpr ⟨i, hi, mem_image_of_mem _ hp⟩)
      · rw [wt, e, h]
  · intro u hu
    rw [List.length_cons, paths] at hu
    rcases mem_union.mp hu with ha | hb
    · rcases mem_image.mp ha with ⟨p, hp, rfl⟩
      rw [wt]
      exact ((ih s).2 p hp).trans vacancy
    · rcases mem_biUnion.mp hb with ⟨i, hi, hg⟩
      rcases mem_image.mp hg with ⟨p, hp, rfl⟩
      rw [wt]
      exact (mul_le_mul_of_nonneg_left ((ih _).2 p hp) (nonneg i)).trans
        (occupied_le i hi)

/-- A returned strip need not be unique. Marginalizing distinct source
occurrences can never reduce the probability sum below any one witness. -/
theorem visible_mass {X Y : Type} [DecidableEq Y] (rows : Finset X)
    (p : X → ℝ) (showInk : X → Y) (a : X) (ha : a ∈ rows)
    (hp : ∀ i ∈ rows, 0 ≤ p i) :
    p a ≤ ∑ i ∈ rows with showInk i = showInk a, p i := by
  exact single_le_sum (fun j h => hp j (mem_filter.mp h).1)
    (mem_filter.mpr ⟨ha, rfl⟩)

end EquiSymbol.AmountReader
