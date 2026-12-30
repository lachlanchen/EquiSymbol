import Mathlib.Data.List.Basic
import Mathlib.Data.Finset.Card
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith

/-!
The camera emits on changes into non-blank addresses. Under independent
frame envelopes, exact robust transcription can be checked by changing
at most two adjacent frames of the reference path at a time.
-/

namespace EquiSymbol.LineStability

variable {A : Type} [DecidableEq A]

structure Frame (A : Type) where
  best : A
  allow : A → Prop
  keep : allow best

def mark (b p x : A) : List A :=
  if x = b ∨ x = p then [] else [x]

def read (b p : A) : List A → List A
  | [] => []
  | x :: xs => mark b p x ++ read b x xs

def base (rows : List (Frame A)) : List A := rows.map Frame.best

def legal : List (Frame A) → List A → Prop
  | [], [] => True
  | r :: rs, x :: xs => r.allow x ∧ legal rs xs
  | _, _ => False

def first : List (Frame A) → List A → Prop
  | [], [] => True
  | r :: rs, x :: xs => r.allow x ∧ xs = base rs
  | _, _ => False

/-- The window may be empty, have one edit, or touch two adjacent frames. -/
def window : List (Frame A) → List A → Prop
  | [], [] => True
  | r :: rs, x :: xs =>
    (x = r.best ∧ window rs xs) ∨ (r.allow x ∧ first rs xs)
  | _, _ => False

omit [DecidableEq A] in
theorem base_ok (rs : List (Frame A)) : legal rs (base rs) := by
  induction rs with
  | nil => trivial
  | cons r rs ih => exact ⟨r.keep, ih⟩

omit [DecidableEq A] in
theorem first_ok {rs : List (Frame A)} {ys : List A}
    (h : first rs ys) : legal rs ys := by
  cases rs with
  | nil => cases ys <;> simp_all [first,legal]
  | cons r rs =>
    cases ys with
    | nil => exact False.elim h
    | cons y ys =>
      rw [first] at h
      exact ⟨h.1, h.2.symm ▸ base_ok rs⟩

omit [DecidableEq A] in
theorem window_ok {rs : List (Frame A)} {ys : List A}
    (h : window rs ys) : legal rs ys := by
  induction rs generalizing ys with
  | nil => cases ys <;> simp_all [window,legal]
  | cons r rs ih =>
    cases ys with
    | nil => exact False.elim h
    | cons x xs =>
      rw [window] at h
      rcases h with ⟨rfl,h⟩|⟨hx,h⟩
      · exact ⟨r.keep, ih h⟩
      · exact ⟨hx, first_ok h⟩

/-- A change to the preceding state can affect only the next emission. -/
theorem splice (b p a x : A) (rs : List (Frame A)) (ys : List A)
    (ok : legal rs ys)
    (near : ∀ zs, first rs zs → read b p (x :: zs) = read b p (a :: zs)) :
    read b p (x :: ys) = read b p (a :: ys) := by
  cases rs with
  | nil =>
    cases ys with
    | nil => exact near [] (by trivial)
    | cons y ys => exact False.elim ok
  | cons r rs =>
    cases ys with
    | nil => exact False.elim ok
    | cons y ys =>
      rw [legal] at ok
      have e := near (y :: base rs) ⟨ok.1,rfl⟩
      simp only [read, ← List.append_assoc] at e ⊢
      exact congrArg (· ++ read b y ys) (List.append_cancel_right e)

theorem all_iff_windows (b p : A) (rs : List (Frame A)) :
    (∀ ys, legal rs ys → read b p ys = read b p (base rs)) ↔
    (∀ ys, window rs ys → read b p ys = read b p (base rs)) := by
  constructor
  · exact fun h ys ok => h ys (window_ok ok)
  induction rs generalizing p with
  | nil =>
    intro _ ys ok
    cases ys <;> simp_all [legal, base]
  | cons r rs ih =>
    intro h ys ok
    cases ys with
    | nil => exact False.elim ok
    | cons x xs =>
      rw [legal] at ok
      have bridge : read b p (x :: xs) = read b p (r.best :: xs) := by
        apply splice b p r.best x rs xs ok.2
        intro zs hz
        exact (h (x :: zs) (Or.inr ⟨ok.1,hz⟩)).trans
          (h (r.best :: zs) (Or.inr ⟨r.keep,hz⟩)).symm
      rw [bridge]
      change mark b p r.best ++ read b r.best xs =
        mark b p r.best ++ read b r.best (base rs)
      apply congrArg (mark b p r.best ++ ·)
      apply ih r.best _ xs ok.2
      intro zs hz
      have e := h (r.best :: zs) (Or.inl ⟨rfl,hz⟩)
      exact List.append_cancel_left
        (show mark b p r.best ++ read b r.best zs =
          mark b p r.best ++ read b r.best (base rs) from e)

theorem witness (b p : A) (rs : List (Frame A))
    (xs : List A) (ok : legal rs xs) (changed : read b p xs ≠ read b p (base rs)) :
    ∃ ys, window rs ys ∧ read b p ys ≠ read b p (base rs) := by
  by_contra h
  apply changed
  apply (all_iff_windows b p rs).mpr _ xs ok
  exact fun ys hy => Classical.byContradiction fun e => h ⟨ys,hy,e⟩

theorem mark_mem {b p a x : A} (h : x ∈ mark b p a) : x = a := by
  unfold mark at h
  split at h <;> simp_all

/-- A foreign alternative between two fixed neighbors always changes the string. -/
theorem foreign (b p a d x : A)
    (fresh : x ∉ ({b,p,a,d} : Finset A)) :
    mark b p x ++ mark b x d ≠ mark b p a ++ mark b a d := by
  simp at fresh
  intro eq
  have hx : x ∈ mark b p x ++ mark b x d := by
    simp [mark,fresh.1,fresh.2.1]
  rw [eq] at hx
  rcases List.mem_append.mp hx with h|h
  · exact fresh.2.2.1 (mark_mem h)
  · exact fresh.2.2.2 (mark_mem h)

/-- Keeping five eligible choices forces a witness even if other choices were omitted. -/
theorem five (b p a d : A) (kept : Finset A) (enough : 5 ≤ kept.card) :
    ∃ x ∈ kept, mark b p x ++ mark b x d ≠ mark b p a ++ mark b a d := by
  have small : ({b,p,a,d} : Finset A).card ≤ 4 := by
    have u := Finset.card_insert_le b ({p,a,d} : Finset A)
    have v := Finset.card_insert_le p ({a,d} : Finset A)
    have w := Finset.card_insert_le a ({d} : Finset A)
    rw [Finset.card_singleton] at w
    exact u.trans (Nat.succ_le_succ (v.trans (Nat.succ_le_succ w)))
  by_contra h
  have sub : kept ⊆ ({b,p,a,d} : Finset A) := by
    intro x hx
    by_contra outside
    exact h ⟨x,hx,foreign b p a d x outside⟩
  exact (by decide : ¬ (5 ≤ 4)) (enough.trans ((Finset.card_le_card sub).trans small))

/-- Independent coordinate changes by at most r cannot close a gap larger than 2r. -/
theorem two_sided {a x a' x' r : ℝ}
    (down : a-r ≤ a') (up : x' ≤ x+r) (choose : a' ≤ x') :
    a-x ≤ 2*r := by linarith

theorem reverse_gap {a x r : ℝ} (h : a-x < 2*r) : a-r < x+r := by linarith

end EquiSymbol.LineStability
