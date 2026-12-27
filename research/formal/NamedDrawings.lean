import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Data.Fintype.Option
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith

/-! Exact CTC decoding of a restricted set of caption lists. Words and frames
are stored in reverse order. No restriction is imposed on the path integral:
other outputs, even those with repeated labels, retain their mass. -/

noncomputable section
open Finset
namespace EquiSymbol.NamedDrawings
variable {A : Type} [DecidableEq A]
abbrev State (A : Type) := List A × Bool

def step (s : State A) : Option A → State A
  | none => (s.1, true)
  | some a => if s.2 = false ∧ s.1.head? = some a then s else (a :: s.1, false)

theorem preimage (s : State A) (a x : A) (xs : List A) (fresh : xs.head? ≠ some x) :
    step s (some a) = (x :: xs, false) ↔
      a = x ∧ (s = (x :: xs, false) ∨ s.1 = xs) := by
  simp only [step]
  split
  · rename_i r
    constructor
    · intro eq
      subst s
      have e : x = a := by simpa using r.2
      exact ⟨e.symm, Or.inl rfl⟩
    · rintro ⟨rfl,h | h⟩
      · exact h
      · exact False.elim (fresh (h ▸ r.2))
  · rename_i r
    constructor
    · intro e
      have h : a = x ∧ s.1 = xs := by simpa using e
      exact ⟨h.1, Or.inr h.2⟩
    · rintro ⟨rfl,h | h⟩
      · subst s
        exact False.elim (r ⟨rfl,rfl⟩)
      · rw [h]

variable [Fintype A]
abbrev Frame (A : Type) := Option A → ℝ

def law : List (Frame A) → (State A → ℝ) → ℝ
  | [], f => f ([],true)
  | w :: t, f => ∑ a, w a * law t (fun s => f (step s a))

def valid (ws : List (Frame A)) : Prop :=
  ∀ w ∈ ws, (∀ x, 0 ≤ w x) ∧ ∑ a, w a = 1

def mass (ws : List (Frame A)) (xs : List A) :=
  law ws (fun s => if s.1 = xs then 1 else 0)

def atEnd (ws : List (Frame A)) (xs : List A) (b : Bool) :=
  law ws (fun s => if s = (xs,b) then 1 else 0)

theorem zero (ws : List (Frame A)) : law ws (fun _ => 0) = 0 := by
  induction ws with
  | nil => rfl
  | cons w ws ih => simp [law,ih]

theorem linear (ws : List (Frame A)) (f g : State A → ℝ) :
    law ws (fun s => f s + g s) = law ws f + law ws g := by
  induction ws generalizing f g with
  | nil => rfl
  | cons w ws ih =>
    simp only [law, ← sum_add_distrib]
    refine sum_congr rfl fun i _ => ?_
    rw [ih (fun s => f (step s i)) (fun s => g (step s i)), mul_add]

theorem monotone (ws : List (Frame A)) (h : valid ws) (f g : State A → ℝ)
    (le : ∀ s, f s ≤ g s) : law ws f ≤ law ws g := by
  induction ws generalizing f g with
  | nil => exact le _
  | cons w ws ih =>
    unfold law
    refine sum_le_sum fun a _ => mul_le_mul_of_nonneg_left ?_ ((h w (by simp)).1 a)
    exact ih (fun u hu => h u (List.mem_cons_of_mem _ hu)) _ _ (fun s => le (step s a))

theorem unitMass (ws : List (Frame A)) (h : valid ws) : law ws (fun _ => 1) = 1 := by
  induction ws with
  | nil => rfl
  | cons w ws ih =>
    have r := ih (fun u hu => h u (List.mem_cons_of_mem _ hu))
    simpa only [law,r,mul_one] using (h w (by simp)).2

theorem components (ws : List (Frame A)) (xs : List A) :
    mass ws xs = atEnd ws xs true + atEnd ws xs false := by
  unfold mass atEnd
  rw [← linear]
  congr 1
  funext s
  rcases s with ⟨ys, b⟩
  cases b <;> simp

theorem blank (w : Frame A) (ws : List (Frame A)) (xs : List A) :
    atEnd (w :: ws) xs true = w none * mass ws xs := by
  unfold atEnd
  rw [law, sum_eq_single none]
  · simp [mass,step]
  · rintro (_ | a) _ ne
    · exact False.elim (ne rfl)
    · have hm : ∀ s : State A, step s (some a) ≠ (xs,true) := by
        intro s
        simp only [step]
        split
        · rename_i p
          intro e
          subst s
          simp at p
        · simp
      simp [hm,zero]
  · simp

theorem ink (w : Frame A) (ws : List (Frame A)) (x : A) (xs : List A)
    (fresh : xs.head? ≠ some x) :
    atEnd (w::ws) (x::xs) false =
       w (some x) * (atEnd ws (x::xs) false + mass ws xs) := by
  unfold atEnd mass
  rw [law, sum_eq_single (some x)]
  · rw [← linear]
    congr 2
    funext s
    simp only [preimage s x x xs fresh]
    by_cases e : s = (x::xs,false)
    · subst s
      have h : x::xs ≠ xs := by simp
      simp [h]
    · simp [e]
  · rintro (_ | a) _ ne
    · simp [step,zero]
    · have z : a ≠ x := fun e => ne (congrArg some e)
      simp [fun s => preimage s a x xs fresh, z,zero]
  · simp

theorem strictMode (ws : List (Frame A)) (h : valid ws) (xs : List A)
    (cert : 1 / 2 < mass ws xs) (ys : List A) (ne : ys ≠ xs) :
    mass ws ys < mass ws xs := by
  have r : mass ws xs + mass ws ys ≤ 1 := by
    unfold mass
    rw [← linear]
    refine le_trans (monotone ws h _ (fun _ => 1) ?_) (le_of_eq (unitMass ws h))
    intro s
    by_cases a : s.1 = ys
    · simp [a,ne]
    · simp [a]
      split <;> simp
  linarith

theorem emptyInk (w : Frame A) (ws : List (Frame A)) :
    atEnd (w::ws) [] false = 0 := by
  unfold atEnd
  rw [law]
  refine sum_eq_zero fun a _ => ?_
  have miss : ∀ s : State A, step s a ≠ ([],false) := by
    intro s
    cases a with
    | none => simp [step]
    | some x =>
      simp only [step]
      split
      · rename_i e
        intro eq
        subst s
        simp at e
      · simp
  simp [miss,zero]

theorem emptyStart : atEnd ([] : List (Frame A)) [] true = 1 := by simp [atEnd,law]

theorem otherStart (s : List A) (b : Bool) (h : (s,b) ≠ ([],true)) :
    atEnd ([] : List (Frame A)) s b = 0 := by
  unfold atEnd
  rw [law, if_neg (Ne.symm h)]

omit [DecidableEq A] [Fintype A] in
/-- A change of row addresses that moves the payload with its caption
does not change a quotation. The hypothesis is required only at the
requested positions. The two address spaces may even be different. -/
theorem copied {R S P : Type} (q : List A)
    (left : A → R) (right : A → S) (pic : R → P) (pic' : S → P)
    (couple : ∀ a ∈ q, pic (left a) = pic' (right a)) :
    (q.map left).map pic = (q.map right).map pic' := by
  rw [List.map_map, List.map_map]
  exact List.map_congr_left couple

end EquiSymbol.NamedDrawings
