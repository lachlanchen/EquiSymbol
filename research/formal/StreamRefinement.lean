import Std

/-!
Draft-preserving visual emission and robust single-cell output.
The score bounds below are integers on an arbitrary common dyadic grid.
Every finite binary32 logit has such a representation. Only eligible addresses
are indexed. A smaller index wins an equal score.
-/

namespace EquiSymbol.Refinement

variable {n : Nat} {Ink Control : Type}

inductive Step (Ink Control : Type) (n : Nat)
  | draw (stamp : Ink) (replacement : Option (Fin n))
  | lift (indices : List (Fin n))
  | marker (item : Control)

abbrev Plan (Ink Control : Type) (n : Nat) := List (Step Ink Control n)

def chooseCell (use : Bool) (page : Fin n → Ink) (g : Ink) (a : Option (Fin n)) :=
  if use then (a.map page).getD g else g

def cells (use : Bool) (page : Fin n → Ink) : Step Ink Control n → List Ink
  | .draw g a => [chooseCell use page g a]
  | .lift ids => ids.map page
  | .marker _ => []

def print (use : Bool) (page : Fin n → Ink) (xs : Plan Ink Control n) :=
  xs.bind (cells use page)

def trace (use : Bool) (page : Fin n → Ink) (offset : Nat) :
    Plan Ink Control n → List (Nat × Sum Control (List (Fin n)))
  | [] => []
  | x :: xs =>
      let rest := trace use page (offset + (cells use page x).length) xs
      match x with
      | .marker k => (offset, .inl k) :: rest
      | .lift a => (offset, .inr a) :: rest
      | .draw _ _ => rest

theorem extent (page : Fin n → Ink) (xs : Plan Ink Control n) :
    (print true page xs).length = (print false page xs).length := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    change (cells true page x ++ print true page xs).length =
      (cells false page x ++ print false page xs).length
    rw [List.length_append, List.length_append, ih]
    cases x <;> rfl

theorem plan_unchanged (page : Fin n → Ink) (xs : Plan Ink Control n) (k : Nat) :
    trace true page k xs = trace false page k xs := by
  induction xs generalizing k with
  | nil => rfl
  | cons x xs ih =>
    cases x <;> simp [trace, cells, ih]

/-- A supplied illustration is observed at its output offset. Plain writing
has no recorded picture. The actual probe uses bytes of retained images. -/
def image (isPhoto : Ink → Bool) (g : Ink) : Option Ink :=
  if isPhoto g then some g else none

def safe (page : Fin n → Ink) (isPhoto : Ink → Bool) : Step Ink Control n → Prop
  | .draw g a => image isPhoto (chooseCell true page g a) = image isPhoto g
  | _ => True

/-- The stronger invariant for the entire output including the newly emitted
copies is equivalent to a condition solely on the individual substitutions. -/
theorem pictures_iff (page : Fin n → Ink) (xs : Plan Ink Control n) (p : Ink → Bool) :
    (print true page xs).map (image p) = (print false page xs).map (image p) ↔
    ∀ x ∈ xs, safe page p x := by
  induction xs with
  | nil => simp [print]
  | cons x xs ih =>
    change (cells true page x ++ print true page xs).map (image p) =
      (cells false page x ++ print false page xs).map (image p) ↔ _
    rw [List.map_append, List.map_append]
    cases x <;> simp [safe, cells, ih, chooseCell]

/-- Outside equal pictures the decisive margin depends on the tie rule. -/
def beats (i j : Fin n) (s t : Int) := t < s ∨ (t = s ∧ i.val ≤ j.val)
def wins (f : Fin n → Int) (i : Fin n) := ∀ j, beats i j (f i) (f j)
def box (lo hi f : Fin n → Int) := ∀ j, lo j ≤ f j ∧ f j ≤ hi j

/-- Necessary and sufficient, even with duplicate symbols, closed endpoints
and a mixture of zero and positive interval widths. It is possible for the
address to change while every possible winner has the same image. -/
theorem robust_ink_iff (page : Fin n → Ink) (lo hi : Fin n → Int)
    (valid : ∀ j, lo j ≤ hi j) (a : Fin n) (anchor : wins lo a) :
    (∀ f, box lo hi f → ∀ i, wins f i → page i = page a) ↔
    (∀ i, page i ≠ page a → beats a i (lo a) (hi i)) := by
  constructor
  · intro h i different
    apply Classical.byContradiction
    intro loses
    let f := fun j => if j = i then hi i else lo j
    have fits : box lo hi f := by
      intro j
      dsimp only [f]
      by_cases e : j = i
      · subst j; simp [valid]
      · simp [e, valid]
    apply different
    apply h f fits i
    intro j
    by_cases e : j = i
    · subst j; exact Or.inr ⟨rfl, Nat.le_refl _⟩
    · have step := anchor j
      simp only [f, if_pos rfl, if_neg e, beats]
      unfold beats at loses step
      omega
  · intro h f bounds i win
    apply Classical.byContradiction
    intro d
    have sep := h i d
    have opp := win a
    have low := (bounds a).1
    have high := (bounds i).2
    have ne : i.val ≠ a.val := fun eq => d (congrArg page (Fin.ext eq))
    unfold beats at opp sep
    omega

#print axioms extent
#print axioms plan_unchanged
#print axioms pictures_iff
#print axioms robust_ink_iff
end EquiSymbol.Refinement
