import Mathlib.Data.Nat.Find

/-! Word separation in a line whose other letters have already been read.

`none` is one space and `some a` a mark with identity a. An unrestricted
separator may remove or place spaces anywhere, including both ends. The
actual camera can only insert a single space at an eligible position.
-/
namespace EquiSymbol.ReadingSpaces

variable {A : Type}

/-- Unit Levenshtein alignments using at most the stated budget.
The last constructor allows unused budget, so projection can erase a move. -/
inductive Path {B : Type} : List B → List B → Nat → Prop
  | nil : Path [] [] 0
  | copy {x y n} (a : B) : Path x y n → Path (a :: x) (a :: y) n
  | lose {x y n} (a : B) : Path x y n → Path (a :: x) y (n + 1)
  | add {x y n} (a : B) : Path x y n → Path x (a :: y) (n + 1)
  | exchange {x y n} (a b : B) : Path x y n → Path (a :: x) (b :: y) (n + 1)
  | slack {x y n} : Path x y n → Path x y (n + 1)

def letters : List (Option A) → List A
  | [] => []
  | none :: t => letters t
  | some a :: t => a :: letters t

theorem identity_path (xs : List A) : Path xs xs 0 := by
  induction xs with
  | nil => exact .nil
  | cons a _ ih => exact .copy a ih

/-- Erasing spaces from both tapes of any alignment never increases its cost. -/
theorem project {x y : List (Option A)} {n : Nat} (h : Path x y n) :
    Path (letters x) (letters y) n := by
  induction h with
  | nil => exact .nil
  | copy a _ ih =>
      cases a with
      | none => exact ih
      | some v => exact .copy v ih
  | lose a _ ih =>
      cases a with
      | none => exact .slack ih
      | some v => exact .lose v ih
  | add a _ ih =>
      cases a with
      | none => exact .slack ih
      | some v => exact .add v ih
  | exchange a b _ ih =>
      cases a with
      | none =>
          cases b with
          | none => exact .slack ih
          | some v => exact .add v ih
      | some u =>
          cases b with
          | none => exact .lose u ih
          | some v => exact .exchange u v ih
  | slack _ ih => exact .slack ih

def Reaches (x : List (Option A)) (z : List A) (n : Nat) :=
  ∃ y, letters y = z ∧ Path x y n

/-- Reuse any leading spaces verbatim before the next aligned letter. -/
theorem leading_spaces {a : A} {r z : List A} {n : Nat}
    (step : ∀ t, letters t = r → Reaches (some a :: t) z n) :
    ∀ t, letters t = a :: r → Reaches t z n := by
  intro t
  induction t with
  | nil => intro eq; cases eq
  | cons b tail ih =>
      intro eq
      cases b with
      | some c =>
          change c :: letters tail = a :: r at eq
          obtain ⟨rfl, rest⟩ := List.cons.inj eq
          exact step tail rest
      | none =>
          obtain ⟨y, hy, p⟩ := ih eq
          exact ⟨none :: y, hy, .copy none p⟩

/-- Every letter alignment can be lifted to match the spacing of a fixed
reference without spending an extra edit. The output spacing is free. -/
theorem lift_path {r z : List A} {n : Nat} (h : Path r z n) :
    ∀ x, letters x = r → Reaches x z n := by
  induction h with
  | nil =>
      intro x hx
      exact ⟨x, hx, identity_path x⟩
  | copy a _ ih =>
      apply leading_spaces
      intro t ht
      obtain ⟨y, hy, p⟩ := ih t ht
      exact ⟨some a :: y, congrArg (List.cons a) hy, .copy (some a) p⟩
  | lose a _ ih =>
      apply leading_spaces
      intro t ht
      obtain ⟨y, hy, p⟩ := ih t ht
      exact ⟨y, hy, .lose (some a) p⟩
  | add b _ ih =>
      intro t ht
      obtain ⟨y, hy, p⟩ := ih t ht
      exact ⟨some b :: y, congrArg (List.cons b) hy, .add (some b) p⟩
  | exchange a b _ ih =>
      apply leading_spaces
      intro t ht
      obtain ⟨y, hy, p⟩ := ih t ht
      exact ⟨some b :: y, congrArg (List.cons b) hy, .exchange (some a) (some b) p⟩
  | slack _ ih =>
      intro t ht
      obtain ⟨y, hy, p⟩ := ih t ht
      exact ⟨y, hy, .slack p⟩

theorem reaches_iff (x : List (Option A)) (z : List A) (n : Nat) :
    Reaches x z n ↔ Path (letters x) z n := by
  constructor
  · rintro ⟨y, rfl, h⟩
    exact project h
  · exact fun h => lift_path h x rfl

theorem finite (x y : List A) : ∃ n, Path x y n := by
  induction x with
  | nil =>
      induction y with
      | nil => exact ⟨0, .nil⟩
      | cons b _ ih =>
          obtain ⟨n, h⟩ := ih
          exact ⟨n+1, .add b h⟩
  | cons a _ ih =>
      obtain ⟨n, h⟩ := ih
      exact ⟨n+1, .lose a h⟩

open scoped Classical
noncomputable def cost (x y : List A) : Nat := Nat.find (finite x y)

theorem lowest (x y : List A) : Path x y (cost x y) :=
  Nat.find_spec (finite x y)

theorem lower {x y : List A} {n : Nat} (h : Path x y n) : cost x y ≤ n :=
  Nat.find_min' (finite x y) h

theorem contraction (x y : List (Option A)) :
    cost (letters x) (letters y) ≤ cost x y := lower (project (lowest x y))

/-- The projected distance is the attainable minimum over every placement
of spaces. The witness need not be available to a particular camera. -/
theorem optimum (x : List (Option A)) (z : List A) :
    ∃ y, letters y = z ∧ cost x y = cost (letters x) z ∧
      ∀ w, letters w = z → cost x y ≤ cost x w := by
  obtain ⟨y, hy, p⟩ := (reaches_iff x z _).mpr (lowest (letters x) z)
  have bound (w : List (Option A)) (hw : letters w = z) :
      cost (letters x) z ≤ cost x w := by
    rw [← hw]
    exact contraction x w
  exact ⟨y, hy, Nat.le_antisymm (lower p) (bound y hy),
    fun w hw => Nat.le_trans (lower p) (bound w hw)⟩


/-- Split a nonempty alignment at its first pair. -/
theorem steps {a b : A} {x y : List A} {k : Nat}
    (p : Path (a :: x) (b :: y) k) :
    (a = b ∧ Path x y k) ∨
    (∃ n, k = n+1 ∧ (Path x y n ∨ Path (a :: x) y n ∨ Path x (b :: y) n)) := by
  induction k with
  | zero =>
      cases p with
      | copy _ h => exact .inl ⟨rfl,h⟩
  | succ n ih =>
      cases p with
      | copy _ h => exact .inl ⟨rfl,h⟩
      | add _ h => exact .inr ⟨n, rfl, .inr (.inl h)⟩
      | lose _ h => exact .inr ⟨n, rfl, .inr (.inr h)⟩
      | exchange _ _ h => exact .inr ⟨n, rfl, .inl h⟩
      | slack h =>
          rcases ih h with ⟨e,q⟩ | ⟨m, rfl, u | v | w⟩
          · exact .inl ⟨e,.slack q⟩
          · exact .inr ⟨_, rfl, .inl (.slack u)⟩
          · exact .inr ⟨_, rfl, .inr (.inl (.slack v))⟩
          · exact .inr ⟨_, rfl, .inr (.inr (.slack w))⟩

/-- An automaton suffix L can finish the alignment within n. -/
def Fits (L : List A → Prop) (x : List A) (n : Nat) :=
  ∃ y, L y ∧ Path x y n

def require (b : A) (L : List A → Prop) (z : List A) :=
  ∃ y, L y ∧ z = b :: y

/-- The required-symbol recurrence, using a budget instead of min-plus notation. -/
theorem required_cell (a b : A) (L : List A → Prop) (x : List A) (k : Nat) :
    Fits (require b L) (a :: x) k ↔
    (a = b ∧ Fits L x k) ∨
    (∃ n, k = n+1 ∧
      (Fits L x n ∨ Fits L (a :: x) n ∨ Fits (require b L) x n)) := by
  constructor
  · rintro ⟨z, ⟨y, l, rfl⟩, p⟩
    rcases steps p with ⟨e,q⟩ | ⟨m, rfl, u | v | w⟩
    · exact .inl ⟨e, y, l, q⟩
    · exact .inr ⟨_, rfl, .inl ⟨y, l, u⟩⟩
    · exact .inr ⟨_, rfl, .inr (.inl ⟨y, l, v⟩)⟩
    · exact .inr ⟨_, rfl, .inr (.inr ⟨_, ⟨y, l, rfl⟩, w⟩)⟩
  · rintro (⟨rfl,y,l,p⟩ | ⟨m, rfl, ⟨y,l,u⟩ | ⟨y,l,v⟩ | ⟨z,l,w⟩⟩)
    · exact ⟨_, ⟨y, l, rfl⟩, .copy _ p⟩
    · exact ⟨_, ⟨y, l, rfl⟩, .exchange _ _ u⟩
    · exact ⟨_, ⟨y, l, rfl⟩, .add _ v⟩
    · exact ⟨z, l, .lose _ w⟩

/-- At a permitted gap the best completion may also skip the space for free. -/
theorem optional_cell (b : A) (L : List A → Prop) (x : List A) (k : Nat) :
    Fits (fun y => L y ∨ require b L y) x k ↔
    Fits L x k ∨ Fits (require b L) x k := by
  constructor
  · rintro ⟨y, h | h, p⟩
    · exact .inl ⟨y,h,p⟩
    · exact .inr ⟨y,h,p⟩
  · rintro (⟨y,h,p⟩ | ⟨y,h,p⟩)
    · exact ⟨y,.inl h,p⟩
    · exact ⟨y,.inr h,p⟩

end EquiSymbol.ReadingSpaces
