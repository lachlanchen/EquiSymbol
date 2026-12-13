import Init

/-!
A lexical address emits marks up to and including a boundary. The unedited
path decoder scores an edge by the highest leaf score under it. It resolves
equal scores by the first maximizing address in the original order. The fast
decoder intersects that ordered level set with each successive mark. The
comparison includes identical appearances and distinct boundary types.

Fuel bounds the length of the trace. The two functions agree for every
bound, even when the supplied presentation has no boundary. Both include
the first boundary if one occurs within the bound.
-/

namespace EquiSymbol.Peak

variable {A E : Type} [DecidableEq E]

/-- The list order fixes exact ties. A predicate can be the result of a
machine comparison with a finite maximum, including after rounding. -/
def atLevel (top : A → Bool) (xs : List A) := xs.filter top

def restrict (edge : A → E) (e : E) (xs : List A) :=
  xs.filter fun a => decide (edge a = e)

theorem commute (top : A → Bool) (edge : A → E) (e : E) (xs : List A) :
    atLevel top (restrict edge e xs) = restrict edge e (atLevel top xs) := by
  induction xs with
  | nil => rfl
  | cons a l ih =>
    unfold atLevel restrict at *
    cases t : top a <;> by_cases h : edge a = e <;>
      simp [List.filter_cons, t, h, ih]

theorem keep_first (edge : A → E) (a : A) (xs : List A) :
    restrict edge (edge a) (a :: xs) =
      a :: restrict edge (edge a) xs := by
  simp [restrict]

/-- If a maximizing address survives, the old peak is also a peak of
this branch. This fact licenses the fixed threshold at every later step. -/
theorem peak_survives {S : Type} [LE S] [DecidableEq S]
    (s : A → S) (p : S) (xs : List A) (edge : A → E) (a : A) (t : List A)
    (upper : ∀ b ∈ xs, s b ≤ p)
    (first : atLevel (fun b => decide (s b = p)) xs = a :: t) :
    let ys := restrict edge (edge a) xs
    (∀ b ∈ ys, s b ≤ p) ∧ s a = p ∧ a ∈ ys ∧
    atLevel (fun b => decide (s b = p)) ys = a :: restrict edge (edge a) t := by
  have m : a ∈ atLevel (fun b => decide (s b = p)) xs := by
    rw [first]
    exact List.mem_cons_self a t
  have w := List.mem_filter.mp m
  refine ⟨fun b h => upper b (List.mem_filter.mp h).1, of_decide_eq_true w.2,
    List.mem_filter.mpr ⟨w.1, by simp⟩, ?_⟩
  rw [commute, first, keep_first]

/-- At each depth the full menu may still include lower-scoring routes.
The first member at the top level breaks a tie between winning edges. -/
def menu (edge : Nat → A → E) (stop : E → Bool) (top : A → Bool) :
    Nat → Nat → List A → List E
  | 0, _, _ => []
  | n+1, k, xs =>
    match atLevel top xs with
    | [] => []
    | a :: _ =>
      let e := edge k a
      e :: if stop e then [] else menu edge stop top n (k+1) (restrict (edge k) e xs)

/-- The restricted run never requires another score comparison. -/
def paint (edge : Nat → A → E) (stop : E → Bool) :
    Nat → Nat → List A → List E
  | 0, _, _ => []
  | _+1, _, [] => []
  | n+1, k, a :: xs =>
      let e := edge k a
      e :: if stop e then [] else paint edge stop n (k+1) (a :: restrict (edge k) e xs)

theorem identical_marks (edge : Nat → A → E) (stop : E → Bool)
    (top : A → Bool) (n k : Nat) (xs : List A) :
    menu edge stop top n k xs = paint edge stop n k (atLevel top xs) := by
  induction n generalizing k xs with
  | zero => rfl
  | succ n ih =>
    rw [menu]
    cases h : atLevel top xs with
    | nil => rfl
    | cons a t =>
      simp only [paint, ih, commute, h, keep_first]

theorem identical_feedback {V : Type} (receive : List E → V) (edge : Nat → A → E)
    (stop : E → Bool) (top : A → Bool) (n : Nat) (xs : List A) :
    receive (menu edge stop top n 0 xs) =
    receive (paint edge stop n 0 (atLevel top xs)) :=
  congrArg receive (identical_marks edge stop top n 0 xs)

end EquiSymbol.Peak
