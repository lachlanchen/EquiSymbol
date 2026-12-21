import Mathlib.Data.List.Basic

/-!
A cache column may contain all heads at every layer. The input symbol may
contain a whole image representation, including its geometry and position.
The key hypothesis is causal append. In particular, the vision network must
have finished encoding the entire page before the page can be saved.
-/
namespace EquiSymbol.ReadingDesk

variable {X K A : Type}
variable (column : List K → X → K)

def extend (s : List K) (x : X) := s ++ [column s x]

def run (s : List K) (xs : List X) := List.foldl (extend column) s xs

lemma cat (s : List K) (a b : List X) :
    run column s (a ++ b) = run column (run column s a) b := by
  simp only [run, List.foldl_append]

lemma cost (s : List K) (a : List X) :
    (run column s a).length = s.length + a.length := by
  induction a generalizing s with
  | nil => simp [run]
  | cons x a ih =>
    change (run column (extend column s x) a).length = _
    rw [ih]
    simp [extend]
    omega

/-- A continuation only appends columns, even at arbitrarily great depth. -/
lemma stable (s : List K) (a : List X) :
    ∃ extra, run column s a = s ++ extra := by
  induction a generalizing s with
  | nil => exact ⟨[],by simp [run]⟩
  | cons x a ih =>
    obtain ⟨u,h⟩ := ih (extend column s x)
    exact ⟨column s x :: u,by simpa [run,extend] using h⟩

theorem first (s : List K) (a : List X) :
    (run column s a).take s.length = s := by
  obtain ⟨u,h⟩ := stable column s a
  rw [h]
  simp

/-- The fresh request can recover its root from the current branch. -/
theorem independent (p old q : List X) (emit : List K → A) :
    emit (run column ((run column [] (p ++ old)).take p.length) q) =
      emit (run column [] (p ++ q)) := by
  rw [cat, cat]
  have len : (run column [] p).length = p.length := by simp [cost]
  have h := first column (run column [] p) old
  rw [len] at h
  rw [h]

/-- A turn's payload can include both an observed question and generated ink.
    The full cache is kept for a follow-up, only the page view for a restart. -/
structure Step (X : Type) where
  follow : Bool
  data : List X

def advance (n : Nat) (s : List K) (t : Step X) :=
  run column (if t.follow then s else s.take n) t.data

def story (s : List X) (t : Step X) :=
  (if t.follow then s else []) ++ t.data

/-- Rebase any sequence of restarts and complete follow-ups in a single live
    cache. Every step agrees with explicit replay of the intended transcript. -/
theorem transcript (p : List X) (actions : List (Step X)) (s : List X) :
    actions.foldl (advance column p.length) (run column [] (p ++ s)) =
      run column [] (p ++ actions.foldl story s) := by
  induction actions generalizing s with
  | nil => rfl
  | cons t ts ih =>
    rw [List.foldl_cons,List.foldl_cons]
    have h : advance column p.length (run column [] (p ++ s)) t =
        run column [] (p ++ story s t) := by
      cases e : t.follow
      · simp only [advance,story,e,Bool.false_eq_true,↓reduceIte,List.nil_append]
        exact independent column p s t.data id
      · simp only [advance,story,e,↓reduceIte,← List.append_assoc]
        exact (cat column [] (p ++ s) t.data).symm
    rw [h,ih]

/-- The memory contains the same page after every legal sequence of turns. -/
theorem root (p : List X) (ts : List (Step X)) :
    (ts.foldl (advance column p.length) (run column [] p)).take p.length =
      run column [] p := by
  have h := transcript column p ts []
  rw [List.append_nil] at h
  rw [h,cat]
  have k := first column (run column [] p) (ts.foldl story [])
  simpa only [cost,List.length_nil,Nat.zero_add] using k

/-- A hit based only on lengths would silently change some exact answers
    whenever there are two equally long, observationally distinct pages. -/
theorem length_is_not_content (p r q : List X) (emit : List K → A)
    (len : r.length = p.length)
    (visible : emit (run column [] (p ++ q)) ≠ emit (run column [] (r ++ q)))
    (old : List X) :
    emit (run column ((run column [] (p ++ old)).take r.length) q) ≠
      emit (run column [] (r ++ q)) := by
  rw [len,independent column p old q emit]
  exact visible

/-- With fixed-width columns and a nonempty page, the second handle
    saves one allocation of the page exactly. This is a resident count. -/
theorem saving (p s : List X) (bytes : Nat) (hp : 0 < p.length) (hb : 0 < bytes) :
    let shared := (run column [] (p ++ s)).length * bytes
    let separate := shared + (run column [] p).length * bytes
    shared < separate ∧ separate - shared = p.length * bytes := by
  dsimp only
  have h : (run column [] p).length = p.length := by simp [cost]
  rw [h]
  have pos := Nat.mul_pos hp hb
  omega

end EquiSymbol.ReadingDesk
