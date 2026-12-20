import Mathlib.Data.List.Basic

/-! Prompt-wide noncausal reading at a single cut of a causal machine.

Each state can contain the entire history, all attention keys, a rotary clock,
and any layer-specific information. The vision input to the first state machine
is a fixed stream of prompt embeddings. The summary between the stacks is
unrestricted on these embeddings, including the last one.
-/

namespace EquiSymbol.VisualPrefill

variable {A B C S T : Type}

def run (step : S → A → S × B) : S → List A → S × List B
  | s, [] => (s, [])
  | s, x :: xs =>
    let u := step s x
    let v := run step u.1 xs
    (v.1, u.2 :: v.2)

theorem length_run (step : S → A → S × B) (s : S) (xs : List A) :
    (run step s xs).2.length = xs.length := by
  induction xs generalizing s with
  | nil => rfl
  | cons x xs ih => simp only [run, List.length_cons, ih]

theorem append_run (step : S → A → S × B) (s : S) (xs ys : List A) :
    run step s (xs ++ ys) =
      ((run step (run step s xs).1 ys).1,
       (run step s xs).2 ++ (run step (run step s xs).1 ys).2) := by
  induction xs generalizing s with
  | nil => simp [run]
  | cons x xs ih =>
    exact congrArg (fun z : S × List B => (z.1, (step s x).2 :: z.2)) (ih (step s x).1)

variable (lo : S → A → S × B) (hi : T → B → T × C)
  (look : List B → List B) (s : S) (t : T)

/-- Apply the reading block only to the prompt, even when the full answer
has been appended in the same forward computation. -/
def train (n : Nat) (all : List A) :=
  let u := run lo s all
  let v := run hi t (look (u.2.take n) ++ u.2.drop n)
  ((u.1, v.1), v.2)

def prefill (q : List A) :=
  let u := run lo s q
  let v := run hi t (look u.2)
  ((u.1, v.1), v.2)

def resume (st : (S × T) × List C) (words : List A) :=
  let u := run lo st.1.1 words
  let v := run hi st.1.2 u.2
  ((u.1, v.1), st.2 ++ v.2)

/-- Equality of both caches *and* every output, even for a nonlinear
reader with arbitrary access to the whole question. -/
theorem train_prefill (q ys : List A) :
    train lo hi look s t q.length (q ++ ys) =
      resume lo hi (prefill lo hi look s t q) ys := by
  unfold train
  rw [append_run lo s q ys]
  dsimp
  rw [List.take_left' (length_run lo s q), List.drop_left' (length_run lo s q)]
  rw [append_run hi]
  rfl

theorem resume_append (state : (S × T) × List C) (ys zs : List A) :
    resume lo hi state (ys ++ zs) = resume lo hi (resume lo hi state ys) zs := by
  unfold resume
  rw [append_run lo]
  dsimp
  rw [append_run hi]
  simp only [List.append_assoc]

theorem resume_length (state : (S × T) × List C) (ys : List A) :
    (resume lo hi state ys).2.length = state.2.length + ys.length := by
  simp only [resume, List.length_append, length_run]

variable (preserves : ∀ xs, (look xs).length = xs.length)

include preserves in
theorem prefill_length (q : List A) :
    (prefill lo hi look s t q).2.length = q.length := by
  simp only [prefill, length_run, preserves]

include preserves in
theorem causal_after_reading (q ys future : List A) :
    (train lo hi look s t q.length (q ++ (ys ++ future))).2.take
      (q.length + ys.length) =
    (train lo hi look s t q.length (q ++ ys)).2 := by
  rw [train_prefill, train_prefill, resume_append]
  have size : (resume lo hi (prefill lo hi look s t q) ys).2.length =
      q.length + ys.length := by
    rw [resume_length, prefill_length lo hi look s t preserves]
  exact List.take_left' size

include preserves in
theorem replacement_invariance (q ys a b : List A) :
    (train lo hi look s t q.length (q ++ (ys ++ a))).2.take (q.length + ys.length) =
    (train lo hi look s t q.length (q ++ (ys ++ b))).2.take (q.length + ys.length) := by
  rw [causal_after_reading lo hi look s t preserves,
      causal_after_reading lo hi look s t preserves]

/-- Concrete failure when the reading mask is extended by one position.
The first output can reveal the first answer token even though both
parts of the causal stack only copy each position. -/
def copyOne (s : Unit) (x : Nat) := (s, x)

theorem boundary_sharp (a b : Nat) (h : a ≠ b) :
    (train copyOne copyOne List.reverse () () 2 [0, a]).2.take 1 ≠
    (train copyOne copyOne List.reverse () () 2 [0, b]).2.take 1 := by
  change [a] ≠ [b]
  exact fun eq => h (List.cons.inj eq).1

end EquiSymbol.VisualPrefill
