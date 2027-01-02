import Std

/-!
A state records a starting address and the source suffix still available there.
Run boundaries affect the neural scores, but cannot change an occurrence set.
-/
namespace EquiSymbol.AnswerRuns

variable {α : Type}

def Hits (page drawn : List α) (i : Nat) (tail : List α) : Prop :=
  ∃ before : List α, before.length = i ∧ page = before ++ drawn ++ tail

abbrev State (α : Type) := Nat → List α → Prop

def advance (q : State α) (run : List α) : State α :=
  fun i tail => q i (run ++ tail)

def readRuns (q : State α) : List (List α) → State α
  | [] => q
  | r :: rs => readRuns (advance q r) rs

def picture : List (List α) → List α
  | [] => []
  | r :: rs => r ++ picture rs

theorem advance_exact (page seen r : List α) :
    advance (Hits page seen) r = Hits page (seen ++ r) := by
  funext i tail
  simp only [advance, Hits, List.append_assoc]

theorem all_offsets (page seen : List α) (runs : List (List α)) :
    readRuns (Hits page seen) runs = Hits page (seen ++ picture runs) := by
  induction runs generalizing seen with
  | nil => simp [readRuns, picture]
  | cons r rs ih =>
    rw [readRuns, advance_exact, ih, picture, List.append_assoc]

theorem regroup (page : List α) (a b : List (List α)) (same : picture a = picture b) :
    readRuns (Hits page []) a = readRuns (Hits page []) b := by
  rw [all_offsets, all_offsets, same]

theorem recover_page {page : List α} {runs : List (List α)} {i : Nat} {tail : List α}
    (h : readRuns (Hits page []) runs i tail) :
    ∃ front : List α, front.length = i ∧ page = front ++ picture runs ++ tail := by
  rw [all_offsets, List.nil_append] at h
  exact h

theorem valid_prefix {page seen later : List α} {i : Nat} {tail : List α}
    (h : Hits page (seen ++ later) i tail) :
    Hits page seen i (later ++ tail) := by
  change advance (Hits page seen) later i tail
  rw [advance_exact]
  exact h

/-- Only runs in the permanent alphabet can be emitted. An unknown
mark in the reading plane is never silently copied as a question mark. -/
theorem barrier {runs : List (List α)} {unread : α}
    (h : ∀ r ∈ runs, unread ∉ r) : unread ∉ picture runs := by
  induction runs with
  | nil => simp [picture]
  | cons r rs ih =>
    have a : unread ∉ r := h r (by simp)
    have b : unread ∉ picture rs := ih (fun t ht => h t (by simp [ht]))
    simp [picture, a, b]

/-- A winning address beats or ties each permitted rival. A smaller address
wins a tie. In particular end has priority in an exact tie. -/
def Wins (better : Nat → Nat → Prop) (allowed : Nat → Prop) (i : Nat) : Prop :=
  allowed i ∧ ∀ j, allowed j → i = j ∨ better i j

theorem keep {better : Nat → Nat → Prop} {free page : Nat → Prop} {a : Nat}
    (subset : ∀ j, page j → free j) (won : Wins better free a) (legal : page a) :
    Wins better page a :=
  ⟨legal, fun j hj => won.2 j (subset j hj)⟩

theorem change_forced {better : Nat → Nat → Prop}
    (strict : ∀ i j, better i j → ¬better j i)
    {free page : Nat → Prop} {a b : Nat}
    (subset : ∀ j, page j → free j)
    (f : Wins better free a) (p : Wins better page b) (diff : a ≠ b) :
    ¬page a := by
  intro legal
  have h := keep subset f legal
  exact strict a b ((h.2 b p.1).resolve_left diff)
    ((p.2 a legal).resolve_left (Ne.symm diff))

theorem refusal_persists {better : Nat → Nat → Prop}
    (strict : ∀ i j, better i j → ¬better j i)
    {free page : Nat → Prop} {b : Nat} (subset : ∀ j, page j → free j)
    (f : Wins better free 0) (p : Wins better page b) (stop : page 0) :
    b = 0 := by
  by_cases hb : b = 0
  · exact hb
  · exact False.elim (change_forced strict subset f p (Ne.symm hb) stop)

end EquiSymbol.AnswerRuns
