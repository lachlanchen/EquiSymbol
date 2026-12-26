import Mathlib.Data.Fintype.Card

/-!
When can several differently trained readers use a *single* fixed program
after the image pass? The represented state is the live prefix and its
scores, dropping any owner label or unoccupied scratch storage.

A step criterion is necessary for preserving all retained states. It would
be too strong if only the final strings were scored. A separate theorem
lifts the criterion to visible feedback, either stop, and a decision limit.
-/

namespace SharedWriting

variable {S R C M I K : Type}

def Consistent (keep : S → R) (step : S → C → S) : Prop :=
  ∀ x y : S, keep x = keep y → ∀ c, keep (step x c) = keep (step y c)

def Implements (keep : S → R) (step : S → C → S) (run : R → C → R) : Prop :=
  ∀ s c, keep (step s c) = run (keep s) c

theorem factor (keep : S → R) (step : S → C → S) :
    Consistent keep step ↔ ∃ run, Implements keep step run := by
  classical
  constructor
  · intro h
    refine ⟨fun r c => if hr : ∃ s, keep s = r then
      keep (step (Classical.choose hr) c) else r, ?_⟩
    intro x c
    have existsX : ∃ s, keep s = keep x := ⟨x, rfl⟩
    dsimp
    rw [dif_pos existsX]
    exact h x _ (Classical.choose_spec existsX).symm c
  · rintro ⟨run, h⟩ x y heq c
    rw [h x c, h y c, heq]

theorem unique_where_used (keep : S → R) (step : S → C → S)
    {a b : R → C → R} (ha : Implements keep step a) (hb : Implements keep step b)
    (s : S) (c : C) : a (keep s) c = b (keep s) c :=
  (ha s c).symm.trans (hb s c)

-- 'seen' records the displayed marks in reverse temporal order.
-- Both stopping marks return the state immediately before the stop.
-- An exhausted budget supplies no state for a follow-up.
def write (see : S → R) (step : S → C → S)
    (draw : R → List M → M) (read : M → Option C) :
    Nat → S → List M → List M × Option S
  | 0, _, seen => (seen, none)
  | n+1, s, seen =>
    let m := draw (see s) seen
    match read m with
    | none => (m :: seen, some s)
    | some c => write see step draw read n (step s c) (m :: seen)

def project (keep : S → R) (result : List M × Option S) : List M × Option R :=
  (result.1, result.2.map keep)

theorem same_feedback {keep : S → R} {step : S → C → S} {run : R → C → R}
    (h : Implements keep step run) (draw : R → List M → M)
    (read : M → Option C) (n : Nat) (s : S) (seen : List M) :
    project keep (write keep step draw read n s seen) =
      write id run draw read n (keep s) seen := by
  induction n generalizing s seen with
  | zero => rfl
  | succ n ih =>
    simp only [write, id_eq]
    cases read (draw (keep s) seen) with
    | none => rfl
    | some c =>
      simpa only [h s c] using ih (step s c) (draw (keep s) seen :: seen)

theorem any_owner {keep : S → R} {step : S → C → S}
    (h : Consistent keep step) (draw : R → List M → M)
    (read : M → Option C) (n : Nat) {s t : S} (same : keep s = keep t)
    (seen : List M) :
    project keep (write keep step draw read n s seen) =
      project keep (write keep step draw read n t seen) := by
  obtain ⟨run, ok⟩ := (factor keep step).mp h
  rw [same_feedback ok, same_feedback ok, same]

def owned (op : I → R → C → R) (s : I × R) (c : C) : I × R :=
  (s.1, op s.1 s.2 c)

theorem drop_owner (op : I → R → C → R) :
    Consistent Prod.snd (owned op) ↔ ∀ i j r c, op i r c = op j r c := by
  constructor
  · intro h i j r c
    exact h (i,r) (j,r) rfl c
  · rintro h ⟨i,x⟩ ⟨j,y⟩ hxy c
    change x = y at hxy
    subst y
    exact h i j x c

-- The embedding of each page can depend on the reader throughout.
-- Only the branch selected by *generated* positions is constrained.
theorem visual_only (base : R → C → R) (special : I → R → C → R)
    (picture : C → Bool) (generated : ∀ c, picture c = false) :
    Implements Prod.snd
      (owned (fun i r c => if picture c then special i r c else base r c)) base := by
  rintro ⟨i,r⟩ c
  simp [owned, generated]

-- If behaviour differs on a common attainable state, a tag must distinguish it.
theorem distinguish (op : I → R → C → R) (tag : I → K)
    (run : K → R → C → R) (correct : ∀ i r c, op i r c = run (tag i) r c)
    (i j : I) (conflict : ∃ r c, op i r c ≠ op j r c) : tag i ≠ tag j := by
  rintro same
  obtain ⟨r,c,ne⟩ := conflict
  exact ne (by rw [correct, correct j, same])

theorem minimum_tags [Fintype I] [Fintype K] (op : I → R → C → R)
    (tag : I → K) (run : K → R → C → R)
    (correct : ∀ i r c, op i r c = run (tag i) r c)
    (apart : ∀ i j, i ≠ j → ∃ r c, op i r c ≠ op j r c) :
    Fintype.card I ≤ Fintype.card K := by
  apply Fintype.card_le_of_injective tag
  intro i j eq
  by_contra ne
  exact distinguish op tag run correct i j (apart i j ne) eq

theorem cannot_hide_write_effect :
    ¬ Consistent Prod.snd (owned (fun (i : Bool) (_ : Bool) (_ : Unit) => i)) := by
  intro h
  have bad : true = false := (drop_owner _).mp h true false true ()
  cases bad

theorem lengths (n : Nat) (lo : 1 ≤ n) (hi : n ≤ 6656) :
    n ≤ ((n - 1) / 128 + 1) * 128 ∧ ((n - 1) / 128 + 1) * 128 < n + 128 ∧
    ((n - 1) / 128 + 1) ≤ 52 := by
  omega

end SharedWriting
