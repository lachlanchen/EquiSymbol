import Std

/-!
For a quoted answer count pairs of offsets, not distinct strings. A writer
can stop naturally after fewer than B marks. Mark B triggers the hard limit.
-/
namespace EquiSymbol.FullScript

variable {α : Type}
abbrev Register (α : Type) := α → Bool

def Clear (r : Register α) (xs : List α) : Prop :=
  ∀ z ∈ xs, r z = true

def Complete : List (List α) → List α
  | [] => []
  | p :: ps => p ++ Complete ps

def Spell (ok : List α → Prop) (xs : List α) : Prop :=
  ∃ pieces, Complete pieces = xs ∧ ∀ p ∈ pieces, ok p

theorem clean_pieces {r : Register α} {xs : List α} {ok : List α → Prop}
    (sound : ∀ part, ok part → Clear r part)
    (given : Spell ok xs) : Clear r xs := by
  obtain ⟨pieces, rfl, allowed⟩ := given
  induction pieces with
  | nil => simp [Complete, Clear]
  | cons x xs ih =>
    intro z hz
    rcases List.mem_append.mp hz with h|h
    · exact sound x (allowed x (by simp)) z h
    · exact ih (fun t ht => allowed t (by simp [ht])) z h

theorem singletons {r : Register α} {xs : List α} {ok : List α → Prop}
    (all : ∀ z, r z = true → ok [z])
    (clean : Clear r xs) : Spell ok xs := by
  induction xs with
  | nil => exact ⟨[], rfl, by simp⟩
  | cons x xs ih =>
    obtain ⟨rest, drawn, good⟩ := ih (fun z hz => clean z (by simp [hz]))
    refine ⟨[x] :: rest, ?_, ?_⟩
    · change x :: Complete rest = x :: xs
      rw [drawn]
    · intro p hp
      rcases List.mem_cons.mp hp with h|h
      · rw [h]
        exact all x (clean x (by simp))
      · exact good p h

def stretch (r : Register α) : List α → Nat
  | [] => 0
  | a :: xs => if r a then stretch r xs + 1 else 0

theorem writable_prefix {r : Register α} {ok : List α → Prop}
    (sound : ∀ p, ok p → Clear r p) (all : ∀ z, r z = true → ok [z])
    (xs : List α) (n : Nat) :
    n ≤ xs.length ∧ Spell ok (xs.take n) ↔ n ≤ stretch r xs := by
  have equivalent : ∀ q : List α, Spell ok q ↔ Clear r q :=
    fun _ => ⟨clean_pieces sound, singletons all⟩
  simp only [equivalent]
  induction xs generalizing n with
  | nil => simp [stretch, Clear]
  | cons x xs ih =>
    cases n with
    | zero => simp [Clear]
    | succ n =>
      have separate : Clear r (x :: xs.take n) ↔ r x = true ∧ Clear r (xs.take n) := by
        simp [Clear]
      rw [List.take_succ_cons, separate, List.length_cons, Nat.succ_le_succ_iff, stretch]
      cases r x with
      | false => simp
      | true => simp [ih n]

def widths (r : Register α) (B : Nat) (xs : List α) : Nat :=
  min (stretch r xs) (B - 1)

theorem exact_widths {r : Register α} {ok : List α → Prop}
    (sound : ∀ p, ok p → Clear r p) (all : ∀ z, r z = true → ok [z])
    (xs : List α) (B n : Nat) :
    0 < n ∧ n < B ∧ n ≤ xs.length ∧ Spell ok (xs.take n) ↔
    0 < n ∧ n ≤ widths r B xs := by
  rw [writable_prefix sound all, widths]
  omega

def capacity (r : Register α) (B : Nat) : List α → Nat
  | [] => 0
  | x :: xs => widths r B (x :: xs) + capacity r B xs

theorem stretch_mono {r s : Register α} (h : ∀ z, r z = true → s z = true)
    (xs : List α) : stretch r xs ≤ stretch s xs := by
  induction xs with
  | nil => exact Nat.le_refl 0
  | cons x xs ih =>
    cases hx : r x with
    | false => simp [stretch, hx]
    | true => simp [stretch, hx, h x hx, ih]

theorem preserved {r s : Register α} (h : ∀ z, r z = true → s z = true)
    (B : Nat) (xs : List α) : capacity r B xs ≤ capacity s B xs := by
  induction xs with
  | nil => exact Nat.le_refl 0
  | cons x xs ih =>
    have h' := stretch_mono h (x :: xs)
    rw [capacity, capacity, widths, widths]
    omega

def introduced (r s : Register α) : List α → Nat
  | [] => 0
  | a :: xs => (if r a = false ∧ s a = true then 1 else 0) + introduced r s xs

theorem additional {r s : Register α} (h : ∀ z, r z = true → s z = true)
    {B : Nat} (room : 2 ≤ B) (xs : List α) :
    capacity r B xs + introduced r s xs ≤ capacity s B xs := by
  induction xs with
  | nil => exact Nat.le_refl 0
  | cons x xs ih =>
    have h' := stretch_mono h (x :: xs)
    rw [capacity, capacity, widths, widths, introduced]
    split
    · rename_i p
      simp only [stretch, p.1, p.2, Bool.false_eq_true, if_false, if_true]
      omega
    · omega

end EquiSymbol.FullScript
