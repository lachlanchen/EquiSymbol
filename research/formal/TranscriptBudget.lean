import Mathlib.Algebra.Order.BigOperators.Ring.Finset

/-!
Causal page conversations. At a completed turn the true cache contains every
response token except the terminal stop. Reserve that last slot: the next
request inserts END before its newline. A completed turn at frontier R
therefore owns R-1 keys; it needs no more space for the inter-turn END.
Charges in the list include the newline, visual roles, image positions and
the actual number of decisions up through the next stop.
-/
namespace EquiSymbol.TranscriptBudget

def fits (cap r : ℕ) : List ℕ → Prop
  | [] => r ≤ cap
  | x :: xs => r ≤ cap ∧ fits cap (r+x) xs

theorem endSlot (r newline roles image answers : ℕ) (hr : 0 < r) :
    (r-1) + 1 + newline + (roles + image) + answers =
      r + (newline + roles + image + answers) := by omega

theorem fits_iff (cap r : ℕ) (xs : List ℕ) :
    fits cap r xs ↔ r + xs.sum ≤ cap := by
  induction xs generalizing r with
  | nil => simp [fits]
  | cons x xs ih =>
    rw [fits, ih, List.sum_cons]
    omega

theorem before_stop (cap r n g a : ℕ) (h : r + (n+g+a) ≤ cap) :
    r + n + g ≤ cap := by omega

theorem uniform_bound (b : ℕ) (xs : List ℕ) (h : ∀ x ∈ xs, x ≤ b) :
    xs.sum ≤ xs.length * b := by
  induction xs with
  | nil => simp
  | cons x xs ih =>
    have h1 := h x (by simp)
    have h2 := ih (fun y hy => h y (by simp [hy]))
    rw [List.sum_cons,List.length_cons,Nat.succ_mul]
    omega

/-- Maximum worst-case per-turn budget is attained by an all-full list. -/
theorem reserve_exact (cap r n b : ℕ) :
    (∀ xs : List ℕ, xs.length = n → (∀ x ∈ xs, x ≤ b) → fits cap r xs) ↔
      r + n*b ≤ cap := by
  constructor
  · intro h
    have l : (List.replicate n b).length = n := by simp
    have m : ∀ x ∈ List.replicate n b, x ≤ b := by
      intro x hx
      have t : x = b := (List.mem_replicate.mp hx).2
      exact t.le
    have a := (fits_iff _ _ _).mp (h _ l m)
    have s : (List.replicate n b).sum = n*b := by
      clear a m l h
      induction n with
      | zero => simp
      | succ n ih => rw [List.replicate_succ,List.sum_cons,ih,Nat.succ_mul,Nat.add_comm]
    rwa [s] at a
  · intro h xs size lim
    have bound := uniform_bound b xs lim
    rw [size] at bound
    exact (fits_iff _ _ _).mpr (by omega)

/-- For 64 decisions the compact view can preserve a first turn and
    six further questions even with a maximal first prompt. -/
theorem compact (r : ℕ) (xs : List ℕ) (hr : r ≤ 3072 + 64)
    (size : xs.length ≤ 6) (lim : ∀ x ∈ xs, x ≤ 384 + 32 + 64) :
    fits 6144 r xs := by
  have lim' := uniform_bound _ _ lim
  rw [fits_iff]
  omega

theorem fullSheet (r a b : ℕ) (hr : 2048 < r) (h : 2048 ≤ a) (h' : 2048 ≤ b) :
    ¬ fits 6144 r [a,b] := by
  rw [fits_iff,List.sum_cons,List.sum_cons,List.sum_nil]
  omega

/-- A general-purpose 192-decision conversation fits four further turns. -/
theorem ordinary (r : ℕ) (xs : List ℕ) (hr : r ≤ 3072 + 192)
    (size : xs.length ≤ 4) (lim : ∀ x ∈ xs, x ≤ 384 + 32 + 192) :
    fits 6144 r xs := by
  have lim' := uniform_bound _ _ lim
  rw [fits_iff]
  omega

end EquiSymbol.TranscriptBudget
