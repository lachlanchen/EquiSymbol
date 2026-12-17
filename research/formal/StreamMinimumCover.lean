import Mathlib.Data.Finset.Card

/-!
For a fixed target, a valid cut i j writes precisely the target's marks in
[i,j). The source admits any contiguous rectangle sequence and each literal
admits one mark. Nonempty suffixes therefore remain available. Identity here
includes the full size and contents of each mark. A stationary cut accounts
for a padded step when comparing covers of different lengths.
-/

namespace EquiSymbol.MinimumCover

def Cut (legal : ℕ → ℕ → Prop) (i j : ℕ) :=
  i = j ∨ (i < j ∧ legal i j)

def Suffix (legal : ℕ → ℕ → Prop) :=
  ∀ i j k, i ≤ j → j < k → legal i k → legal j k

def Frontier (legal : ℕ → ℕ → Prop) (next : ℕ → ℕ) :=
  ∀ i, Cut legal i (next i) ∧ ∀ j, Cut legal i j → j ≤ next i

def reach (next : ℕ → ℕ) : ℕ → ℕ
  | 0 => 0
  | n+1 => next (reach next n)

variable {legal : ℕ → ℕ → Prop} {next : ℕ → ℕ}

/-- A longer prefix can consume the rest of every strip which a shorter
prefix can use, or has already passed the strip's endpoint. -/
theorem step (s : Suffix legal) (f : Frontier legal next)
    {i j k : ℕ} (h : i ≤ j) (u : Cut legal i k) : k ≤ next j := by
  by_cases jk : j < k
  · apply (f j).2
    rcases u with e|⟨_,eu⟩
    · omega
    · exact Or.inr ⟨jk, s i j k h jk eu⟩
  · have lower : j ≤ next j := by
      rcases (f j).1 with e|⟨lt,_⟩
      · exact le_of_eq e
      · exact le_of_lt lt
    exact le_trans (le_of_not_gt jk) lower

/-- Bound every feasible path, including every segmentation of repeated marks. -/
theorem dominates (s : Suffix legal) (f : Frontier legal next)
    (path : ℕ → ℕ) (init : path 0 = 0) (valid : ∀ i, Cut legal (path i) (path (i+1)))
    (n : ℕ) : path n ≤ reach next n := by
  induction n with
  | zero => simp [reach, init]
  | succ n ih => exact step s f ih (valid n)

/-- A solution within a fixed number of decisions exists iff the longest
prefix rule reaches the last mark in that many steps. -/
theorem exact_budget (s : Suffix legal) (f : Frontier legal next)
    (goal : ℕ) (bound : ∀ i j, legal i j → j ≤ goal) (budget : ℕ) :
    (∃ path : ℕ → ℕ, path 0 = 0 ∧ (∀ i, Cut legal (path i) (path (i+1))) ∧
      path budget = goal) ↔ reach next budget = goal := by
  constructor
  · rintro ⟨path, init, valid, ends⟩
    have upper : ∀ n, reach next n ≤ goal := by
      intro n
      induction n with
      | zero => exact Nat.zero_le _
      | succ n ih =>
        rcases (f (reach next n)).1 with e|⟨_,ok⟩
        · change next (reach next n) ≤ goal
          rw [← e]
          exact ih
        · exact bound _ _ ok
    exact le_antisymm (upper _) (ends ▸ dominates s f path init valid budget)
  · intro e
    exact ⟨reach next, rfl, fun i => (f _).1, e⟩

end EquiSymbol.MinimumCover
