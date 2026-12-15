import Std

/-! Ordered visual alignment on the integer score lattice. No pixel identities
are assumed. Every finite collection of finite binary scores can be rescaled
to this lattice before exact addition. This does not certify rounded GPU sums. -/
namespace EquiSymbol.InkAddress

abbrev Lane := List (Int × Int)

def displaced : Lane → Int
  | [] => 0
  | x :: xs => x.2 + displaced xs

def splice : Lane → Nat → Int
  | [], _ => 0
  | x :: xs, 0 => x.2 + displaced xs
  | x :: xs, k+1 => x.1 + splice xs k

def gain : Lane → Nat → Int
  | [], _ => 0
  | _ :: _, 0 => 0
  | x :: xs, k+1 => x.1 - x.2 + gain xs k

def bestGain : Lane → Int
  | [] => 0
  | x :: xs => max 0 (x.1 - x.2 + bestGain xs)

/-- The sum at each splice is a shared base and one prefix sum. -/
theorem add_prefix (xs : Lane) (k : Nat) :
    splice xs k = displaced xs + gain xs k := by
  induction xs generalizing k with
  | nil => simp [splice, displaced, gain]
  | cons x tail ih =>
    cases k with
    | zero => simp [splice, displaced, gain]
    | succ k => rw [splice, gain, displaced, ih]; omega

theorem bounds (xs : Lane) (k : Nat) : gain xs k ≤ bestGain xs := by
  induction xs generalizing k with
  | nil => simp [gain,bestGain]
  | cons x tail ih =>
    cases k with
    | zero => rw [gain,bestGain]; omega
    | succ k => have := ih k; rw [gain,bestGain]; omega

theorem attainable (xs : Lane) : ∃ k, k ≤ xs.length ∧ gain xs k = bestGain xs := by
  induction xs with
  | nil => exact ⟨0, Nat.zero_le _, rfl⟩
  | cons x tail ih =>
    obtain ⟨k, le, hk⟩ := ih
    by_cases h : x.1 - x.2 + bestGain tail ≤ 0
    · refine ⟨0, Nat.zero_le _, ?_⟩
      rw [gain,bestGain]; omega
    · refine ⟨k+1, Nat.succ_le_succ le, ?_⟩
      rw [gain,bestGain,hk]; omega

theorem certified_splice (xs : Lane) :
    ∃ k, k ≤ xs.length ∧ splice xs k = displaced xs + bestGain xs ∧
      ∀ j, splice xs j ≤ splice xs k := by
  obtain ⟨k, le, hk⟩ := attainable xs
  refine ⟨k, le, ?_, ?_⟩
  · rw [add_prefix,hk]
  · intro j
    rw [add_prefix,add_prefix,hk]
    have := bounds xs j
    omega

theorem nonnegative (xs : Lane) : 0 ≤ bestGain xs := by
  cases xs with
  | nil => simp [bestGain]
  | cons x tail => rw [bestGain]; omega

/-- A left-to-right scan. Its state consists of a running difference and a maximum. -/
def advance (s x : Int × Int) :=
  let next := s.1 + (x.1 - x.2)
  (next, max s.2 next)

theorem running (xs : Lane) (a b : Int) (h : a ≤ b) :
    (xs.foldl advance (a,b)).2 = max b (a + bestGain xs) := by
  induction xs generalizing a b with
  | nil => simp [bestGain]; omega
  | cons x tail ih =>
    have pos := nonnegative tail
    have step := ih (a + (x.1 - x.2)) (max b (a + (x.1 - x.2))) (by omega)
    rw [List.foldl_cons,bestGain]
    simp only [advance] at *
    omega

theorem linear_pass (xs : Lane) :
    displaced xs + (xs.foldl advance (0,0)).2 = displaced xs + bestGain xs := by
  have eq := running xs 0 0 (by omega)
  have pos := nonnegative xs
  omega

/-- A single frozen answer cannot satisfy opposite requests for one physical page. -/
theorem blind_rejection {I A : Type} (policy : I → Option A)
    {x y : I} (same : x = y) (address : A) :
    policy x = some address → policy y ≠ none := by
  cases same
  intro yes
  rw [yes]
  simp

/-- A pair of regions must cover identical input pixels if the same address is returned. -/
theorem intact_copy {I A B : Type} (answer : I → A) (ink : A → B)
    {x y : I} (change : ink (answer x) ≠ ink (answer y)) :
    answer x ≠ answer y := by
  intro eq
  exact change (congrArg ink eq)

#print axioms add_prefix
#print axioms bounds
#print axioms attainable
#print axioms certified_splice
#print axioms nonnegative
#print axioms running
#print axioms linear_pass
#print axioms blind_rejection
#print axioms intact_copy

end EquiSymbol.InkAddress
