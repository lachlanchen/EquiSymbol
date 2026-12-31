import Std.Tactic

/-! A conditional visual computation with integer costs. The bound used here
is on the contribution of a second observation. It needs no assumption of
statistical independence, or of calibration of either predictor. -/

namespace EquiSymbol.LocalGlance

variable {I : Type}

def bounded (b : Nat) (r : I → Nat) := ∀ i, r i ≤ b

def keep (d : I → Nat) (a : I) (b : Nat) (i : I) :=
  i = a ∨ d i < d a + b

def beatsOld (d r : I → Nat) (a i : I) :=
  d i + r i < d a + r a

/-- This includes ties at the edge. The policy preserves a on a tie. -/
theorem excluded (d r : I → Nat) (a i : I) {b : Nat}
    (hr : bounded b r) (hout : ¬ keep d a b i) :
    d a + r a ≤ d i + r i := by
  have h : ¬ d i < d a + b := fun h => hout (Or.inr h)
  have := hr a
  omega

/-- No smaller window excluding some different candidate is justified
by this bound alone. The witness is an abstract bounded observation. -/
theorem can_overtake (d : I → Nat) (a i : I) (b : Nat) (h : i ≠ a) :
    (∃ r, bounded b r ∧ beatsOld d r a i) ↔ d i < d a + b := by
  constructor
  · rintro ⟨r,hr,hi⟩
    have := hr a
    unfold beatsOld at hi
    omega
  · intro hi
    letI := Classical.typeDecidableEq I
    refine ⟨fun j => if j = a then b else 0, ?_, ?_⟩
    · intro j
      by_cases e : j = a <;> simp [e]
    · simpa [beatsOld,h] using hi

/-- The runner-up margin is the sharp test for skipping the extra
observation entirely if that observation is otherwise unconstrained. -/
theorem safe_iff (d : I → Nat) (a : I) (b : Nat) :
    (∀ r, bounded b r → ∀ i, d a + r a ≤ d i + r i) ↔
    ∀ i, i ≠ a → d a + b ≤ d i := by
  constructor
  · intro h i hi
    apply Nat.le_of_not_lt
    intro hv
    obtain ⟨r,hr,hb⟩ := (can_overtake d a i b hi).mpr hv
    exact Nat.not_lt_of_le (h r hr i) hb
  · intro h r hr i
    by_cases e : i = a
    · subst i; exact Nat.le_refl _
    · have := h i e
      have := hr a
      omega

/-- Once the old label loses strictly, the sparse search preserves
the entire minimum set, even with multiple winning addresses. -/
theorem argmin_iff (d r : I → Nat) (a i : I) {b : Nat}
    (hr : bounded b r) (hi : beatsOld d r a i) :
    (∀ j, d i + r i ≤ d j + r j) ↔
    (keep d a b i ∧ ∀ j, keep d a b j → d i + r i ≤ d j + r j) := by
  constructor
  · intro h
    have hi' := hi
    unfold beatsOld at hi'
    have := hr a
    exact ⟨Or.inr (by omega),fun j _ => h j⟩
  · rintro ⟨_,h⟩ j
    by_cases hj : keep d a b j
    · exact h j hj
    · exact Nat.le_trans (Nat.le_of_lt hi) (excluded d r a j hr hj)

/-- In the remaining case the preferred old label wins both searches. -/
theorem retain_iff (d r : I → Nat) (a : I) {b : Nat} (hr : bounded b r) :
    (∀ j, d a + r a ≤ d j + r j) ↔
    ∀ j, keep d a b j → d a + r a ≤ d j + r j := by
  constructor
  · exact fun h j _ => h j
  · intro h j
    by_cases hj : keep d a b j
    · exact h j hj
    · exact excluded d r a j hr hj

/-- Stronger evidence need not mean more changes when costs saturate. -/
theorem two_switches :
    let total := fun (d s k : Nat) => d + min (s * k) 10
    total 0 8 0 < total 2 4 0 ∧
    total 2 4 1 < total 0 8 1 ∧
    total 0 8 2 ≤ total 2 4 2 := by decide

end EquiSymbol.LocalGlance
