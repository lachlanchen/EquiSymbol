import Mathlib.Data.List.Basic

/-!
A ballot is ordered. Abstentions occupy slots. Every tied maximum is
resolved by the first occurrence, so the output is a particular original
strip. The answer alphabet may be infinite.
-/
namespace EquiSymbol.CalculationPaths

variable {A : Type} [DecidableEq A]

/-- The rival receives a head start of `n` votes. -/
def Beats (h : List A) (w z : A) (n : Nat) : Prop :=
  h.count z + n < h.count w ∨
    (h.count z + n = h.count w ∧
      h.indexOf w < h.indexOf z)

def Safe (live : A → Prop) (h : List A) (w : A) (n : Nat) : Prop :=
  w ∈ h ∧ ∀ z : A, live z → z ≠ w → Beats h w z n

def Wins (live : A → Prop) (h : List A) (w : A) : Prop := Safe live h w 0

variable {live : A → Prop} {h : List A} {w z : A} {n : Nat}

theorem unique (lw : live w) (lz : live z) (hw : Wins live h w) (hz : Wins live h z) : w = z := by
  by_contra hne
  have a := hw.2 z lz (Ne.symm hne)
  have b := hz.2 w lw hne
  unfold Beats at a b
  omega

theorem first_order (hw : w ∈ h) (t : List A) :
    (h ++ t).indexOf w < (h ++ t).indexOf z ↔
    h.indexOf w < h.indexOf z := by
  rw [List.indexOf_append_of_mem hw]
  by_cases hz : z ∈ h
  · rw [List.indexOf_append_of_mem hz]
  rw [List.indexOf_append_of_not_mem hz, List.indexOf_eq_length.2 hz]
  have := List.indexOf_lt_length.2 hw
  omega

theorem fresh (hw : w ∈ h) (hz : z ∉ h) :
    Beats h w z n ↔ n ≤ h.count w := by
  unfold Beats
  rw [List.indexOf_eq_length.2 hz, List.count_eq_zero_of_not_mem hz]
  have := List.indexOf_lt_length.2 hw
  omega

theorem survives (ok : Safe live h w n) (t : List A) (len : t.length ≤ n) :
    Wins live (h ++ t) w := by
  refine ⟨List.mem_append_left t ok.1, fun z lz hz => ?_⟩
  have a := ok.2 z lz hz
  unfold Beats at a ⊢
  rw [List.count_append, List.count_append, first_order ok.1]
  have := List.count_le_length z t
  omega

/-- Giving all outstanding votes to a single rival is a sharp test. -/
theorem uniform_tail (lz : live z) (hw : w ∈ h) (hz : z ≠ w)
    (ok : Wins live (h ++ List.replicate n z) w) : Beats h w z n := by
  have a := ok.2 z lz hz
  unfold Beats at a
  rw [List.count_append, List.count_append, first_order hw,
      List.count_replicate_self, List.count_replicate] at a
  simpa [hz, Beats] using a

theorem sharp (hw : w ∈ h) :
    Safe live h w n ↔ ∀ t : List A, t.length = n → Wins live (h ++ t) w := by
  constructor
  · exact fun ok t len => survives ok t len.le
  · intro all
    exact ⟨hw, fun z lz hz => uniform_tail lz hw hz
      (all (List.replicate n z) (List.length_replicate ..))⟩

/-- The guarantee fixes the strip's address, including any erroneous steps. -/
theorem same_strip (lw : live w) (lz : live z) (ok : Safe live h w n) (t : List A) (len : t.length ≤ n)
    (selected : Wins live (h ++ t) z) :
    (h ++ t).indexOf z = h.indexOf w := by
  rw [unique lz lw selected (survives ok t len), List.indexOf_append_of_mem ok.1]

/-- On an open alphabet one comparison covers all fresh answers. -/
theorem finite_check (hw : w ∈ h) (more : ∃ z, live z ∧ z ∉ h) :
    Safe live h w n ↔ n ≤ h.count w ∧
      ∀ z ∈ h, live z → z ≠ w → Beats h w z n := by
  constructor
  · intro ok
    obtain ⟨z, lz, hz⟩ := more
    exact ⟨(fresh hw hz).mp (ok.2 z lz (fun e => hz (e.symm ▸ hw))),
      fun z _ => ok.2 z⟩
  · rintro ⟨bound, seen⟩
    refine ⟨hw, fun z lz diff => ?_⟩
    by_cases hz : z ∈ h
    · exact seen z hz lz diff
    exact (fresh hw hz).mpr bound

/-- A decision cannot become undecided when more strips arrive. -/
theorem persistent (ok : Safe live h w n) {k : Nat} (t : List A)
    (len : t.length + k = n) : Safe live (h ++ t) w k := by
  rw [sharp (List.mem_append_left t ok.1)]
  intro s hs
  rw [List.append_assoc]
  exact survives ok (t ++ s) (by rw [List.length_append, hs, len])

/-- All-invalid prefixes lack a certificate while slots remain. A fresh
    live answer can still win and move the output off strip zero. -/
theorem invalid_prefix (empty : ∀ z ∈ h, ¬live z) (pos : 0 < h.length)
    (lw : live w) (slots : 0 < n) :
    Wins live (h ++ List.replicate n w) w ∧
    0 < (h ++ List.replicate n w).indexOf w := by
  have hw : w ∉ h := fun m => empty w m lw
  constructor
  · refine ⟨List.mem_append_right h (List.mem_replicate.mpr ⟨slots.ne', rfl⟩),
      fun z lz diff => ?_⟩
    have hz : z ∉ h := fun m => empty z m lz
    unfold Beats
    left
    rw [List.count_append, List.count_append, List.count_eq_zero_of_not_mem hz,
        List.count_replicate_self, List.count_replicate]
    simpa [Ne.symm diff] using Nat.lt_of_lt_of_le slots (Nat.le_add_left n (h.count w))
  rw [List.indexOf_append_of_not_mem hw]
  omega

end EquiSymbol.CalculationPaths
