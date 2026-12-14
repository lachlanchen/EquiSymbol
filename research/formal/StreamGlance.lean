import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith

/-!
Two properties of the four-cell reader. Within-group edges describe one
possible route before accounting for the extra edges made by attention.
They do not assert nonzero influence in a particular fitted network.
-/

namespace EquiSymbol.Glance

def Slot (s i : ℕ) : ℕ × ℕ := ((i + s) / 4, (i + s) % 4)

theorem unpack (s i : ℕ) :
    4 * (Slot s i).1 + (Slot s i).2 - s = i := by
  simp only [Slot]
  omega

theorem no_collision (s i j : ℕ) (h : Slot s i = Slot s j) : i = j := by
  have a := unpack s i
  rw [h, unpack] at a
  exact a.symm

def Route (n s i j : ℕ) : Prop :=
  ∃ u < n, ∃ v < n, i / 4 = u / 4 ∧ (u + s) / 4 = (v + s) / 4 ∧ v / 4 = j / 4

theorem fixed (n i j : ℕ) (hi : i < n) (hj : j < n) :
    Route n 0 i j ↔ i / 4 = j / 4 := by
  constructor
  · rintro ⟨u, _, v, _, h, e, k⟩
    omega
  · exact fun h => ⟨i, hi, j, hj, rfl, h, rfl⟩

theorem shifted (n i j : ℕ) (hi : i < n) (hj : j < n) :
    Route n 2 i j ↔ i / 4 ≤ j / 4 + 1 ∧ j / 4 ≤ i / 4 + 1 := by
  constructor
  · rintro ⟨u, _, v, _, h, e, k⟩
    omega
  · intro h
    by_cases k : i / 4 = j / 4
    · exact ⟨i, hi, i, hi, rfl, rfl, k⟩
    by_cases g : i / 4 < j / 4
    · refine ⟨4 * (j / 4) - 1, ?_, 4 * (j / 4), ?_, ?_, ?_, ?_⟩ <;> omega
    · refine ⟨4 * (i / 4), ?_, 4 * (i / 4) - 1, ?_, ?_, ?_, ?_⟩ <;> omega

theorem neighbors (n i : ℕ) (h : i + 1 < n) : Route n 2 i (i + 1) := by
  rw [shifted n i _ (by omega) h]
  omega

/-- Two actual implementations may differ by a large constant. Only the
spread of the signed deviations can change the margin between intervals. -/
theorem stable {ι : Type} (s t : ι → ℝ) (winner : ι) (low high gap : ℝ)
    (ref : ∀ j, j ≠ winner → gap ≤ s winner - s j)
    (err : ∀ j, low ≤ t j - s j ∧ t j - s j ≤ high)
    (cert : high - low < gap) :
    ∀ j, j ≠ winner → t j < t winner := by
  intro j h
  linarith only [ref j h, (err winner).1, (err j).2, cert]

/-- There is no strict certificate at equality. -/
theorem sharp (x lo hi : ℝ) :
    (x + (hi - lo)) + lo = x + hi := by
  linarith

end EquiSymbol.Glance
