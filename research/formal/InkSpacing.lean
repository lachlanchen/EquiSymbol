import Mathlib.Data.Real.Basic

/-! Lossless deletion of blank side columns, optimal line breaking
    in the presence of obligatory cuts, and visual grid certificates.
    An element of α is an entire column of pixels, including alpha. -/

namespace EquiSymbol.InkSpacing

variable {α : Type*}

def restore (paper : α) (left right : ℕ) (keep : List α) :=
  List.replicate left paper ++ keep ++ List.replicate right paper

/-- Remove the side columns mechanically. For every factorisation
whose outside columns are paper, the cut of the witnessed length
returns the entire middle, including internal blanks. -/
def cut (left width : ℕ) (raw : List α) := (raw.drop left).take width

theorem cut_restore (paper : α) (left right : ℕ) (keep : List α) :
    cut left keep.length (restore paper left right keep) = keep := by
  unfold cut restore
  rw [List.append_assoc]
  have h : ∀ (l m : List α), (l ++ m).drop l.length = m := by
    intro l m
    induction l with
    | nil => simp
    | cons _ xs ih => simp [ih]
  have e := h (List.replicate left paper) (keep ++ List.replicate right paper)
  rw [List.length_replicate] at e
  rw [e]
  simp

theorem reversible (paper : α) (left right : ℕ) (keep raw : List α)
    (outside : raw = restore paper left right keep) :
    restore paper left right (cut left keep.length raw) = raw := by
  rw [outside, cut_restore]

/-- If two different columns get dropped under the same geometry, even a
perfect inverse of the rest of the page cannot recover both of them. -/
theorem cannot_hide_variation (paper ink : α) (hne : ink ≠ paper)
    (pref rest : List α) (candidate : List α) :
    ¬ (candidate = pref ++ (paper :: rest) ∧ candidate = pref ++ (ink :: rest)) := by
  rintro ⟨h,g⟩
  have e := h.symm.trans g
  simp at e
  exact hne e.symm

/-- A legal line joins two cut indices and has a positive cost. The
relation can forbid crossing a newline or exceeding the chosen width. -/
inductive Lines (edge : ℕ → ℕ → ℕ → Prop) : ℕ → ℕ → Prop
  | start : Lines edge 0 0
  | next {i j k h : ℕ} : Lines edge i h → edge i j k → Lines edge j (h + k)

/-- The certificate is local. The bound holds even for layouts attaining
a different optimum for a secondary typography criterion. -/
theorem height_bound {edge : ℕ → ℕ → ℕ → Prop} {n h : ℕ} (v : ℕ → ℕ)
    (initial : v 0 = 0)
    (step : ∀ i j k, edge i j k → v j ≤ v i + k)
    (p : Lines edge n h) : v n ≤ h := by
  induction p with
  | start => exact le_of_eq initial
  | next _ e ih => exact le_trans (step _ _ _ e) (Nat.add_le_add_right ih _)

/-- A short witness at each endpoint suffices to attain the bound. -/
theorem height_witness {edge : ℕ → ℕ → ℕ → Prop} (v : ℕ → ℕ) (n : ℕ)
    (initial : v 0 = 0)
    (tight : ∀ j, 0 < j → j ≤ n → ∃ i k, i < j ∧ edge i j k ∧ v j = v i + k) :
    Lines edge n (v n) := by
  suffices ∀ j, j ≤ n → Lines edge j (v j) from this n (le_refl _)
  intro j
  induction j using Nat.strong_induction_on with
  | h j ih =>
    intro hj
    by_cases hz : j = 0
    · rw [hz, initial]
      exact Lines.start
    obtain ⟨i,k,lt,e,t⟩ := tight j (by omega) hj
    rw [t]
    exact Lines.next (ih i (by omega) (by omega)) e

def padded (floor height : ℕ) : ℕ := max floor (height + 1)

/-- For a fixed grid width, a legal height certificate gives a patch
bound. The extra row pays the two half-patch margins. -/
theorem grid_bound {edge : ℕ → ℕ → ℕ → Prop} {n h : ℕ}
    (width floor rows : ℕ) (v : ℕ → ℕ) (initial : v 0 = 0)
    (step : ∀ i j k, edge i j k → v j ≤ v i + k)
    (p : Lines edge n h) (minrows : floor ≤ rows) (fit : h + 1 ≤ rows) :
    width * padded floor (v n) ≤ width * rows :=
  Nat.mul_le_mul_left width (max_le minrows
    (le_trans (Nat.add_le_add_right (height_bound v initial step p) 1) fit))

/-- If an attained budget is no greater than every lower certificate, no
repartition, including at a different allowed width, improves it. -/
theorem no_better_page (edge : ℕ → ℕ → ℕ → ℕ → Prop) (widthOK : ℕ → Prop)
    (floor : ℕ → ℕ) (v : ℕ → ℕ → ℕ) (n best w h r : ℕ)
    (init : ∀ c, widthOK c → v c 0 = 0)
    (steps : ∀ c, widthOK c → ∀ i j k, edge c i j k → v c j ≤ v c i + k)
    (selection : ∀ c, widthOK c → best ≤ c * padded (floor c) (v c n))
    (allowed : widthOK w) (line : Lines (edge w) n h)
    (budget : floor w ≤ r) (space : h + 1 ≤ r) : best ≤ w * r :=
  le_trans (selection w allowed)
    (grid_bound w (floor w) r (v w) (init w allowed) (steps w allowed) line budget space)

/-- Each line of the old layout has a new legal image at no greater height.
This is sufficient for a weak bound even with variable-height cells. -/
theorem transport_layout {old new : ℕ → ℕ → ℕ → Prop} {n h : ℕ}
    (move : ∀ i j k, old i j k → ∃ l, l ≤ k ∧ new i j l) (p : Lines old n h) :
    ∃ h', h' ≤ h ∧ Lines new n h' := by
  induction p with
  | start => exact ⟨0, le_refl _, Lines.start⟩
  | next _ e ih =>
    obtain ⟨a,u,s⟩ := ih
    obtain ⟨b,t,f⟩ := move _ _ _ e
    exact ⟨a+b, Nat.add_le_add u t, Lines.next s f⟩

/-- A two-pixel gutter may defeat the sufficient condition for full-bleed
marks. The budget must concern the whole line. -/
theorem gutter_test (used paper cells limit : ℕ) (legal : used ≤ limit)
    (has : paper ≤ used) :
    used - paper + 2 * (cells-1) ≤ limit ↔ 2 * (cells-1) ≤ paper + (limit-used) := by
  omega

theorem floor_obstruction {old new : ℕ} (a : old = 64) (b : 64 ≤ new) :
    ¬ new < old := by omega

end EquiSymbol.InkSpacing
