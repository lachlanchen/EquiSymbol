import Mathlib.Data.Real.Basic
import Mathlib.Algebra.Order.BigOperators.Ring.Finset

/-!
Recover lines of equal-pitch marks by the mass of ink they explain.
Then separate the decision to write an outline from the pigment of a
particular witness. No statement assumes what a shape means or that a
photograph in the wild necessarily has a unique registration.
-/
noncomputable section
namespace EquiSymbol.ReadingPaper

/-- For the registered scan, allow b i means that row i can start
the next supported band and that no ink occurs in [b,i).
End b means there is no uncovered ink at or below b. -/
inductive Cover (allow : ℕ → ℕ → Prop) (End : ℕ → Prop) : ℕ → List ℕ → Prop where
  | finish (b) : End b → Cover allow End b []
  | line (b i rows) : allow b i → Cover allow End (i+32) rows →
      Cover allow End b (i :: rows)

variable {allow : ℕ → ℕ → Prop} {End : ℕ → Prop} {b : ℕ} {rows : List ℕ}

theorem nonoverlap (h : Cover allow End b rows)
    (step : ∀ x y, allow x y → x ≤ y) :
    ∀ i ∈ rows, b ≤ i := by
  induction h with
  | finish => simp
  | line x y tail a _ ih =>
    intro i hi
    have xy := step x y a
    rcases List.mem_cons.mp hi with rfl | u
    · exact xy
    · have := ih i u
      omega

def mass (w : ℕ → ℕ) (path : List ℕ) := (path.map w).sum

theorem prefix_mass (w : ℕ → ℕ) (i : ℕ) (tail : List ℕ) :
    mass w (i :: tail) = w i + mass w tail := by
  simp [mass]

theorem upper (w v : ℕ → ℕ) (h : Cover allow End b rows)
    (bellman : ∀ x y, allow x y → w y + v (y+32) ≤ v x) :
    mass w rows ≤ v b := by
  induction h with
  | finish => exact Nat.zero_le _
  | line x y tail a _ ih =>
    rw [prefix_mass]
    have := bellman x y a
    omega

/-- Tightness is required only on the stated path. -/
theorem attainment (w v : ℕ → ℕ) (h : Cover
    (fun x y => allow x y ∧ w y + v (y+32) = v x)
    (fun x => End x ∧ v x = 0) b rows) :
    mass w rows = v b := by
  induction h with
  | finish _ t => exact t.2.symm
  | line x y tail a _ ih =>
    rw [prefix_mass,ih,a.2]

/-- A loose edge cannot occur in any maximizing cover. -/
theorem all_maxima_are_tight (w v : ℕ → ℕ) (h : Cover allow End b rows)
    (bellman : ∀ x y, allow x y → w y + v (y+32) ≤ v x)
    (eq : mass w rows = v b) :
    Cover (fun x y => allow x y ∧ w y + v (y+32) = v x)
      (fun x => End x ∧ v x = 0) b rows := by
  induction h with
  | finish _ t => exact .finish _ ⟨t,eq.symm⟩
  | line x y tail a h ih =>
    rw [prefix_mass] at eq
    have ht := upper w v h bellman
    have hx := bellman x y a
    exact .line _ _ _ ⟨a, by omega⟩ (ih (by omega))

variable {I S G R : Type*}

/-- Linear combinations of a bank and of individual copy masses are
pooled by the outcome, before resolving a physical copy. -/
def score (shape : G → S) (page : I → G) (indices : Finset I)
    (bank : S → ℝ) (weight : I → ℝ) (s : S) : ℝ := by
  classical
  exact bank s + ∑ i ∈ indices, if shape (page i) = s then weight i else 0

theorem colour_blind (shape : G → S) (left right : I → G)
    (same : ∀ i, shape (left i) = shape (right i)) (indices : Finset I)
    (bank : S → ℝ) (weight : I → ℝ) :
    score shape left indices bank weight = score shape right indices bank weight := by
  funext s
  unfold score
  congr 1
  apply Finset.sum_congr rfl
  intro i _
  by_cases h : shape (left i) = s
  · rw [if_pos h, if_pos ((same i).symm.trans h)]
  · rw [if_neg h, if_neg (fun u => h ((same i).trans u))]

/-- If positions and projected shapes coincide and the selector uses only
the projection and previous outlines, every subsequent decision coincides.
Stop symbols can be included in S. Histories are newest first. -/
def greedy (pick : (I → S) → List S → S) (page : I → S) : ℕ → List S
  | 0 => []
  | n+1 => let prev := greedy pick page n
           pick page prev :: prev

theorem all_prefixes (shape : G → S) (left right : I → G)
    (same : ∀ i, shape (left i) = shape (right i))
    (pick : (I → S) → List S → S) (n : ℕ) :
    greedy pick (shape ∘ left) n = greedy pick (shape ∘ right) n := by
  have h : shape ∘ left = shape ∘ right := funext same
  rw [h]

/-- A witness may change at every step, including changes between a
bank drawing and a source copy, with no change in the shape stream. -/
theorem readback (shape : G → S) (display : R → G) (selected : R → S)
    (trace : List R) (ok : ∀ t ∈ trace, shape (display t) = selected t) :
    (trace.map display).map shape = trace.map selected := by
  rw [List.map_map]
  exact List.map_congr_left (fun t h => ok t h)

end EquiSymbol.ReadingPaper
