import Mathlib.Data.Real.Basic
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
Reading modes are decisions made before answering a question. Fix a sequence
of inputs and one precision. In particular the previous *user question* is
independent of the reading mode. A failed request terminates a sequence.

The stored probability distribution is the local focus, not the posterior
after applying the shift. This gives a two-state control problem even when
the page has thousands of possible starts. No independence of the rewards
from the current choice is assumed.
-/
noncomputable section
namespace EquiSymbol.ConditionalReading

variable {X P A : Type}

def write (focus : X → P) (x : X) (active : Bool) (_old : Option P) : Option P :=
  if active then some (focus x) else none

def output (joint : X → A) (motion : X → Option P → A)
    (x : X) (active : Bool) (state : Option P) : A :=
  if active then motion x state else joint x

/-- An incoming distribution cannot change the written state. -/
theorem reset_after_one (f : X → P) (x : X) (a : Bool) (p q : Option P) :
    write f x a p = write f x a q := rfl

/-- After any completed turn there are at most three local responses. -/
theorem three (f : X → P) (j : X → A) (m : X → Option P → A)
    (x y : X) (a b : Bool) (p : Option P) :
    output j m y b (write f x a p) =
      if b then (if a then m y (some (f x)) else m y none) else j y := by
  cases a <;> cases b <;> rfl

structure Turn where
  joint : ℝ
  enter : ℝ
  stay : ℝ

def earned (t : Turn) (prior active : Bool) : ℝ :=
  if active then (if prior then t.stay else t.enter) else t.joint

/-- The entire distinction from independent mode selection is an entry
penalty (possibly negative). -/
theorem entry_effect (t : Turn) (previous active : Bool) :
    earned t previous active =
      (if active then t.stay else t.joint) +
        (if active && !previous then t.enter - t.stay else 0) := by
  cases previous <;> cases active <;> simp [earned]

def path : List Turn → Bool → List Bool → ℝ
  | [], _, _ => 0
  | _ :: _, _, [] => 0
  | t :: rest, prev, a :: actions => earned t prev a + path rest a actions

/-- One right-to-left pass, two scalar values per turn. -/
def table : List Turn → Bool → ℝ
  | [], _ => 0
  | t :: rest, prev =>
      max (t.joint + table rest false) ((if prev then t.stay else t.enter) + table rest true)

/-- Keeping any longer history cannot raise the realized sum above this
value. The history may include externally chosen or label-informed decisions. -/
theorem upper (turns : List Turn) (start : Bool) (acts : List Bool)
    (h : acts.length = turns.length) :
    path turns start acts ≤ table turns start := by
  induction turns generalizing start acts with
  | nil => simp [path,table]
  | cons t rest ih =>
    cases acts with
    | nil => simp at h
    | cons a more =>
      have k := ih a more (by simpa using h)
      cases a
      · simp only [path,earned,Bool.false_eq_true,↓reduceIte,table]
        exact le_max_of_le_left (add_le_add_left k _)
      · simp only [path,earned,↓reduceIte,table]
        exact le_max_of_le_right (add_le_add_left k _)

/-- The bound is attained by a single consistent sequence. -/
theorem attained (turns : List Turn) (start : Bool) :
    ∃ acts, acts.length = turns.length ∧ path turns start acts = table turns start := by
  induction turns generalizing start with
  | nil => exact ⟨[], rfl, rfl⟩
  | cons t rest ih =>
    rcases ih false with ⟨left, hl, el⟩
    rcases ih true with ⟨right, hr, er⟩
    rcases le_total (t.joint + table rest false)
        ((if start then t.stay else t.enter) + table rest true) with h|h
    · exact ⟨true :: right, by simp [hr], by simp [path,earned,table,max_eq_right h,er]⟩
    · exact ⟨false :: left, by simp [hl], by simp [path,earned,table,max_eq_left h,el]⟩

def relaxed (turns : List Turn) : ℝ :=
  (turns.map (fun t => max t.joint (max t.enter t.stay))).sum

theorem relaxation (turns : List Turn) (prev : Bool) :
    table turns prev ≤ relaxed turns := by
  induction turns generalizing prev with
  | nil => simp [relaxed,table]
  | cons t rest ih =>
    have p : (if prev then t.stay else t.enter) ≤ max t.enter t.stay := by
      cases prev
      · exact le_max_left _ _
      · exact le_max_right _ _
    rw [table,show relaxed (t :: rest) = max t.joint (max t.enter t.stay) + relaxed rest
        by simp [relaxed]]
    exact max_le (add_le_add (le_max_left _ _) (ih false))
      (add_le_add (le_max_of_le_right p) (ih true))

/-- Taking a quote on the first turn cannot also install the first focus.
For the first turn stay and enter have the same reward. -/
theorem strict_relaxation :
    let xs : List Turn := [⟨1,0,0⟩,⟨0,0,1⟩]
    table xs false < relaxed xs := by
  have h : ¬ (1:ℝ) ≤ 0 := not_le_of_gt zero_lt_one
  simp [table,relaxed,max_def,h]

/-- Quantization of a difference around a learned base. The bound is
absolute and local to a block, and assumes nearest reconstruction in real
arithmetic before the final cast. -/
theorem block_bound (origin target peak code scale : ℝ)
    (step : 7 * scale = peak)
    (rounding : |code * scale - (target - origin)| ≤ scale / 2) :
    |origin + code * scale - target| ≤ peak / 14 := by
  rw [show origin + code * scale - target = code * scale - (target - origin) by ring]
  linarith

/-- With a fixed selector a weight change on Motion cannot alter Joint
readings or the decision path. A strict margin protects a within-mode choice. -/
theorem strict_margin {B : Type} (full compact : B → ℝ) (a b : B) (e : ℝ)
    (one : |compact a - full a| ≤ e) (two : |compact b - full b| ≤ e)
    (gap : 2 * e < full a - full b) : compact b < compact a := by
  linarith [(abs_le.mp one).1, (abs_le.mp two).2]

end EquiSymbol.ConditionalReading
