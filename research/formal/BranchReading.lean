import Mathlib.Data.Real.Basic
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! A common question and passage followed by isolated candidate readings.
Lists have arbitrary lengths. They hold actual hidden states, with position
and type added *locally* before the first layer. The tag is used only to
mask keys. Updates may be nonlinear, with arbitrary attention and residuals.
-/
namespace EquiSymbol.BranchReading

variable {I X : Type} [DecidableEq I]

def label (owner : Option I) (xs : List X) : List (Option I × X) :=
  xs.map (fun x => (owner, x))

def visible (who : Option I) : List (Option I × X) → List X
  | [] => []
  | (j,x) :: xs => if j = none ∨ j = who then x :: visible who xs else visible who xs

theorem visible_append (i : Option I) (x y : List (Option I × X)) :
    visible i (x ++ y) = visible i x ++ visible i y := by
  induction x with
  | nil => rfl
  | cons a xs ih =>
    obtain ⟨j,q⟩ := a
    by_cases h : j = none ∨ j = i <;> simp [visible, h, ih]

theorem visible_block (i j : Option I) (xs : List X) :
    visible i (label j xs) = if j = none ∨ j = i then xs else [] := by
  induction xs with
  | nil => simp [visible, label]
  | cons a xs ih =>
    change visible i ((j,a) :: label j xs) = _
    rw [visible, ih]
    by_cases h : j = none ∨ j = i <;> simp [h]

structure Book (I X : Type) where
  shared : List X
  alternatives : I → List X

def tails (x : Book I X) : List I → List (Option I × X)
  | [] => []
  | i :: order => label (some i) (x.alternatives i) ++ tails x order

def packed (x : Book I X) (order : List I) :=
  label none x.shared ++ tails x order

theorem common_tail (x : Book I X) (order : List I) :
    visible none (tails x order) = [] := by
  induction order with
  | nil => rfl
  | cons i rest ih =>
    change visible none (label (some i) _ ++ tails x rest) = []
    rw [visible_append, visible_block, ih]
    simp

theorem option_tail (x : Book I X) (order : List I) (i : I) (distinct : order.Nodup) :
    visible (some i) (tails x order) =
    if i ∈ order then x.alternatives i else [] := by
  induction order with
  | nil => simp [tails, visible]
  | cons j rest ih =>
    have h := List.nodup_cons.mp distinct
    change visible (some i) (label (some j) _ ++ tails x rest) = _
    rw [visible_append, visible_block, ih h.2]
    by_cases e : i = j
    · subst j
      simp [h.1]
    · simp [e, Ne.symm e]

theorem common_keys (x : Book I X) (order : List I) :
    visible none (packed x order) = x.shared := by
  rw [packed, visible_append, common_tail, visible_block]
  simp

theorem option_keys (x : Book I X) (order : List I) (i : I)
    (distinct : order.Nodup) (member : i ∈ order) :
    visible (some i) (packed x order) = x.shared ++ x.alternatives i := by
  rw [packed, visible_append, visible_block, option_tail x order i distinct]
  simp [member]

abbrev Atom (X : Type) := X → List X → X

def update (f : Atom X) (x : Book I X) (order : List I) : Book I X :=
  let bank := packed x order
  ⟨x.shared.map (fun q => f q (visible none bank)),
   fun i => (x.alternatives i).map (fun q => f q (visible (some i) bank))⟩

def extract (i : I) (x : Book I X) : List X × List X :=
  (x.shared, x.alternatives i)

def alone (f : Atom X) (z : List X × List X) : List X × List X :=
  (z.1.map (fun q => f q z.1), z.2.map (fun q => f q (z.1 ++ z.2)))

theorem one_layer (f : Atom X) (x : Book I X) (order : List I) (i : I)
    (distinct : order.Nodup) (member : i ∈ order) :
    extract i (update f x order) = alone f (extract i x) := by
  simp only [extract, update, alone, common_keys, option_keys x order i distinct member]

def read (layers : List (Atom X)) (x : Book I X) (order : List I) : Book I X :=
  layers.foldl (fun state f => update f state order) x

def repeatOne (layers : List (Atom X)) (z : List X × List X) :=
  layers.foldl (fun state f => alone f state) z

theorem all_layers (layers : List (Atom X)) (x : Book I X) (order : List I) (i : I)
    (distinct : order.Nodup) (member : i ∈ order) :
    extract i (read layers x order) = repeatOne layers (extract i x) := by
  induction layers generalizing x with
  | nil => rfl
  | cons f rest ih =>
    change extract i (read rest (update f x order) order) =
      repeatOne rest (alone f (extract i x))
    rw [ih, one_layer f x order i distinct member]

/-- Adding, deleting, changing or reordering all alternatives but one
preserves its entire sequence, provided its local positions are unchanged. -/
theorem independence (layers : List (Atom X)) (x y : Book I X)
    (a b : List I) (i j : I) (ha : a.Nodup) (hb : b.Nodup)
    (hi : i ∈ a) (hj : j ∈ b) (same : extract i x = extract j y) :
    extract i (read layers x a) = extract j (read layers y b) := by
  rw [all_layers layers x a i ha hi, all_layers layers y b j hb hj, same]

/-- The identical functions can be passed through *any* simultaneous loss
or differentiation operator. Real dropout masks must be coupled to use this. -/
theorem any_loss {W Y : Type} (layers : W → List (Atom X)) (x : W → Book I X)
    (a : List I) (ha : a.Nodup) (score : List X × List X → ℝ)
    (measure : (W → List ℝ) → Y) :
    measure (fun w => a.map (fun i => score (extract i (read (layers w) (x w) a)))) =
    measure (fun w => a.map (fun i => score (repeatOne (layers w) (extract i (x w))))) := by
  apply congrArg measure
  funext w
  apply List.map_congr_left
  intro i hi
  rw [all_layers (layers w) (x w) a i ha hi]

omit [DecidableEq I] in
theorem unique_winner (a b : I → ℝ) (i : I) (bound : ℝ)
    (close : ∀ j, |a j - b j| ≤ bound)
    (gap : ∀ j, j ≠ i → 2*bound < a i - a j) :
    ∀ j, j ≠ i → b j < b i := by
  intro j h
  linarith [(abs_le.mp (close i)).2, (abs_le.mp (close j)).1, gap j h]

open Finset

variable {J : Type}

/-- Exact difference in rectangular attention area for independently
unpadded branches. In the actual repeated batch padding can add more. -/
theorem area (s : Finset J) (w : J → ℝ) (p : ℝ) :
    (∑ i ∈ s, (p+w i)^2) - (p + ∑ i ∈ s, w i)^2 =
    ((s.card:ℝ)-1)*p^2 + (∑ i ∈ s, (w i)^2) - (∑ i ∈ s, w i)^2 := by
  have eq (i : J) : (p+w i)^2 = p^2 + (2*p)*w i + (w i)^2 := by ring
  simp_rw [eq, sum_add_distrib, sum_const, nsmul_eq_mul, ← mul_sum]
  ring

/-- Sufficient condition for strict arithmetic savings despite dense masking. -/
theorem area_savings (s : Finset J) (w : J → ℝ) (p : ℝ)
    (lengths : (∑ i ∈ s, w i)^2 < ((s.card:ℝ)-1)*p^2) :
    (p + ∑ i ∈ s, w i)^2 < ∑ i ∈ s, (p+w i)^2 := by
  have nonneg : 0 ≤ ∑ i ∈ s, (w i)^2 :=
    sum_nonneg fun i _ => sq_nonneg _
  linarith [area s w p]

end EquiSymbol.BranchReading
