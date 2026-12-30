import Mathlib.Analysis.Calculus.Deriv.Basic
import Mathlib.Data.Fintype.Pi
import Mathlib.Data.List.OfFn
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.BigOperators.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Positivity
import Mathlib.Algebra.Order.BigOperators.Ring.Finset

/-!
The projected CTC alphabet may have many extra symbols and the code need only
be reversible on the blank and this transcript. All possible alignments have
the same length, even when the requested characters repeat. The missing mass
can be allocated arbitrarily on unused symbols.

For the camera's second decision the independent coordinates form a normalized
law of restricted expressivity. A second search result permits rounded scores
and gives the row-major witness, including ties.
-/
namespace EquiSymbol.FrameAlphabet
open Finset Filter Topology
noncomputable section

variable {A B : Type*} [DecidableEq A] [DecidableEq B] {n : ℕ}

def head (prev a blank : A) : List A :=
  if a = blank ∨ a = prev then [] else [a]

def collapse (blank prev : A) : List A → List A
  | [] => []
  | a :: as => head prev a blank ++ collapse blank a as

theorem used (b p x : A) (w : List A) (hx : x ∈ w) :
    x = b ∨ x = p ∨ x ∈ collapse b p w := by
  induction w generalizing p with
  | nil => simp at hx
  | cons a w ih =>
    have first : a = b ∨ a = p ∨ a ∈ collapse b p (a :: w) := by
      by_cases h : a = b ∨ a = p
      · exact h.imp_right Or.inl
      · exact Or.inr (Or.inr (by simp [collapse, head, h]))
    rcases List.mem_cons.mp hx with h|h
    · subst x
      exact first
    rcases ih a h with h'|h'|h'
    · exact Or.inl h'
    · subst x
      exact first
    · exact Or.inr (Or.inr (by rw [collapse]; exact List.mem_append.mpr (.inr h')))

theorem rename (b p : A) (f : A → B) (d : B → A)
    (hb : d (f b) = b) (hp : d (f p) = p)
    (w : List A) (all : ∀ x ∈ w, d (f x) = x) :
    collapse (f b) (f p) (w.map f) = (collapse b p w).map f := by
  induction w generalizing p with
  | nil => rfl
  | cons a w ih =>
    have ha := all a (by simp)
    have h : f a = f b ∨ f a = f p ↔ a = b ∨ a = p := by
      constructor
      · rintro (e|e)
        · exact .inl (ha.symm.trans ((congrArg d e).trans hb))
        · exact .inr (ha.symm.trans ((congrArg d e).trans hp))
      · exact Or.imp (congrArg f) (congrArg f)
    rw [List.map_cons, collapse, collapse, List.map_append,
        ih a ha (fun x hx => all x (List.mem_cons_of_mem a hx))]
    simp only [head,h]
    split <;> rfl

def InverseOn (b : A) (y : List A) (f : A → B) (d : B → A) : Prop :=
  ∀ x, x = b ∨ x ∈ y → d (f x) = x

omit [DecidableEq A] [DecidableEq B] in
theorem reverse_code {b : A} {y : List A} {f : A → B} {d : B → A}
    (h : InverseOn b y f d) : InverseOn (f b) (y.map f) d f := by
  intro z hz
  rcases hz with rfl|hz
  · rw [h b (.inl rfl)]
  rcases List.mem_map.mp hz with ⟨x,hx,rfl⟩
  rw [h x (.inr hx)]

variable [Fintype A] [Fintype B]

def paths (n : ℕ) (b : A) (y : List A) :=
  (univ : Finset (Fin n → A)).filter fun p => collapse b b (List.ofFn p) = y

theorem step {b : A} {y : List A} {w : Fin n → A} (hw : w ∈ paths n b y)
    (i : Fin n) : w i = b ∨ w i ∈ y := by
  have m : w i ∈ List.ofFn w := (List.mem_ofFn w _).mpr ⟨i,rfl⟩
  rw [← (mem_filter.mp hw).2]
  exact or_iff_not_imp_left.mpr fun h => ((used b b _ _ m).resolve_left h).resolve_left h

theorem transport {b : A} {y : List A} {f : A → B} {d : B → A}
    (h : InverseOn b y f d) {w : Fin n → A} (hw : w ∈ paths n b y) :
    f ∘ w ∈ paths n (f b) (y.map f) := by
  have hb := h b (Or.inl rfl)
  refine mem_filter.mpr ⟨mem_univ _,?_⟩
  rw [← List.map_ofFn, rename b b f d hb hb, (mem_filter.mp hw).2]
  exact List.forall_mem_ofFn_iff.mpr fun i => h _ (step hw i)

omit [DecidableEq B] [Fintype B] in
theorem round_trip {b : A} {y : List A} {f : A → B} {d : B → A}
    (h : InverseOn b y f d) {w : Fin n → A} (hw : w ∈ paths n b y) :
    d ∘ f ∘ w = w := by
  funext i
  exact h (w i) (step hw i)

def mass (b : A) (y : List A) (P : Fin n → A → ℝ) :=
  ∑ w ∈ paths n b y, ∏ i, P i (w i)

theorem scale {b : A} {y : List A} {f : A → B} {d : B → A}
    (h : InverseOn b y f d) (P : Fin n → A → ℝ) (Q : Fin n → B → ℝ) (c : ℝ)
    (agree : ∀ i x, x = b ∨ x ∈ y → Q i (f x) = c * P i x) :
    mass (f b) (y.map f) Q = c^n * mass b y P := by
  have inv : (y.map f).map d = y := by
    rw [List.map_map]
    exact List.map_congr_left (g := id) (fun x hx => h x (.inr hx)) |>.trans (List.map_id _)
  unfold mass
  rw [Finset.mul_sum]
  symm
  refine sum_bij' (fun w _ => f ∘ w) (fun w _ => d ∘ w)
    (fun _ hw => transport h hw) ?_ (fun _ hw => round_trip h hw)
    (fun _ hw => round_trip (reverse_code h) hw) ?_
  · intro w hw
    have t := transport (reverse_code h) hw
    rwa [inv,h b (.inl rfl)] at t
  · intro w hw
    have eq : ∀ i, Q i ((f ∘ w) i) = c * P i (w i) := fun i => agree i _ (step hw i)
    simp only [eq, prod_mul_distrib, prod_const, card_univ, Fintype.card_fin]

theorem exact_loss {b : A} {y : List A} {f : A → B} {d : B → A}
    (h : InverseOn b y f d) (P : Fin n → A → ℝ) (Q : Fin n → B → ℝ)
    (agree : ∀ i x, x = b ∨ x ∈ y → Q i (f x) = (2:ℝ)⁻¹ * P i x)
    (positive : 0 < mass b y P) :
    -Real.log (mass (f b) (y.map f) Q) - n * Real.log 2 = -Real.log (mass b y P) := by
  rw [scale h P Q _ agree, Real.log_mul (by positivity) positive.ne',
      Real.log_pow, Real.log_inv]
  ring

/-- Every directional derivative of the uncompressed negative log likelihood
can be reused for the corrected objective. Only a neighbourhood is needed. -/
theorem derivative {b : A} {y : List A} {f : A → B} {d : B → A}
    (h : InverseOn b y f d) (P : ℝ → Fin n → A → ℝ) (Q : ℝ → Fin n → B → ℝ)
    (agree : ∀ t i x, x = b ∨ x ∈ y → Q t i (f x) = (2:ℝ)⁻¹ * P t i x)
    {x v : ℝ} (positive : ∀ᶠ t in nhds x, 0 < mass b y (P t))
    (hd : HasDerivAt (fun t => -Real.log (mass b y (P t))) v x) :
    HasDerivAt (fun t => -Real.log (mass (f b) (y.map f) (Q t)) - n * Real.log 2) v x := by
  apply hd.congr_of_eventuallyEq
  exact positive.mono fun t ht => exact_loss h (P t) (Q t) (agree t) ht

omit [DecidableEq A] in
theorem slack (p : A → ℝ) (s : Finset A) (pos : ∀ a, 0 ≤ p a) (total : ∑ a, p a = 1) :
    (1:ℝ)/2 ≤ 1 - ∑ a ∈ s, (2:ℝ)⁻¹ * p a := by
  have small : ∑ a ∈ s, p a ≤ 1 := total ▸
    sum_le_sum_of_subset_of_nonneg (subset_univ s) (fun x _ _ => pos x)
  rw [← mul_sum]
  linarith

omit [DecidableEq A] [DecidableEq B] in
theorem product_total (p : A → ℝ) (q : B → ℝ) (hp : ∑ i, p i = 1) (hq : ∑ j, q j = 1) :
    ∑ i, ∑ j, p i * q j = 1 := by
  simp only [← mul_sum, hq, mul_one, hp]

omit [DecidableEq A] [DecidableEq B] [Fintype A] [Fintype B] in
theorem rank_one (p : A → ℝ) (q : B → ℝ) (a b : A) (c d : B) :
    (p a * q c) * (p b * q d) = (p a * q d) * (p b * q c) := by
  ring

/-- A monotonically rounded kernel can turn a strict local comparison into a tie.
First choose a maximizing row against a best column, then the first maximizer
in that row. The result has the same row-major address as exhaustive search. -/
theorem first_pair {r s : ℕ} {D : Type*} [LinearOrder D]
    (F : Fin r → Fin s → D) (top : Fin s)
    (dom : ∀ i j, F i j ≤ F i top)
    (a : Fin r) (b : Fin s)
    (peak : ∀ i, F i top ≤ F a top)
    (earlier : ∀ i, i < a → F i top < F a top)
    (best : ∀ j, F a j ≤ F a b)
    (left : ∀ j, j < b → F a j < F a b) :
    (∀ i j, F i j ≤ F a b) ∧
    (∀ i j, F i j = F a b → a < i ∨ (i = a ∧ b ≤ j)) := by
  have lt : ∀ i, i < a → ∀ j, F i j < F a b :=
    fun i hi j => lt_of_le_of_lt (dom i j) (lt_of_lt_of_le (earlier i hi) (best top))
  refine ⟨fun i j => (dom i j).trans ((peak i).trans (best top)),?_⟩
  intro i j equal
  rcases lt_trichotomy i a with u|rfl|v
  · exact False.elim ((lt i u j).ne equal)
  · exact Or.inr ⟨rfl,le_of_not_gt fun h => (left j h).ne equal⟩
  · exact Or.inl v

end
end EquiSymbol.FrameAlphabet
