import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring

/-! A writer may reuse local shapes without committing to a global character code. -/
namespace EquiSymbol.LocalAlphabet
noncomputable section

variable {P Q A B S : Type}

/-- Position in the distinct address book in order of first occurrence. -/
def locate [DecidableEq P] (p : P) : List P → ℕ
| [] => 0
| h :: r => if p = h then 0 else locate p r + 1

theorem address [DecidableEq P] [DecidableEq Q] (r : P → Q)
    (h : Function.Injective r) (p : P) (book : List P) :
    locate (r p) (book.map r) = locate p book := by
  induction book with
  | nil => rfl
  | cons a tail ih => simp [locate, h.eq_iff, ih]

/-- Ordinary runs are already segmented at the boundaries of the local items. -/
def codes [DecidableEq P] (book : List P) (request : List (A ⊕ P)) : List (A ⊕ ℕ) :=
  request.map (Sum.map id (fun x => locate x book))

theorem request_codes [DecidableEq P] [DecidableEq Q] (r : P → Q)
    (h : Function.Injective r) (book : List P) (request : List (A ⊕ P)) :
    codes (book.map r) (request.map (Sum.map id r)) = codes book request := by
  induction request with
  | nil => rfl
  | cons item tail ih =>
    cases item with
    | inl x =>
      change Sum.inl x :: codes _ _ = Sum.inl x :: codes _ _
      rw [ih]
    | inr p =>
      change Sum.inr (locate (r p) (book.map r)) :: codes _ _ =
        Sum.inr (locate p book) :: codes _ _
      rw [address r h, ih]

/-- At a written group the observer uses the image, before the next call. -/
def loop (next : S → Option A) (record : S → A → S)
    (draw : A → P) (read : P → A) : ℕ → S → List P
| 0, _ => []
| n+1, z =>
  match next z with
  | none => []
  | some a => draw a :: loop next record draw read n (record z (read (draw a)))

theorem transport (next : S → Option A) (record : S → A → S)
    (draw : A → P) (read : P → A) (r : P → Q) (read' : Q → A)
    (recover : ∀ a, read' (r (draw a)) = read (draw a)) (n : ℕ) (z : S) :
    loop next record (r ∘ draw) read' n z = (loop next record draw read n z).map r := by
  induction n generalizing z with
  | zero => rfl
  | succ n ih =>
    cases h : next z with
    | none => simp [loop, h]
    | some a => simp [loop, h, recover, ih]

theorem untouched (next : S → Option A) (record : S → A → S)
    (draw : A → P) (read : P → A) (r : P → Q) (read' : Q → A)
    (left : Function.LeftInverse read draw)
    (right : Function.LeftInverse read' (r ∘ draw)) (n : ℕ) (z : S) :
    loop next record (r ∘ draw) read' n z = (loop next record draw read n z).map r := by
  apply transport
  intro a
  exact (right a).trans (left a).symm

/-- Complete bitmaps must distinguish the recovered addresses. -/
theorem observability (draw : A → P) (read : P → A)
    (law : Function.LeftInverse read draw) : Function.Injective draw :=
  law.injective

open Finset

/-- Translation of a regular centered frame leaves all squared distances equal. -/
theorem equal_spacing {D : Type} (I : Finset D) (f g center : D → ℝ) (c s : ℝ)
    (ff : ∑ i ∈ I, f i ^ 2 = 1 - c) (gg : ∑ i ∈ I, g i ^ 2 = 1 - c)
    (fg : ∑ i ∈ I, f i * g i = -c) :
    ∑ i ∈ I, ((center i + s * f i) - (center i + s * g i))^2 = 2 * s^2 := by
  calc
    _ = ∑ i ∈ I, s^2 * (f i^2 + g i^2 - 2 * (f i * g i)) := by
      apply sum_congr rfl
      intro i _
      ring
    _ = 2 * s^2 := by
      rw [← mul_sum, sum_sub_distrib, sum_add_distrib, ← mul_sum, ff, gg, fg]
      ring

theorem identical_name_limit {D : Type} (action : D → A) (x y : D)
    (same : x = y) (a b : A) (different : a ≠ b) :
    ¬ (action x = a ∧ action y = b) := by
  rintro ⟨h, k⟩
  exact different (h.symm.trans ((congrArg action same).trans k))

end
end EquiSymbol.LocalAlphabet
