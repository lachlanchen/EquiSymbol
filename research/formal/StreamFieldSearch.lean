import Mathlib.Data.ZMod.Basic
import Mathlib.Tactic.Ring

/-!
A certificate for the 223-symbol physical readout. The legal image addresses
form a subset of pairs. Direct replacements are always visited. Each remaining
address has scores from four fields. We only require monotonicity of each
addition in its two operands, without reassociation or distributivity.
-/
namespace EquiSymbol.FieldSearch

abbrev K := ZMod 223

/-- Inversion of all six coordinate pairs at a fixed image address.
The half used by the implementation is multiplication by 112 in K. -/
theorem six (a b : K) :
    let c := a + b
    let d := a + 2*b
    (a,b) = (a,b) ∧
    (a,c-a) = (a,b) ∧
    (a,112*(d-a)) = (a,b) ∧
    (c-b,b) = (a,b) ∧
    (d-2*b,b) = (a,b) ∧
    (2*c-d,d-c) = (a,b) := by
  have h : (112:K)*2 = 1 := by decide
  dsimp only
  refine ⟨rfl, ?_, ?_, ?_, ?_, ?_⟩
  · rw [add_sub_cancel_left]
  · rw [add_sub_cancel_left, ← mul_assoc, h, one_mul]
  · rw [add_sub_cancel_right]
  · rw [add_sub_cancel_right]
  · apply Prod.ext <;> dsimp only <;> ring

variable {A : Type*} [LinearOrder A]

abbrev Row (α : Type*) := Fin 4 → α

def total (add : A → A → A) (r : Row A) : A :=
  add (add (add (r 0) (r 1)) (r 2)) (r 3)

/-- Use precisely the same order for the bound and the candidate. -/
theorem total_mono (add : A → A → A)
    (step : ∀ {a b c d : A}, a ≤ b → c ≤ d → add a c ≤ add b d)
    {r s : Row A} (h : ∀ i, r i ≤ s i) :
    total add r ≤ total add s := by
  exact step (step (step (h 0) (h 1)) (h 2)) (h 3)

def bound (best low : Row A) (i : Fin 4) : Row A :=
  fun j => if j=i then best j else low j

/-- Outside the union of the six pair lists, at most one chosen
coordinate can occur. The rank after the cutoff may tie a chosen rank. -/
theorem omitted_bound (r best low : Row A) (high : Fin 4 → Prop)
    (ceiling : ∀ i, r i ≤ best i)
    (cut : ∀ i, ¬high i → r i ≤ low i)
    (single : ∀ i j, high i → high j → i=j) :
    ∃ i, ∀ j, r j ≤ bound best low i j := by
  have admit (i : Fin 4) (h : ∀ j, high j → j=i) :
      ∀ j, r j ≤ bound best low i j := by
    intro j
    unfold bound
    split
    · exact ceiling j
    · rename_i ne
      exact cut j (fun e => ne (h j e))
  by_cases ok : ∃ i, high i
  · obtain ⟨i,hi⟩ := ok
    exact ⟨i,admit i (fun j hj => single j i hj hi)⟩
  · exact ⟨0,admit 0 (fun j hj => False.elim (ok ⟨j,hj⟩))⟩

/-- No unseen address ties the incumbent. The proof uses no subtraction
of floating-point scores and needs no inequality separating adjacent ranks. -/
theorem strict (add : A → A → A)
    (step : ∀ {a b c d : A}, a ≤ b → c ≤ d → add a c ≤ add b d)
    (r best low : Row A) (high : Fin 4 → Prop)
    (ceiling : ∀ i, r i ≤ best i)
    (cut : ∀ i, ¬high i → r i ≤ low i)
    (single : ∀ i j, high i → high j → i=j)
    (incumbent : A) (pass : ∀ i, total add (bound best low i) < incumbent) :
    total add r < incumbent := by
  obtain ⟨i,h⟩ := omitted_bound r best low high ceiling cut single
  exact lt_of_le_of_lt (total_mono add step h) (pass i)

/-- All maxima, including ties, coincide. A deterministic choice by
address therefore also coincides. Direct rows can have arbitrary scores. -/
theorem all_maximizers {I : Type*} (seen : I → Prop) (score : I → A)
    (w : I) (hw : seen w)
    (outside : ∀ i, ¬seen i → score i < score w) (j : I) :
    (∀ i, score i ≤ score j) ↔
      (seen j ∧ ∀ i, seen i → score i ≤ score j) := by
  constructor
  · intro h
    refine ⟨?_, fun i _ => h i⟩
    by_contra n
    exact (not_lt_of_ge (h w)) (outside j n)
  · rintro ⟨_,h⟩ i
    by_cases v : seen i
    · exact h i v
    · exact le_trans (outside i v).le (h w hw)

end EquiSymbol.FieldSearch
