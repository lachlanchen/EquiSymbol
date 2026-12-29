import Mathlib.Data.Real.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.BigOperators.Ring
import Mathlib.Data.Real.Archimedean
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! Group equal visible strings across windows. Positions at different windows
or different starts always remain distinct even when the strings overlap.
A common continuation has a single width. A maximum across widths at a start
therefore gives an upper bound, not a heuristic for ranking the true answers. -/
namespace EquiSymbol.ReadingAgreement
open Finset
open scoped Classical
noncomputable section
variable {I A B : Type}

/-- Enumerating strings is unnecessary in the pruned branch. -/
theorem prefix_bound (starts : Finset I) (routes : Finset A)
    (nonempty : routes.Nonempty) (left : A → I)
    (inside : ∀ a ∈ routes, left a ∈ starts)
    (one : Set.InjOn left (↑routes : Set A)) (weight : A → ℝ)
    (upper : I → ℝ) (nonneg : ∀ i ∈ starts, 0 ≤ upper i)
    (scale : ℝ) (strict : ∀ a ∈ routes, scale * weight a < upper (left a)) :
    scale * ∑ a ∈ routes, weight a < ∑ i ∈ starts, upper i := by
  rw [Finset.mul_sum]
  have pointwise := sum_lt_sum_of_nonempty nonempty strict
  have small : routes.image left ⊆ starts := by
    intro i hi
    obtain ⟨a, ha, rfl⟩ := mem_image.mp hi
    exact inside a ha
  have total := sum_le_sum_of_subset_of_nonneg small (fun i hi _ => nonneg i hi)
  rw [sum_image one] at total
  exact pointwise.trans_le total

/-- The two numerical bounds can meet at an integer and still separate the
    corresponding true masses. The extra unit for each start is essential. -/
theorem rounded_prune (starts : Finset I) (routes : Finset A)
    (nonempty : routes.Nonempty) (left : A → I)
    (inside : ∀ a ∈ routes, left a ∈ starts)
    (one : Set.InjOn left (↑routes : Set A)) (weight : A → ℝ)
    (peak : I → ℝ) (majorizes : ∀ a ∈ routes, weight a ≤ peak (left a))
    (nonneg : ∀ i ∈ starts, 0 ≤ peak i)
    (scale lower best : ℝ) (positive : 0 < scale)
    (cert : (∑ i ∈ starts, (((⌊scale * peak i⌋ : ℤ) : ℝ) + 1)) ≤ lower)
    (valid : lower ≤ scale * best) :
    ∑ a ∈ routes, weight a < best := by
  let cap := fun i => ((⌊scale * peak i⌋ : ℤ) : ℝ) + 1
  have least (i) : scale * peak i < cap i := Int.lt_floor_add_one _
  have above (i) (hi : i ∈ starts) : 0 ≤ cap i :=
    (mul_nonneg positive.le (nonneg i hi)).trans (least i).le
  have strict (a) (ha : a ∈ routes) : scale * weight a < cap (left a) :=
    (mul_le_mul_of_nonneg_left (majorizes a ha) positive.le).trans_lt (least _)
  apply lt_of_mul_lt_mul_left _ positive.le
  exact (prefix_bound starts routes nonempty left inside one weight cap above scale strict).trans_le
    (cert.trans valid)

/-- A common output has one width even if its first glyph occurs repeatedly.
    A physical start consists of its window and its offset within that window. -/
theorem one_start (s : Finset (I × ℕ)) (w : ℕ)
    (eq : ∀ a ∈ s, a.2 = w) :
    Set.InjOn Prod.fst (↑s : Set (I × ℕ)) := by
  intro x hx y hy same
  exact Prod.ext same ((eq x hx).trans (eq y hy).symm)

theorem floor_lower (s : Finset A) (p : A → ℝ) (scale : ℝ) :
    ∑ i ∈ s, ((⌊scale * p i⌋ : ℤ) : ℝ) ≤ scale * ∑ i ∈ s, p i := by
  rw [mul_sum]
  exact sum_le_sum (fun i _ => Int.floor_le _)

/-- A certificate against any witnessed answer preserves the whole argmax set,
    even if several replies are tied or the witness is later superseded. -/
theorem complete (fullSet kept : Finset B) (p : B → ℝ)
    (sub : kept ⊆ fullSet) (a : B) (ha : a ∈ kept)
    (omitted : ∀ b ∈ fullSet, b ∉ kept → p b < p a) :
    fullSet.filter (fun b => ∀ c ∈ fullSet, p c ≤ p b) =
    kept.filter (fun b => ∀ c ∈ kept, p c ≤ p b) := by
  ext x
  simp only [mem_filter]
  constructor
  · rintro ⟨hx,h⟩
    refine ⟨?_, fun c hc => h c (sub hc)⟩
    by_contra ho
    exact (omitted x hx ho).not_le (h a (sub ha))
  · rintro ⟨hx,h⟩
    refine ⟨sub hx, fun c hc => ?_⟩
    by_cases he : c ∈ kept
    · exact h c he
    · exact (omitted c hc he).le.trans (h a ha)

/-- Under a calibrated law, predicting the most probable *visible string*
    and accepting exactly above 1/2 maximizes +1, 0, −1 utility. Actual model
    probabilities may be badly calibrated, which motivates held checks. -/
def gain (p : B → ℝ) : Option B → ℝ
  | none => 0
  | some b => 2 * p b - 1

theorem utility (p : B → ℝ) (best : B) (lead : ∀ b, p b ≤ p best)
    (other : Option B) :
    gain p other ≤ gain p (if 1/2 < p best then some best else none) := by
  by_cases h : 1/2 < p best
  · rw [if_pos h]
    cases other with
    | none => simp only [gain]; linarith
    | some x => simp only [gain]; linarith [lead x]
  · rw [if_neg h]
    cases other with
    | none => exact le_rfl
    | some x => simp only [gain]; linarith [lead x]

end
end EquiSymbol.ReadingAgreement
