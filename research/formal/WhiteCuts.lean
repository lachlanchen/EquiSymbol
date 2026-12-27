import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith

/-! Gap selection on one projection. The candidate set is fixed after
mandatory packet splits. Saving four bytes per erased pixel and charging
one address per split gives an additive envelope cost. The quantile at
the last admitted positive saving is a certificate, including ties.
There is no assumption here that wire compression is additive. -/

open Finset
open scoped Classical
noncomputable section
namespace EquiSymbol.WhiteCuts

variable {I : Type}

def value (gain : I → ℝ) (take : Finset I) : ℝ := ∑ i ∈ take, gain i

def charge (gain : I → ℝ) (price : ℝ) (pool : Finset I) (cap : ℕ) : ℝ :=
  cap * price + ∑ i ∈ pool, max (gain i - price) 0

theorem feasible_le_charge (gain : I → ℝ) (cap : ℕ) (pool take : Finset I)
    (price : ℝ) (pos : 0 ≤ price) (sub : take ⊆ pool) (room : take.card ≤ cap) :
    value gain take ≤ charge gain price pool cap := by
  have unit : ∀ i, gain i ≤ price + max (gain i - price) 0 := by
    intro i
    linarith [le_max_left (gain i - price) (0 : ℝ)]
  have size : (take.card : ℝ) * price ≤ cap * price :=
    mul_le_mul_of_nonneg_right (Nat.cast_le.mpr room) pos
  have wide : (∑ i ∈ take, max (gain i - price) 0) ≤
      ∑ i ∈ pool, max (gain i - price) 0 :=
    sum_le_sum_of_subset_of_nonneg sub (by intros; exact le_max_right _ _)
  unfold value charge
  calc
    _ ≤ ∑ i ∈ take, (price + max (gain i - price) 0) :=
      sum_le_sum fun i _ => unit i
    _ = (take.card : ℝ) * price + ∑ i ∈ take, max (gain i - price) 0 := by
      rw [sum_add_distrib, sum_const, nsmul_eq_mul]
    _ ≤ _ := add_le_add size wide

theorem price_exact (gain : I → ℝ) (cap : ℕ) (pool keep : Finset I)
    (price : ℝ) (sub : keep ⊆ pool) (sat : keep.card = cap ∨ price = 0)
    (inside : ∀ i ∈ keep, price ≤ gain i)
    (outside : ∀ i ∈ pool, i ∉ keep → gain i ≤ price) :
    value gain keep = charge gain price pool cap := by
  have tail : (∑ i ∈ keep, max (gain i - price) 0) =
      ∑ i ∈ pool, max (gain i - price) 0 :=
    sum_subset sub fun i hi ni => max_eq_right (sub_nonpos.mpr (outside i hi ni))
  have size : (keep.card : ℝ) * price = cap * price := by
    rcases sat with h|h <;> simp [h]
  unfold value charge
  rw [← tail, ← size, ← nsmul_eq_mul, ← sum_const, ← sum_add_distrib]
  apply sum_congr rfl
  intro i hi
  rw [max_eq_left (sub_nonneg.mpr (inside i hi))]
  exact (add_sub_cancel _ _).symm

def saving (h : ℝ) (gap : I → ℝ) (i : I) : ℝ := 4 * h * gap i - 16

theorem optimal (h base : ℝ) (gap : I → ℝ) (cap : ℕ) (pool keep alt : Finset I)
    (price : ℝ) (pos : 0 ≤ price) (sub : keep ⊆ pool)
    (budget : keep.card ≤ cap) (sat : keep.card = cap ∨ price = 0)
    (inside : ∀ i ∈ keep, price ≤ saving h gap i)
    (outside : ∀ i ∈ pool, i ∉ keep → saving h gap i ≤ price)
    (legit : alt ⊆ pool) (bound : alt.card ≤ cap) :
    keep.card ≤ cap ∧ base - value (saving h gap) keep ≤ base - value (saving h gap) alt := by
  have equality := price_exact (saving h gap) cap pool keep price sub sat inside outside
  have upper := feasible_le_charge (saving h gap) cap pool alt price pos legit bound
  exact ⟨budget, sub_le_sub_left (upper.trans_eq equality.symm) base⟩

/-- A transmitted cover, even after trimming faint colour at the detector
threshold, must cover each non-paper sample with its *original* value. -/
theorem paint_exact {Pixel Sample : Type} (paper : Sample)
    (original : Pixel → Sample) (owner : Pixel → Option I) (mark : I → Pixel → Sample)
    (uncovered : ∀ p, owner p = none → original p = paper)
    (authentic : ∀ p i, owner p = some i → mark i p = original p) :
    (fun p => (owner p).elim paper (fun i => mark i p)) = original := by
  funext p
  cases e : owner p with
  | none => exact (uncovered p e).symm
  | some i => exact authentic p i e

end EquiSymbol.WhiteCuts
