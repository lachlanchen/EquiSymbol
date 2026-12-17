import Mathlib.Data.Fintype.BigOperators
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Ring

/-!
A boundary can be translated through blank columns without changing the
returned ink. Work at a fixed center and band. A ray's support is a set of
occupied columns in that band, with their absolute addresses. The hypotheses
of the product result concern the two independent side laws at that center.
-/

noncomputable section

namespace EquiSymbol.DrawingCuts
open Finset

def ray (active : Finset ℕ) (radius : ℕ) := active.filter (· ≤ radius)

theorem nested (active : Finset ℕ) {u v : ℕ} (h : u ≤ v) :
    ray active u ⊆ ray active v := by
  intro i e
  exact mem_filter.mpr ⟨(mem_filter.mp e).1, le_trans (mem_filter.mp e).2 h⟩

theorem count_identifies (active : Finset ℕ) (u v : ℕ) :
    (ray active u).card = (ray active v).card ↔ ray active u = ray active v := by
  constructor
  · intro e
    rcases le_total u v with h | h
    · exact eq_of_subset_of_card_le (nested active h) e.ge
    · exact (eq_of_subset_of_card_le (nested active h) e.le).symm
  · intro e
    rw [e]

theorem ink_equivalence (active : Finset ℕ) (u v : ℕ) :
    (ray active u).card = (ray active v).card ↔
      ∀ i ∈ active, (i ≤ u ↔ i ≤ v) := by
  rw [count_identifies]
  constructor
  · intro e i h
    have t : i ∈ ray active u ↔ i ∈ ray active v := by rw [e]
    simpa [ray,h] using t
  · intro h
    ext i
    by_cases k : i ∈ active
    · simp [ray,k,h i k]
    · simp [ray,k]

variable {L R : Type*} [Fintype L] [Fintype R]

def mass (score : L → ℝ) (count : L → ℕ) (i : ℕ) :=
  ∑ x, if count x = i then score x else 0

theorem mass_nonneg (s : L → ℝ) (c : L → ℕ) (i : ℕ) (h : ∀ x, 0 ≤ s x) :
    0 ≤ mass s c i := by
  apply sum_nonneg
  intro x _
  split
  · exact h x
  · exact le_rfl

def rectangle (p : L → ℝ) (q : R → ℝ) (a : L → ℕ) (b : R → ℕ) (i j : ℕ) :=
  ∑ x, ∑ y, if a x = i ∧ b y = j then p x * q y else 0

theorem factor (p : L → ℝ) (q : R → ℝ) (a : L → ℕ) (b : R → ℕ) (i j : ℕ) :
    rectangle p q a b i j = mass p a i * mass q b j := by
  unfold rectangle mass
  rw [sum_mul]
  apply sum_congr rfl
  intro x _
  rw [mul_sum]
  apply sum_congr rfl
  intro y _
  by_cases h : a x = i <;> by_cases k : b y = j <;> simp [h,k]

theorem optimal (p : L → ℝ) (q : R → ℝ) (a : L → ℕ) (b : R → ℕ) (i j : ℕ)
    (hp : ∀ x, 0 ≤ p x) (hq : ∀ x, 0 ≤ q x)
    (left : ∀ s, mass p a s ≤ mass p a i)
    (right : ∀ t, mass q b t ≤ mass q b j) (u v : ℕ) :
    rectangle p q a b u v ≤ rectangle p q a b i j := by
  rw [factor, factor]
  exact mul_le_mul (left u) (right v) (mass_nonneg _ _ _ hq) (mass_nonneg _ _ _ hp)

theorem rescale (p : L → ℝ) (a : L → ℕ) (i : ℕ) (z : ℝ) :
    mass (fun x => z * p x) a i = z * mass p a i := by
  unfold mass
  rw [mul_sum]
  apply sum_congr rfl
  intro x _
  by_cases h : a x = i <;> simp [h]

end EquiSymbol.DrawingCuts
