import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Algebra.BigOperators.Ring
import Mathlib.Tactic.Ring

/-! Pairs of ink samples, digital shears and cut provenance.
The profile score smooths every sample over two adjacent rows.
Counting common rows explains the one-row tolerance. -/

namespace EquiSymbol.InclinedPrint

open Finset

def sample (x r : ℤ) : ℤ := if r = x ∨ r = x + 1 then 1 else 0
def shared (x y : ℤ) : ℤ := sample y x + sample y (x + 1)

theorem intersection (x y : ℤ) (B : Finset ℤ)
    (h : x ∈ B) (k : x + 1 ∈ B) :
    ∑ r ∈ B, sample x r * sample y r = shared x y := by
  have present (r : ℤ) :
      sample x r * sample y r =
      (if r = x then sample y r else 0) + (if r = x + 1 then sample y r else 0) := by
    by_cases a : r = x
    · have b : r ≠ x+1 := by omega
      simp [sample,a,b]
    · by_cases b : r = x + 1 <;> simp only [sample, a, b] <;> simp
  simp_rw [present]
  simp [sum_add_distrib, h, k, shared]

theorem weight (x y : ℤ) :
    shared x y =
      if x = y then 2 else if x = y + 1 ∨ y = x + 1 then 1 else 0 := by
  unfold shared sample
  split_ifs <;> omega

def score {n : ℕ} (B : Finset ℤ) (y : Fin n → ℤ) : ℤ :=
  ∑ r ∈ B, (∑ i, sample (y i) r)^2

theorem pair_score {n : ℕ} (B : Finset ℤ) (y : Fin n → ℤ)
    (h : ∀ i, y i ∈ B ∧ y i + 1 ∈ B) :
    score B y = ∑ i, ∑ j, shared (y i) (y j) := by
  unfold score
  simp_rw [sq, Finset.sum_mul, Finset.mul_sum]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl ?_
  intro i _
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun j _ => intersection (y i) (y j) B (h i).1 (h i).2

theorem best_alignment {n : ℕ} (B : Finset ℤ) (y : Fin n → ℤ)
    (h : ∀ i, y i ∈ B ∧ y i + 1 ∈ B) (r : ℤ)
    (k : r ∈ B ∧ r+1 ∈ B) :
    score B y ≤ score B (fun _ : Fin n => r) := by
  rw [pair_score _ _ h, pair_score _ _ (fun _ => k)]
  refine Finset.sum_le_sum fun i _ => Finset.sum_le_sum fun j _ => ?_
  rw [weight,weight]
  split_ifs <;> omega

def lift (s : ℤ → ℤ) (p : ℤ × ℤ) := (p.1, p.2 + s p.1)
def undo (s : ℤ → ℤ) (q : ℤ × ℤ) := (q.1, q.2 - s q.1)

theorem restore (s : ℤ → ℤ) (p : ℤ × ℤ) : undo s (lift s p) = p := by
  simp [lift, undo]

theorem distinct (s : ℤ → ℤ) : Function.Injective (lift s) :=
  Function.LeftInverse.injective (restore s)

theorem padded {y shift height radius : ℤ} (y0 : 0 ≤ y)
    (y1 : y < height) (lo : 0 ≤ shift) (hi : shift ≤ radius) :
    0 ≤ y + shift ∧ y + shift < height + radius := by omega

/-- A crop is half open at bottom and includes its first row.
The interval also clips to the original image. -/
theorem contains {a b v h y lo hi : ℤ}
    (p : 0 ≤ y) (q : y < h) (g : lo ≤ v) (f : v ≤ hi)
    (u : a ≤ y+v) (z : y+v < b) :
    max 0 (a-hi) ≤ y ∧ y < min h (b-lo) := by omega

/-- This envelope is the smallest one for the full unpadded inverse strip.
Both extreme shifts must be attained, for instance at the end columns. -/
theorem tight {a b lo hi l r : ℤ} (valid : a < b)
    (left : ∀ y : ℤ, a ≤ y+hi → y+hi < b → l ≤ y)
    (right : ∀ y : ℤ, a ≤ y+lo → y+lo < b → y < r) :
    l ≤ a-hi ∧ b-lo ≤ r := by
  have w := left (a-hi) (by omega) (by omega)
  have z := right (b-lo-1) (by omega) (by omega)
  omega

end EquiSymbol.InclinedPrint
