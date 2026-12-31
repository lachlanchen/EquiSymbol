import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.BigOperators.Intervals
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
A page contains n marks. A fitted local model covers widths 1 to w.
For wide intervals k numbers the last mark after dropping a prefix of
length w. A pair (i,k) denotes [i, k+w+1), and is legal iff i ≤ k < n-w.
Only the boundary where the local scoring rule ends is distinguished.
-/
noncomputable section
open Real Finset
namespace EquiSymbol.LongQuotes

variable (w : ℕ) (s e g r : ℕ → ℝ)

def paid (j : ℕ) := ∑ k ∈ range j, r (w+k)
def left (i : ℕ) := s i + g i + paid w r i
def right (k : ℕ) := e (w+k) - paid w r k
def wide (i k : ℕ) :=
  s i + g i + e (w+k) - ∑ t ∈ Ico i k, r (w+t)

theorem coordinates (i j n : ℕ) :
    (i+w < j ∧ j ≤ n) ↔ ∃ k, i ≤ k ∧ k < n-w ∧ j = w+k+1 := by
  constructor
  · intro h
    exact ⟨j-w-1, by omega, by omega, by omega⟩
  · rintro ⟨k, h, d, rfl⟩
    omega

theorem endpoints {i k : ℕ} (h : i ≤ k) :
    wide w s e g r i k = left w s g r i + right w e r k := by
  unfold wide left right paid
  rw [← sum_range_add_sum_Ico (fun t => r (w+t)) h]
  ring

/-- A direct sum over every legal start for every wide ending. -/
def enumeration (n : ℕ) :=
  ∑ k ∈ range (n-w), ∑ i ∈ range (k+1), exp (wide w s e g r i k)

def running (L : ℕ → ℝ) (j : ℕ) := ∑ i ∈ range j, exp (L i)

theorem step (L : ℕ → ℝ) (j : ℕ) :
    running L (j+1) = running L j + exp (L j) := by
  unfold running
  rw [sum_range_succ]

theorem total (n : ℕ) :
    enumeration w s e g r n =
      ∑ k ∈ range (n-w), running (left w s g r) (k+1) * exp (right w e r k) := by
  unfold enumeration running
  refine sum_congr rfl (fun k _ => ?_)
  rw [sum_mul]
  refine sum_congr rfl (fun i hi => ?_)
  have h := mem_range.mp hi
  rw [endpoints w s e g r (show i ≤ k by omega), exp_add]

theorem empty (n : ℕ) (h : n ≤ w) : enumeration w s e g r n = 0 := by
  simp [enumeration,Nat.sub_eq_zero_of_le h]

/-- The best for a given end is exactly a best prefix start.
    Ties on a column survive the transformation. -/
theorem start_order {i j k : ℕ} (hi : i ≤ k) (hj : j ≤ k) :
    wide w s e g r i k ≤ wide w s e g r j k ↔
    left w s g r i ≤ left w s g r j := by
  rw [endpoints w s e g r hi, endpoints w s e g r hj, add_le_add_iff_right]

theorem mode {n : ℕ} (best : ℕ → ℕ) (endKey : ℕ)
    (existsEnd : endKey < n-w)
    (legal : ∀ k, k < n-w → best k ≤ k)
    (bestStart : ∀ k, k < n-w → ∀ i, i ≤ k → left w s g r i ≤ left w s g r (best k))
    (winner : ∀ k, k < n-w →
        left w s g r (best k) + right w e r k ≤
        left w s g r (best endKey) + right w e r endKey) :
    best endKey ≤ endKey ∧ ∀ k, k < n-w → ∀ i, i ≤ k →
       wide w s e g r i k ≤ wide w s e g r (best endKey) endKey := by
  refine ⟨legal endKey existsEnd, ?_⟩
  intro k hk i hi
  rw [endpoints w s e g r hi, endpoints w s e g r (legal endKey existsEnd)]
  exact le_trans (add_le_add_right (bestStart k hk i hi) _) (winner k hk)

/-- Dividing by the same partition preserves the order between
    any two scores, including the local and the wide winners. -/
theorem competition (z a b : ℝ) (hz : 0 < z) :
    exp a / z ≤ exp b / z ↔ a ≤ b := by
  rw [div_le_div_right hz, exp_le_exp]

/-- Nonnegative rates can only charge for distance. -/
theorem charge (hr : ∀ t, 0 ≤ r t) (i k : ℕ) :
    wide w s e g r i k ≤ s i + g i + e (w+k) := by
  exact sub_le_self _ (sum_nonneg (fun t _ => hr (w+t)))

/-- Against a later start, the first start cannot reverse its ranking
    simply because a longer end was considered. -/
theorem cannot_switch {i j k m : ℕ}
    (hi : i ≤ k) (hj : j ≤ k) (hk : k ≤ m)
    (preference : wide w s e g r i k ≤ wide w s e g r j k) :
    wide w s e g r i m ≤ wide w s e g r j m := by
  exact (start_order w s e g r (hi.trans hk) (hj.trans hk)).mpr
    ((start_order w s e g r hi hj).mp preference)

end EquiSymbol.LongQuotes
