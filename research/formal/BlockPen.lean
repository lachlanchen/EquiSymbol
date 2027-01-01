import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
A local test of a blockwise visual writer. Bounds concern the integer sums
and ideal dequantized linear maps. Machine rounding after a block is a
separate error. Agreement only along a common history is needed.
-/

namespace EquiSymbol.BlockPen

variable {ι : Type}

/-- This bound covers every node of a sum tree on any disjoint subset
    of a row, including the signed SIMD lane reductions. -/
theorem signed_safe (s : Finset ι) (n : s.card ≤ 2048)
    (w x : ι → ℤ) (hw : ∀ i ∈ s, |w i| ≤ 127)
    (hx : ∀ i ∈ s, |x i| ≤ 8191) :
    |∑ i ∈ s, w i * x i| < 2147483648 := by
  have h : (s.card : ℤ) ≤ 2048 := by exact_mod_cast n
  calc
    _ ≤ ∑ i ∈ s, |w i * x i| := Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ _ ∈ s, (127:ℤ) * 8191 := by
      refine Finset.sum_le_sum fun i hi => ?_
      rw [abs_mul]
      exact mul_le_mul (hw i hi) (hx i hi) (abs_nonneg _) (by decide)
    _ = (s.card : ℤ) * (127 * 8191) := by simp
    _ < _ := by linarith only [h]

/-- A weight scale per block and a shared activation scale are compatible
    with exact accumulation inside a block. -/
theorem one_scale (s : Finset ι) (w x : ι → ℝ) (u v : ℝ) :
    (∑ i ∈ s, (w i * u) * (x i * v)) = ((∑ i ∈ s, w i * x i) * u) * v := by
  rw [Finset.sum_mul, Finset.sum_mul]
  exact Finset.sum_congr rfl (fun _ _ => by ring)

noncomputable section
def dot (s : Finset ι) (w x : ι → ℝ) := ∑ i ∈ s, w i * x i

def budget (s : Finset ι) (w x u v : ι → ℝ) :=
  ∑ i ∈ s, (|w i - u i| * |x i| + |u i| * |x i - v i|)

/-- Use actual reconstructed coefficients. No assumption on a tie rule,
    scale roundoff, or a positive norm is needed. -/
theorem row_error (s : Finset ι) (w x u v : ι → ℝ) :
    |dot s w x - dot s u v| ≤ budget s w x u v := by
  unfold dot budget
  rw [← Finset.sum_sub_distrib]
  refine le_trans (Finset.abs_sum_le_sum_abs _ _) (Finset.sum_le_sum fun i _ => ?_)
  rw [show w i*x i-u i*v i=(w i-u i)*x i+u i*(x i-v i) by ring]
  simpa only [abs_mul] using abs_add ((w i-u i)*x i) (u i*(x i-v i))

theorem machine_error (s : Finset ι) (w x u v : ι → ℝ)
    (a b E : ℝ) (bound : |(a-dot s w x)-(b-dot s u v)| ≤ E) :
    |a-b| ≤ budget s w x u v + E := by
  apply abs_le.mpr
  obtain ⟨j,k⟩ := abs_le.mp (row_error s w x u v)
  obtain ⟨l,m⟩ := abs_le.mp bound
  constructor <;> linarith

variable {A : Type}

/-- A class-dependent bound, applicable also to the stop class. -/
theorem order (ref approx err : A → ℝ) (best : A)
    (h : ∀ a, |ref a - approx a| ≤ err a)
    (sep : ∀ a, a ≠ best → err best + err a < ref best - ref a) :
    ∀ a, a ≠ best → approx a < approx best := by
  intro a hn
  have z := sep a hn
  have i := (abs_le.mp (h best)).2
  have j := (abs_le.mp (h a)).1
  linarith

/-- The prefix can stand for the physical stream, with both caches
    reconstructed from it. A stop consumes a decision but adds no image. -/
def run (choose : List A → Option A) : ℕ → List A → List A × Bool
  | 0, p => (p, false)
  | n+1, p =>
    match choose p with
    | none => (p, true)
    | some a => run choose n (a::p)

def shared (f g : List A → Option A) : ℕ → List A → Prop
  | 0, _ => True
  | n+1, p => f p = g p ∧
    ∀ a, f p = some a → shared f g n (a::p)

theorem same_output (f g : List A → Option A) (n : ℕ) (p : List A)
    (agree : shared f g n p) :
    run f n p = run g n p := by
  induction n generalizing p with
  | zero => rfl
  | succ n ih =>
    rw [shared] at agree
    rw [run, run, ← agree.1]
    cases e : f p with
    | none => rfl
    | some a => exact ih _ (agree.2 a e)

end

end EquiSymbol.BlockPen
