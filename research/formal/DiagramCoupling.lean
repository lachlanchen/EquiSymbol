import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
Four anonymous choices. No correctness assumption is made about the writer.
The finite experiment is a Graeco-Latin square augmented by its unused
coordinate. Exposure, symbol and place indices are independent in pairs.
-/

noncomputable section
namespace EquiSymbol.DiagramCoupling

inductive Four
  | a | b | c | d
  deriving DecidableEq

open Four

def mix : Four → Four → Four
  | a, i => i
  | b, a => b
  | b, b => a
  | b, c => d
  | b, d => c
  | c, a => c
  | c, b => d
  | c, c => a
  | c, d => b
  | d, a => d
  | d, b => c
  | d, c => b
  | d, d => a

def rotate : Four → Four
  | a => a
  | b => c
  | c => d
  | d => b

def zero : Four → Four := fun _ => a
def last (r : Four) := rotate (rotate r)

abbrev Sheet := Four → Four → ℝ
def avg (v : Four → ℝ) := (v a + v b + v c + v d) / 4
def center (z : Sheet) (r i : Four) := z r i - avg (z r)
def coord (f : Four → Four) (z : Sheet) (j : Four) :=
  avg (fun r => center z r (mix j (f r)))

theorem inverse (i r : Four) : mix (mix i r) r = i := by
  cases i <;> cases r <;> rfl

/-- A behaviour depending only on the pair of printed row and printed
    mark can exactly mimic an arbitrary dependence on option identity. -/
theorem confounded (v : Four → ℝ) :
    ∃ w : Four → Four → ℝ, ∀ r i, w (mix i r) (mix i (rotate r)) = v i := by
  refine ⟨fun x y => v (mix x (rotate (mix x y))), ?_⟩
  intro r i
  cases i <;> cases r <;> rfl

theorem locked (v b : Four → ℝ) (n : Four → Four → ℝ) (i : Four) :
    avg (fun r => v i + b r + n (mix i r) (mix i r)) =
      v i + avg b + avg (fun j => n j j) := by
  cases i <;> simp only [avg,mix] <;> ring

/-- The means on all four coordinates reconstruct every row-centred score. -/
theorem resolution (z : Sheet) (r i : Four) :
    center z r i = coord zero z i + coord id z (mix i r) +
        coord rotate z (mix i (rotate r)) + coord last z (mix i (last r)) := by
  cases r <;> cases i <;> simp only [coord,avg,center,zero,id,last,rotate,mix] <;> ring

def additive (v row mark shift : Four → ℝ) : Sheet :=
  fun r i => v i + row (mix i r) + mark (mix i (rotate r)) + shift r

theorem unmix (v row mark shift : Four → ℝ) (i : Four) :
    coord zero (additive v row mark shift) i = v i - avg v := by
  cases i <;> simp only [coord,avg,center,zero,additive,rotate,mix] <;> ring

theorem cancellation (v row mark shift : Four → ℝ) (t : Four) :
    coord last (additive v row mark shift) t = 0 := by
  cases t <;> simp only [coord,avg,center,additive,last,rotate,mix] <;> ring

def remaining (skip : Four) (u : Four → ℝ) : ℝ :=
  match skip with
  | a => u b + u c + u d
  | b => u a + u c + u d
  | c => u a + u b + u d
  | d => u a + u b + u c

theorem sum_all (skip : Four) (u : Four → ℝ) :
    remaining skip u + u skip = 4 * avg u := by
  cases skip <;> simp only [remaining,avg] <;> ring

def estimate (z : Sheet) (skip i : Four) :=
  (remaining skip (fun r => center z r i) -
    remaining skip (fun r => center z r (mix (mix i (last skip)) (last r)))) / 4

theorem error (z : Sheet) (skip i : Four) :
    estimate z skip i = coord zero z i - coord last z (mix i (last skip)) := by
  have h := sum_all skip (fun r => center z r (mix (mix i (last skip)) (last r)))
  have w := sum_all skip (fun r => center z r i)
  rw [inverse] at h
  simp only [coord,zero]
  have right (k : Four) : mix k a = k := by cases k <;> rfl
  simp only [right,estimate]
  linarith only [h,w]

theorem three (v row mark shift : Four → ℝ) (skip i : Four) :
    estimate (additive v row mark shift) skip i = v i - avg v := by
  rw [error,unmix,cancellation,sub_zero]

theorem stable (z : Sheet) (winner : Four) (lo hi : ℝ)
    (bounded : ∀ j, lo ≤ coord last z j ∧ coord last z j ≤ hi)
    (gap : ∀ j, j ≠ winner → hi - lo < coord zero z winner - coord zero z j)
    (skip other : Four) (ne : other ≠ winner) :
    estimate z skip other < estimate z skip winner := by
  rw [error,error]
  linarith only [gap other ne, (bounded (mix other (last skip))).1,
    (bounded (mix winner (last skip))).2]

end EquiSymbol.DiagramCoupling
