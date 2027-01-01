import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
The physical glyph is visible before feedback. The stop is distinct from a cap.
A second question is what a loss on a pooled clean view can certify about a
single decision. The linear head result requires access only to that summary.
-/

namespace EquiSymbol.InkTranslation

variable {S A G : Type}

/-- Feed the recovered mark back to the state transition. The state can
    include the complete prefix, the decoder cache, and the page. -/
def write (propose : S → Option A) (push : S → A → S) (paint : A → G)
    (see : G → A) : ℕ → S → List G × Bool
  | 0, _ => ([], false)
  | n+1, s =>
    match propose s with
    | none => ([], true)
    | some a =>
      let next := write propose push paint see n (push s (see (paint a)))
      (paint a :: next.1, next.2)

theorem marks_unique (paint : A → G) (see : G → A)
    (h : Function.LeftInverse see paint) : Function.Injective paint :=
  h.injective

theorem replay (prop : S → Option A) (push : S → A → S)
    (paint : A → G) (see : G → A) (h : Function.LeftInverse see paint)
    (n : ℕ) (s : S) :
    write prop push paint see n s =
      ((write prop push id id n s).1.map paint, (write prop push id id n s).2) := by
  induction n generalizing s with
  | zero => rfl
  | succ n ih =>
    cases eq : prop s with
    | none => simp [write, eq]
    | some a => simp [write, eq, h a, ih]

/-- For a changed mark at this step a suffix change can be tested
    without translating the same prefix twice. -/
def splice (prop : S → Option A) (push : S → A → S)
    (paint : A → G) (see : G → A) (n : ℕ) (s : S) (g : G) :=
  write prop push paint see n (push s (see g))

theorem same_address (prop : S → Option A) (push : S → A → S)
    (paint : A → G) (see : G → A) (n : ℕ) (s : S)
    {g k : G} (h : see g = see k) :
    splice prop push paint see n s g = splice prop push paint see n s k := by
  simp only [splice, h]

def first (v : List G × Bool) := v.1.head?

theorem first_action (prop : S → Option A) (push : S → A → S)
    (paint : A → G) (see : G → A) (n : ℕ) (s : S) :
    first (write prop push paint see (n+1) s) = (prop s).map paint := by
  cases h : prop s <;> simp [write, h, first]

theorem edit_visible (prop : S → Option A) (push : S → A → S)
    (paint : A → G) (see : G → A) (h : Function.LeftInverse see paint)
    (n : ℕ) (s : S) (g k : G)
    (move : prop (push s (see g)) ≠ prop (push s (see k))) :
    splice prop push paint see (n+1) s g ≠ splice prop push paint see (n+1) s k := by
  intro same
  apply move
  have one := congrArg first same
  unfold splice at one
  rw [first_action, first_action] at one
  have undo := congrArg (Option.map see) one
  have aux : ∀ x : Option A, (x.map paint).map see = x := by
    intro x
    cases x with
    | none => rfl
    | some a => simp [h a]
  rwa [aux, aux] at undo

noncomputable section
variable {I : Type} (U : Finset I)
def dot (x y : I → ℝ) := ∑ i ∈ U, x i * y i

theorem discrepancy (x y : I → ℝ)
    (a : dot U x x = 1) (b : dot U y y = 1) :
    (∑ i ∈ U, (x i - y i)^2) = 2 * (1 - dot U x y) := by
  unfold dot at *
  calc
    _ = ∑ i ∈ U, ((x i * x i + y i * y i) - 2 * (x i * y i)) := by
      apply Finset.sum_congr rfl
      intro i _
      ring
    _ = _ := by
      rw [Finset.sum_sub_distrib, Finset.sum_add_distrib, ← Finset.mul_sum, a, b]
      ring

/-- A per-example, per-rival certificate. The bias is a score difference.
    It is not valid to use average damage loss across different pages. -/
theorem margin (x y w : I → ℝ) (bias : ℝ)
    (a : dot U x x = 1) (b : dot U y y = 1)
    (hc : 0 < dot U w x + bias)
    (small : (∑ i ∈ U, (w i)^2) * (2 * (1 - dot U x y)) < (dot U w x + bias)^2) :
    0 < dot U w y + bias := by
  have cs := Finset.sum_mul_sq_le_sq_mul_sq U w (fun i => x i - y i)
  have h : (∑ i ∈ U, w i * (x i - y i)) = dot U w x - dot U w y := by
    simp only [dot, mul_sub, Finset.sum_sub_distrib]
  rw [h, discrepancy U x y a b] at cs
  by_contra k
  have pos : 0 ≤ dot U w x + bias := le_of_lt hc
  have bad : dot U w x + bias ≤ dot U w x - dot U w y := by linarith
  have comp := mul_self_le_mul_self pos bad
  nlinarith

/-- Ordered evidence is not determined even by an exact pooled match.
    Both positions here are positive, so the shared mean is nonzero. -/
theorem swapped_summary (a b : ℝ) (h : 0 < a) (k : a < b) :
    0 < (a + b) / 2 ∧ (a + b) / 2 = (b + a) / 2 ∧ a - b < 0 ∧ 0 < b - a := by
  constructor
  · linarith
  constructor
  · ring
  exact ⟨by linarith, by linarith⟩

end
end EquiSymbol.InkTranslation
