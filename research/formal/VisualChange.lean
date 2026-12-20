import Mathlib.Data.Real.Sqrt
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum

/-!
Signed prediction at a shared prompt boundary.  All vectors are real.
The application supplies two unit states from each of two input channels
and a single tied action table.  This is a statement about first choices.
-/

noncomputable section
namespace EquiSymbol.VisualChange
variable {D : Type} [Fintype D]

def ip (x y : D → ℝ) : ℝ := ∑ i, x i * y i
def sqn (x : D → ℝ) : ℝ := ip x x
def change (x y : D → ℝ) : D → ℝ := fun i => x i - y i
def loss (x y : D → ℝ) (t : ℝ) : ℝ := sqn (change x y) / (t + sqn y)

theorem nonneg (x : D → ℝ) : 0 ≤ sqn x :=
  Finset.sum_nonneg fun i _ => mul_self_nonneg (x i)

theorem diff (w x y : D → ℝ) :
    ip w (change x y) = ip w x - ip w y := by
  simp only [ip, change, mul_sub, Finset.sum_sub_distrib]

theorem blind (x y : D → ℝ) (t : ℝ) :
    loss (change x x) y t = sqn y / (t + sqn y) := by
  simp [loss, sqn, ip, change]

theorem recover (x y : D → ℝ) {t : ℝ} (ht : 0 < t) :
    loss x y t * (t + sqn y) = sqn (change x y) := by
  exact div_mul_cancel₀ _ (add_pos_of_pos_of_nonneg ht (nonneg y)).ne'

/-- Any trained change beating the blind loss must point toward the
teacher change, with an explicit strict lower bound. -/
theorem aligned (x y : D → ℝ) {t : ℝ} (ht : 0 < t)
    (better : loss x y t < sqn y / (t + sqn y)) : sqn x < 2 * ip x y := by
  have bound := (div_lt_div_right (add_pos_of_pos_of_nonneg ht (nonneg y))).mp better
  have ex : sqn (change x y) = sqn x - 2 * ip x y + sqn y := by
    unfold sqn ip change
    rw [Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun i _ => by ring
  linarith

/-- For w = row(a)-row(b), the projected error is bounded by the
training loss, with its exact denominator. -/
theorem projected (w x y : D → ℝ) {t : ℝ} (ht : 0 < t) :
    (ip w x - ip w y)^2 ≤ sqn w * (loss x y t * (t + sqn y)) := by
  rw [recover x y ht, ← diff]
  simpa only [ip, sqn, sq] using Finset.sum_mul_sq_le_sq_mul_sq Finset.univ w (change x y)

/-- A threshold b can include the measured competing common offset.
The absolute scale of either original state is immaterial for its sign. -/
theorem transfer (w x y : D → ℝ) {t b : ℝ} (ht : 0 < t)
    (target : b < ip w y)
    (small : sqn w * (loss x y t * (t + sqn y)) < (ip w y - b)^2) :
    b < ip w x := by
  have h := lt_of_le_of_lt (projected w x y ht) small
  apply lt_of_not_ge
  intro bad
  nlinarith [mul_nonneg (sub_nonneg.mpr bad) (sub_nonneg.mpr target.le)]

/-- A signed pair margin must exceed both signs of the common offset
for two correct independent binary choices. This condition is exact. -/
theorem two_sides (w u v : D → ℝ) :
    (0 < ip w u ∧ ip w v < 0) ↔
    |ip w u + ip w v| < ip w (change u v) := by
  rw [diff, abs_lt]
  constructor <;> rintro ⟨h,k⟩ <;> constructor <;> linarith

theorem independent (w u v y : D → ℝ) {t : ℝ} (ht : 0 < t)
    (target : |ip w u + ip w v| < ip w y)
    (small : sqn w * (loss (change u v) y t * (t + sqn y)) <
              (ip w y - |ip w u + ip w v|)^2) :
    0 < ip w u ∧ ip w v < 0 :=
  (two_sides w u v).mpr (transfer w (change u v) y ht target small)

/-- The rival row in a vocabulary test need not be the other reference
answer. Scores can have arbitrary offsets common to all actions of a row. -/
theorem beats_all {A : Type} (score : A → ℝ) (winner : A) (scale shift : ℝ)
    (hs : 0 < scale)
    (ok : ∀ a, a ≠ winner → 0 < score winner - score a) :
    ∀ a, a ≠ winner → scale * score a + shift < scale * score winner + shift := by
  intro a ha
  linarith [mul_lt_mul_of_pos_left (sub_pos.mp (ok a ha)) hs]

/-- A perfect loss need not transfer both choices, even with exactly
unit length in both views. The two centers differ along the second axis. -/
theorem obstruction :
    ∃ (w u v a b : Bool × Bool → ℝ), sqn u = 1 ∧ sqn v = 1 ∧ sqn a = 1 ∧ sqn b = 1 ∧
    change u v = change a b ∧ loss (change u v) (change a b) (1/25) = 0 ∧
    0 < ip w a ∧ ip w b < 0 ∧ 0 < ip w u ∧ 0 < ip w v := by
  refine ⟨(fun i => if i.1 then 1 else 0),
          (fun i => if i.1 then (if i.2 then 3/5 else 4/5) else 0),
          (fun i => if i.1 then (if i.2 then -3/5 else 4/5) else 0),
          (fun i => if i.2 then (if i.1 then 3/5 else 4/5) else 0),
          (fun i => if i.2 then (if i.1 then -3/5 else 4/5) else 0), ?_⟩
  norm_num [sqn, ip, change, loss, Fintype.sum_prod_type, Fintype.sum_bool, funext_iff]

end EquiSymbol.VisualChange
