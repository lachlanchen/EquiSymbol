import Mathlib.Data.Real.Basic
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity

/-!
A temporary letter addresses a particular crop in reading order. Two prints
of the same paragraph differ by one cyclic change of the address alphabet.
The carrier of a closed traversal has equal values at 0 and n. No regularity
or statistical assumption is made about the measured scores.
-/
noncomputable section
namespace EquiSymbol.TemporaryLetters
open Finset

abbrev Curve := ℕ → ℝ
def block (e : Curve) (k : ℕ) : ℝ := ∑ i ∈ range k, e i
def mean (e : Curve) (n : ℕ) : ℝ := block e n / n
def read (e : Curve) (n k : ℕ) : ℝ := k * mean e n - block e k

/-- A single print cannot separate an arbitrary site preference from
an arbitrary preference for the letter occupying that site. -/
theorem one_view (reading desired : Curve) :
    ∃ name : Curve, ∀ i, reading i = desired i + name i :=
  ⟨fun i => reading i - desired i, fun _ => by ring⟩

/-- Any nonconstant function invariant under the renaming is an obstruction. -/
theorem disconnected (I : Type) (p : I → I) (value bias h : I → ℝ)
    (fixed : ∀ i, h (p i) = h i) (i : I) :
    (value i + h i) + (bias i - h i) = value i + bias i ∧
    (value i + h i) + (bias (p i) - h (p i)) = value i + bias (p i) := by
  rw [fixed]
  constructor <;> ring

theorem forced_constant (v : Curve) (n : ℕ) (eq : ∀ i < n, v (i+1) = v i)
    (k : ℕ) (hk : k ≤ n) : v k = v 0 := by
  induction k with
  | zero => rfl
  | succ i ih =>
    rw [eq i hk, ih (Nat.le_of_succ_le hk)]

theorem same_letter (x y name first second : ℝ) :
    (x + name + second) - (y + name + first) =
      (x - y) + (second - first) := by ring

theorem edge (e : Curve) (n i : ℕ) :
    read e n i - read e n (i+1) = e i - mean e n := by
  simp only [read, block, sum_range_succ, Nat.cast_add, Nat.cast_one]
  ring

theorem closes (e : Curve) (n : ℕ) (hn : 0 < n) :
    read e n n = read e n 0 := by
  have nz : (n : ℝ) ≠ 0 := by positivity
  simp [read, mean, block, mul_div_cancel₀ _ nz]

theorem telescope (v : Curve) (k : ℕ) :
    block (fun i => v i - v (i+1)) k = v 0 - v k := by
  induction k with
  | zero => simp [block]
  | succ i ih =>
    unfold block at *
    rw [sum_range_succ, ih]
    ring

theorem closed_average (v : Curve) {n : ℕ} (hn : 0 < n) (loop : v n = v 0)
    (c : ℝ) : mean (fun i => v i - v (i+1) + c) n = c := by
  have nz : (n : ℝ) ≠ 0 := by positivity
  have t := telescope v n
  unfold block at t
  simp [mean, block, sum_add_distrib, t, loop, mul_div_cancel_left₀ _ nz]

/-- Every preference relative to the first position is recovered. -/
theorem integrate (v : Curve) {n : ℕ} (hn : 0 < n) (loop : v n = v 0)
    (c : ℝ) (k : ℕ) :
    read (fun i => v i - v (i+1) + c) n k = v k - v 0 := by
  have t := telescope v k
  unfold block at t
  unfold read
  rw [closed_average v hn loop]
  simp only [block, sum_add_distrib, t, sum_const, card_range, nsmul_eq_mul]
  ring

theorem add (e f : Curve) (n k : ℕ) :
    read (fun i => e i + f i) n k = read e n k + read f n k := by
  unfold read mean block
  rw [sum_add_distrib, sum_add_distrib]
  ring

theorem constant_offset (e : Curve) {n : ℕ} (hn : 0 < n) (c : ℝ) (k : ℕ) :
    read (fun i => e i + c) n k = read e n k := by
  have h := integrate (fun _ => 0) hn rfl c k
  simp only [sub_self, zero_add] at h
  rw [add e (fun _ => c), h, add_zero]

/-- Any other closed potential differs by a direction w. Its squared
residual is larger by the energy of the gradient of w. -/
theorem least_squares (e w : Curve) {n : ℕ} (loop : w n = w 0) :
    (∑ i ∈ range n, (e i - ((read e n i + w i) - (read e n (i+1) + w (i+1))))^2) =
      (∑ i ∈ range n, (e i - (read e n i - read e n (i+1)))^2) +
      ∑ i ∈ range n, (w i - w (i+1))^2 := by
  have z : ∑ i ∈ range n, 2 * mean e n * (w i - w (i+1)) = 0 := by
    rw [← mul_sum]
    change 2 * mean e n * block (fun i => w i - w (i+1)) n = 0
    rw [telescope, loop, sub_self, mul_zero]
  conv_rhs => rw [← sub_zero (_ + _), ← z]
  rw [← sum_add_distrib, ← sum_sub_distrib]
  apply sum_congr rfl
  intro i _
  have a := edge e n i
  rw [show read e n i = e i - mean e n + read e n (i+1) by linarith]
  ring

/-- Difference of prefix and complementary mean errors. -/
def drift (n k A B : ℝ) : ℝ := (k / n) * B - ((n-k)/n) * A

theorem arc (r : Curve) {n : ℕ} (hn : 0 < n) (k : ℕ) :
    read r n k = drift n k (block r k) (block r n - block r k) := by
  have nz : (n : ℝ) ≠ 0 := by positivity
  unfold read mean drift
  field_simp
  ring

theorem bounded (n k A B ε : ℝ) (hn : 0 < n) (hk : 0 ≤ k) (le : k ≤ n)
    (ha : |A| ≤ k*ε) (hb : |B| ≤ (n-k)*ε) :
    |drift n k A B| ≤ 2*k*(n-k)*ε/n := by
  have a := div_nonneg hk hn.le
  have b := div_nonneg (sub_nonneg.mpr le) hn.le
  unfold drift
  apply le_trans (abs_sub _ _)
  rw [abs_mul, abs_mul, abs_of_nonneg a, abs_of_nonneg b]
  apply le_trans (add_le_add (mul_le_mul_of_nonneg_left hb a)
    (mul_le_mul_of_nonneg_left ha b))
  exact le_of_eq (by ring)

theorem attained (n k ε : ℝ) :
    drift n k (-(k*ε)) ((n-k)*ε) = 2*k*(n-k)*ε/n := by
  unfold drift
  ring

/-- Each score error on either side of the two arcs has coefficient of
magnitude (n-k)/n or k/n. Sum of squared coefficients for one edge set. -/
def energy (n k : ℝ) := k*((n-k)/n)^2 + (n-k)*(k/n)^2

theorem resistance (n k : ℝ) (hn : 0 < n) : energy n k = k*(n-k)/n := by
  have nz := hn.ne'
  unfold energy
  field_simp
  ring

theorem unequal (n : ℝ) (hn : 3 < n) : energy n 1 < energy n 2 := by
  have h : 0 < n := by linarith
  rw [resistance n 1 h, resistance n 2 h]
  apply div_lt_div_of_pos_right _ h
  linarith

/-- Exact nuisance invariance of a contrast even when the incoming observations
do not themselves admit an additive factorisation. -/
def compare (a b : Curve) (i : ℕ) := b (i+1) - a (i+1)
theorem nuisance (a b β : Curve) (c d : ℝ) {n : ℕ} (hn : 0 < n) (k : ℕ) :
    read (compare (fun i => a i + β i + c) (fun i => b i + β i + d)) n k =
    read (compare a b) n k := by
  have h : compare (fun i => a i + β i + c) (fun i => b i + β i + d) =
      (fun i => compare a b i + (d-c)) := by
    funext i
    exact same_letter _ _ _ _ _
  rw [h, constant_offset _ hn]

theorem rank_survives (v r : Curve) {n : ℕ} (hn : 0 < n) (loop : v n = v 0)
    (c : ℝ) (i j : ℕ) (h : |read r n i - read r n j| < v i - v j) :
    let observed := fun k => v k - v (k+1) + c + r k
    read observed n j < read observed n i := by
  dsimp only
  rw [add _ r, add _ r, integrate _ hn loop, integrate _ hn loop]
  linarith [neg_le_abs (read r n i - read r n j)]

/-- With two positions the relative score is exactly the difference of the
fully balanced means, for arbitrary interactions. Letter zero wraps to 2. -/
theorem two (a b : Curve) (ea : a 2 = a 0) (eb : b 2 = b 0) :
    read (compare a b) 2 1 = (a 1 + b 0)/2 - (a 0 + b 1)/2 := by
  simp [read, mean, block, sum_range_succ, compare, ea, eb]
  ring

end EquiSymbol.TemporaryLetters
