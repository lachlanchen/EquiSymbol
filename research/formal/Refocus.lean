import Mathlib.Data.Real.Basic
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum

/-!
A camera outputs an optical distribution p. Only its barycentre under
the language directions reaches the reader. We characterize optimal
prediction, invisible differences and the exact loss change of a proposed
redistribution. Masses are finite real numbers. The conditional experiment
assumes a fixed observed image with possibly several clean originals.
-/

noncomputable section
namespace EquiSymbol.Refocus
open Finset
variable {A K D : Type*}

def projection (S : Finset K) (v : K → D → ℝ) (p : K → ℝ) (j : D) :=
  ∑ i ∈ S, p i * v i j

def loss (T : Finset D) (x y : D → ℝ) :=
  ∑ j ∈ T, (x j - y j)^2

def avg (B : Finset A) (w : A → ℝ) (y : A → D → ℝ) (j : D) :=
  ∑ a ∈ B, w a * y a j

def risk (B : Finset A) (T : Finset D)
    (w : A → ℝ) (y : A → D → ℝ) (x : D → ℝ) :=
  ∑ a ∈ B, w a * loss T x (y a)

theorem nonnegative (T : Finset D) (x y : D → ℝ) : 0 ≤ loss T x y :=
  sum_nonneg fun _ _ => sq_nonneg _

theorem zero_iff (T : Finset D) (x y : D → ℝ) :
    loss T x y = 0 ↔ ∀ j ∈ T, x j = y j := by
  unfold loss
  rw [sum_eq_zero_iff_of_nonneg (fun j _ => sq_nonneg (x j - y j))]
  simp only [sq_eq_zero_iff, sub_eq_zero]

/-- Predicting the mean clean reading is feasible with the mean teacher law.
This exchanges the order of two finite sums. -/
theorem feasible (S : Finset K) (B : Finset A) (v : K → D → ℝ)
    (w : A → ℝ) (q : A → K → ℝ) :
    projection S v (avg B w q) = avg B w (fun a => projection S v (q a)) := by
  funext j
  unfold avg projection
  simp_rw [sum_mul, mul_sum, mul_assoc]
  rw [sum_comm]

theorem mass (S : Finset K) (B : Finset A)
    (w : A → ℝ) (q : A → K → ℝ) (hw : ∑ a ∈ B, w a = 1)
    (hq : ∀ a ∈ B, ∑ i ∈ S, q a i = 1) :
    ∑ i ∈ S, avg B w q i = 1 := by
  unfold avg
  rw [sum_comm]
  calc
    _ = ∑ a ∈ B, w a := by
      refine sum_congr rfl ?_
      intro a ha
      rw [← mul_sum, hq a ha, mul_one]
    _ = 1 := hw

theorem mixture (B : Finset A) (w : A → ℝ) (q : A → K → ℝ)
    (hw : ∀ a ∈ B, 0 ≤ w a) (hq : ∀ a ∈ B, ∀ k, 0 ≤ q a k) (i : K) :
    0 ≤ avg B w q i :=
  sum_nonneg fun a ha => mul_nonneg (hw a ha) (hq a ha i)

theorem scalar (B : Finset A) (w y : A → ℝ) (x m : ℝ)
    (hw : ∑ a ∈ B, w a = 1) (hm : ∑ a ∈ B, w a * y a = m) :
    ∑ a ∈ B, w a * (x - y a)^2 =
      (∑ a ∈ B, w a * (m - y a)^2) + (x - m)^2 := by
  calc
    _ = ∑ a ∈ B, (w a * (m - y a)^2 + w a * (x^2 - m^2)
        - w a * y a * (2 * (x - m))) := by
      exact sum_congr rfl (fun a _ => by ring)
    _ = _ := by
      rw [sum_sub_distrib, sum_add_distrib, ← sum_mul, ← sum_mul, hw, hm]
      ring

/-- The irreducible risk is the variance of clean latent readings. -/
theorem decompose (B : Finset A) (T : Finset D) (w : A → ℝ)
    (y : A → D → ℝ) (x : D → ℝ) (hw : ∑ a ∈ B, w a = 1) :
    risk B T w y x = risk B T w y (avg B w y) + loss T x (avg B w y) := by
  unfold risk loss
  simp_rw [mul_sum]
  rw [sum_comm, sum_comm (s := B) (t := T), ← sum_add_distrib]
  refine sum_congr rfl ?_
  intro j _
  exact scalar B w (fun a => y a j) (x j) (avg B w y j) hw rfl

theorem lower_bound (S : Finset K) (B : Finset A) (T : Finset D)
    (v : K → D → ℝ) (w : A → ℝ) (q : A → K → ℝ) (p : K → ℝ)
    (hw : ∑ a ∈ B, w a = 1) :
    risk B T w (fun a => projection S v (q a)) (projection S v (avg B w q)) ≤
    risk B T w (fun a => projection S v (q a)) (projection S v p) := by
  rw [feasible, decompose B T w _ (projection S v p) hw]
  exact le_add_of_nonneg_right (nonnegative _ _ _)

theorem minimizers (S : Finset K) (B : Finset A) (T : Finset D)
    (v : K → D → ℝ) (w : A → ℝ) (q : A → K → ℝ) (p : K → ℝ)
    (hw : ∑ a ∈ B, w a = 1) :
    risk B T w (fun a => projection S v (q a)) (projection S v p) =
      risk B T w (fun a => projection S v (q a)) (projection S v (avg B w q)) ↔
    ∀ j ∈ T, projection S v p j = projection S v (avg B w q) j := by
  rw [feasible, decompose B T w _ (projection S v p) hw, ← zero_iff]
  constructor <;> intro h <;> linarith

/-- All downstream functions of the supplied directions agree if the
projection error vanishes, regardless of equality of optical labels. -/
theorem factors [Fintype D] {Y : Type*} (x y : D → ℝ) (read : (D → ℝ) → Y)
    (h : loss univ x y = 0) : read x = read y := by
  apply congrArg read
  exact funext (fun j => (zero_iff _ _ _).mp h j (mem_univ j))

def gain (T : Finset D) (x y r : D → ℝ) :=
  ∑ j ∈ T, (x j - y j) * r j

/-- An exact finite-step certificate, with a quadratic remainder. -/
theorem adjust (T : Finset D) (x y r : D → ℝ) (a : ℝ) :
    loss T (fun j => x j - a * r j) y =
    loss T x y - 2 * a * gain T x y r + a^2 * (∑ j ∈ T, r j^2) := by
  unfold gain loss
  rw [mul_sum, mul_sum, ← sum_sub_distrib, ← sum_add_distrib]
  exact sum_congr rfl (fun j _ => by ring)

theorem improves (T : Finset D) (x y r : D → ℝ) (a : ℝ)
    (ha : 0 < a) :
    loss T (fun j => x j - a * r j) y < loss T x y ↔
      a * (∑ j ∈ T, r j^2) < 2 * gain T x y r := by
  rw [adjust]
  constructor
  · intro h
    apply lt_of_mul_lt_mul_left _ ha.le
    linarith
  · intro h
    have := mul_lt_mul_of_pos_left h ha
    linarith

/-- The directional loss signal can be contracted along reading coordinates
before the optical keys. No square key-by-key Gram matrix is needed. -/
theorem pullback (T : Finset D) (S : Finset K)
    (x y : D → ℝ) (v : K → D → ℝ) (dp : K → ℝ) :
    gain T x y (projection S v dp) = ∑ i ∈ S, dp i * gain T x y (v i) := by
  unfold gain projection
  simp_rw [mul_sum]
  rw [sum_comm]
  refine sum_congr rfl ?_
  intro i _
  exact sum_congr rfl (fun j _ => by ring)

theorem reweight (S : Finset K) (v : K → D → ℝ)
    (p dp : K → ℝ) (a : ℝ) :
    projection S v (fun i => p i - a * dp i) =
    fun j => projection S v p j - a * projection S v dp j := by
  funext j
  unfold projection
  simp_rw [sub_mul, mul_assoc, sum_sub_distrib, mul_sum]

theorem simplex_gauge (S : Finset K) (p h u : K → ℝ) :
    (∑ i ∈ S, p i * (h i - ∑ r ∈ S, p r * h r) * u i) =
    ∑ i ∈ S, p i * (u i - ∑ r ∈ S, p r * u r) * h i := by
  have clear (v w : K → ℝ) :
      (∑ i ∈ S, p i * (v i - ∑ r ∈ S, p r * v r) * w i) =
      (∑ i ∈ S, p i * v i * w i) - (∑ i ∈ S, p i * v i) * (∑ i ∈ S, p i * w i) := by
    rw [mul_sum, ← sum_sub_distrib]
    exact sum_congr rfl (fun i _ => by ring)
  rw [clear h u, clear u h]
  congr 1
  · exact sum_congr rfl (fun i _ => by ring)
  · ring

end EquiSymbol.Refocus
