import Mathlib.Data.Real.Basic
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp

/-!
The clean branch assigns an angle to a site after page centering.
The masked branch can condition only on visible site observations and geometry.
The argument below concerns exact real vectors. Overlapping raw crops may
retain correlated evidence.
-/
noncomputable section
namespace EquiSymbol.HiddenLine
open Finset
variable {S D I X Y : Type*}

def residual (A : Finset S) (x : S → ℝ) (j : S) :=
  x j - (∑ i ∈ A, x i) / A.card

theorem invariant (A : Finset S) (x : S → ℝ) (c : ℝ) (j : S)
    (hne : (A.card : ℝ) ≠ 0) :
    residual A (fun i => x i + c) j = residual A x j := by
  unfold residual
  rw [sum_add_distrib, sum_const, nsmul_eq_mul, add_div, mul_div_cancel_left₀ c hne]
  ring

def masked (h : S → Bool) (x : S → X) (i : S) : Option X :=
  if h i then none else some (x i)

/-- The geometry and all visible features agree, while the erased features
can differ arbitrarily. The context function may mix every position. -/
theorem screen (h : S → Bool) (x y : S → X) (f : (S → Option X) → Y)
    (same : ∀ i, h i = false → x i = y i) :
    f (masked h x) = f (masked h y) := by
  apply congrArg f
  funext i
  cases hi : h i
  · simp [masked, hi, same i hi]
  · simp [masked, hi]

def sq (A : Finset D) (x : D → ℝ) := ∑ i ∈ A, x i ^ 2
def dot (A : Finset D) (x y : D → ℝ) := ∑ i ∈ A, x i * y i

theorem gap (A : Finset D) (x y : D → ℝ) (hx : sq A x = 1) (hy : sq A y = 1) :
    sq A (fun i => x i - y i) = 2 * (1 - dot A x y) := by
  unfold sq at *
  unfold dot
  simp_rw [sub_sq]
  simp only [sum_add_distrib, sum_sub_distrib, mul_assoc, ← mul_sum, hx, hy]
  ring

def risk (A : Finset D) (B : Finset I) (y : I → D → ℝ) (u : D → ℝ) :=
  ∑ i ∈ B, (1 - dot A u (y i))

def resultant (B : Finset I) (y : I → D → ℝ) (j : D) := ∑ i ∈ B, y i j

theorem aggregate (A : Finset D) (B : Finset I) (y : I → D → ℝ) (u : D → ℝ) :
    risk A B y u = B.card - dot A u (resultant B y) := by
  unfold risk dot resultant
  simp only [sum_sub_distrib, sum_const, nsmul_eq_mul, mul_one, mul_sum]
  rw [sum_comm]

/-- For targets sharing the same masked evidence, a unit prediction pointing
along their sum minimizes the total cosine loss. The loss gap quantifies
what happens when the prediction points in a different direction. -/
theorem alignment (A : Finset D) (B : Finset I) (y : I → D → ℝ) (u v : D → ℝ)
    (hu : sq A u = 1) (hv : sq A v = 1) (r : ℝ) (hr : ∀ j, resultant B y j = r * v j) :
    risk A B y u - risk A B y v = r/2 * sq A (fun i => u i - v i) := by
  have e (a : D → ℝ) : dot A a (resultant B y) = r * dot A a v := by
    unfold dot
    rw [mul_sum]
    apply sum_congr rfl
    intro j _
    rw [hr j]
    ring
  have k : dot A v v = 1 := by simpa [sq,dot,pow_two] using hv
  rw [aggregate, aggregate, e u, e v, k, gap A u v hu hv]
  ring

theorem optimum (A : Finset D) (B : Finset I) (y : I → D → ℝ) (u v : D → ℝ)
    (hu : sq A u = 1) (hv : sq A v = 1) (r : ℝ) (h : 0 ≤ r)
    (hr : ∀ j, resultant B y j = r * v j) :
    risk A B y v ≤ risk A B y u := by
  apply sub_nonneg.mp
  rw [alignment A B y u v hu hv r hr]
  exact mul_nonneg (by linarith) (sum_nonneg fun i _ => sq_nonneg _)

theorem no_signal (A : Finset D) (B : Finset I) (y : I → D → ℝ)
    (u : D → ℝ) (h : ∀ j, resultant B y j = 0) :
    risk A B y u = B.card := by
  rw [aggregate]
  simp [dot,h]

/-- Decoding the photograph is part of the task when the input is bytes.
Both clocks include their own observed decoding costs. -/
theorem speed_budget (small big readSmall readBig : ℝ) (h : 0 < readSmall + small) :
    100 < (readBig + big) / (readSmall + small) ↔
      100 * readSmall - readBig < big - 100 * small := by
  rw [lt_div_iff h]
  constructor <;> intro k <;> linarith

theorem common_decode (small big cost : ℝ) (hs : 0 < small) (hc : 0 < cost)
    (hb : small < big) :
    (cost + big) / (cost + small) < big / small := by
  rw [div_lt_div_iff (add_pos hc hs) hs]
  nlinarith [mul_pos hc (sub_pos.mpr hb)]

end EquiSymbol.HiddenLine
