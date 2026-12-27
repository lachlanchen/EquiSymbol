import Mathlib.Data.Real.Basic
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! Optical barycentres, loss alignment, and the finite interval reader.
    Conditioning on a particular visible neighborhood is implicit. The
    optical posterior need not agree with the conditional distribution. -/

open Finset
noncomputable section
namespace EquiSymbol.InkSpan
variable {I K A : Type}

def centre (marks : Finset I) (p v : I → ℝ) : ℝ := ∑ i ∈ marks, p i * v i
def loss (marks : Finset I) (p v : I → ℝ) (x : ℝ) : ℝ :=
  ∑ i ∈ marks, p i * (x - v i)^2

/-- A risk identity on one coordinate, also valid for coincident semantic vectors. -/
theorem difference (marks : Finset I) (p v : I → ℝ)
    (tot : ∑ i ∈ marks, p i = 1) (a b : ℝ) :
    loss marks p v a - loss marks p v b =
    (a - centre marks p v)^2 - (b - centre marks p v)^2 := by
  unfold loss
  rw [← sum_sub_distrib]
  calc
    _ = ∑ i ∈ marks, ((a^2-b^2)*p i - (2*(a-b))*(p i*v i)) :=
      sum_congr rfl (fun _ _ => by ring)
    _ = _ := by
      rw [sum_sub_distrib, ← mul_sum, ← mul_sum, tot]
      unfold centre
      ring

def risk (marks : Finset I) (axes : Finset K)
    (p : I → ℝ) (v : K → I → ℝ) (z : K → ℝ) : ℝ :=
  ∑ k ∈ axes, loss marks p (v k) (z k)

/-- Optical calibration is not assumed. The hard-versus-optical comparison
    is completely determined by two distances to the true barycentre. -/
theorem optical_advantage (marks : Finset I) (axes : Finset K)
    (p q : I → ℝ) (v : K → I → ℝ) (h : I)
    (tot : ∑ i ∈ marks, p i = 1) :
    risk marks axes p v (fun k => v k h) -
    risk marks axes p v (fun k => centre marks q (v k)) =
    (∑ k ∈ axes, (v k h - centre marks p (v k))^2) -
    ∑ k ∈ axes, (centre marks q (v k) - centre marks p (v k))^2 := by
  unfold risk
  rw [← sum_sub_distrib, ← sum_sub_distrib]
  exact sum_congr rfl (fun k _ => difference marks p (v k) tot _ _)

/-- The conditional mean has an exact, nonnegative excess-risk certificate. -/
theorem minimum (marks : Finset I) (axes : Finset K)
    (p : I → ℝ) (v : K → I → ℝ) (z : K → ℝ)
    (tot : ∑ i ∈ marks, p i = 1) :
    risk marks axes p v (fun k => centre marks p (v k)) ≤ risk marks axes p v z := by
  apply sum_le_sum
  intro k _
  have eq := difference marks p (v k) tot (z k) (centre marks p (v k))
  rw [sub_self, zero_pow (by decide : (2:ℕ) ≠ 0), sub_zero] at eq
  exact sub_nonneg.mp (eq.symm ▸ sq_nonneg _ : 0 ≤ loss marks p (v k) (z k) -
    loss marks p (v k) (centre marks p (v k)))

def discrepancy (axes : Finset K) (x y : K → ℝ) :=
  ∑ k ∈ axes, (x k - y k)^2

/-- The experimental cosine loss on normalized states controls each
    fixed endpoint projection. For raw states their actual norms matter. -/
theorem normalized (axes : Finset K) (x y : K → ℝ)
    (hx : ∑ k ∈ axes, x k ^ 2 = 1) (hy : ∑ k ∈ axes, y k ^ 2 = 1) :
    discrepancy axes x y = 2 * (1 - ∑ k ∈ axes, x k * y k) := by
  unfold discrepancy
  calc
    _ = ∑ k ∈ axes, ((x k)^2+(y k)^2-2*(x k*y k)) :=
      sum_congr rfl (fun _ _ => by ring)
    _ = _ := by rw [sum_sub_distrib, sum_add_distrib, ← mul_sum, hx, hy]; ring

/-- No normalization assumption on the endpoint head. -/
theorem projection (axes : Finset K) (w x y : K → ℝ) :
    (centre axes w x - centre axes w y)^2 ≤
    (∑ k ∈ axes, w k ^ 2) * discrepancy axes x y := by
  unfold centre discrepancy
  rw [← sum_sub_distrib]
  simp_rw [← mul_sub]
  exact sum_mul_sq_le_sq_mul_sq axes w (fun k => x k - y k)

/-- If the reader's best retained answer beats all other address scores by
    twice the total endpoint tolerance, no perturbation in this set flips it.
    The addresses can include the window, so near-duplicate views may compete. -/
theorem stable (candidates : Finset A) (win : A)
    (start stop nextStart nextStop : A → ℝ) (a b : ℝ)
    (first : ∀ w ∈ candidates, |nextStart w - start w| ≤ a)
    (last : ∀ w ∈ candidates, |nextStop w - stop w| ≤ b)
    (inside : win ∈ candidates)
    (gap : ∀ w ∈ candidates, w ≠ win →
        start w + stop w + 2*(a+b) < start win + stop win) :
    ∀ w ∈ candidates, w ≠ win →
        nextStart w + nextStop w < nextStart win + nextStop win := by
  intro w mem other
  linarith only [(abs_le.mp (first win inside)).1, (abs_le.mp (last win inside)).1,
    (abs_le.mp (first w mem)).2, (abs_le.mp (last w mem)).2, gap w mem other]

/-- Valid half-open spans are covered even when no extra window is placed
    after the last full one. Any window covering the final mark is terminal. -/
theorem stride_cover (n room cap i j : ℕ) (ne : i < j) (inside : j ≤ n)
    (bound : j-i ≤ cap) (width : cap ≤ room) :
    ∃ k : ℕ, k * (room-cap+1) ≤ i ∧ j ≤ min n (k*(room-cap+1)+room) ∧
        (k=0 ∨ k*(room-cap+1)+(cap-1)<n) := by
  induction i using Nat.strong_induction_on generalizing n j with
  | h i ih =>
    let step := room-cap+1
    have hstep : step = room-cap+1 := rfl
    by_cases last : j ≤ room
    · exact ⟨0, by simp, by simpa using le_min inside last, Or.inl rfl⟩
    have small : i-step < i ∧ step ≤ i := by omega
    obtain ⟨k, h1, h2, h3⟩ := ih (i-step) small.1 (n := n-step) (j := j-step)
      (by omega) (by omega) (by omega)
    refine ⟨k+1, ?_⟩
    rw [Nat.succ_mul]
    by_cases e : k = 0
    · subst k
      simp only [Nat.zero_mul] at *
      omega
    · omega

end EquiSymbol.InkSpan
