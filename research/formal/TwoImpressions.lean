import Mathlib.Data.Real.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.BigOperators.Ring
import Mathlib.Tactic.Linarith

/-! An uncertain query over a second independent visual stream.
    All probabilities below are finite and use exact real arithmetic.
    No independence assumption is made between overlapping search windows. -/
namespace EquiSymbol.TwoImpressions
open Finset

variable {α β : Type}

noncomputable def joint (p f : α → ℝ) (s : Finset α) := ∑ i ∈ s, p i * f i

theorem missing [DecidableEq α] (s t : Finset α) (h : t ⊆ s) (p f : α → ℝ) :
    joint p f s - joint p f t = joint p f (s \ t) := by
  exact (sum_sdiff_eq_sub h).symm

theorem mono (s : Finset α) (p f g : α → ℝ) (hp : ∀ i, 0 ≤ p i) (h : ∀ i, f i ≤ g i) :
    joint p f s ≤ joint p g s :=
  sum_le_sum (fun i _ ↦ mul_le_mul_of_nonneg_left (h i) (hp i))

/-- a is the probability of any occurrence, c the expected count.
    Both are conditional on the identity i of the fixed word. -/
theorem bracket (s t : Finset α) (h : t ⊆ s) (p a c : α → ℝ)
    (hp : ∀ i, 0 ≤ p i) (h0 : ∀ i, 0 ≤ a i) (h1 : ∀ i, a i ≤ 1)
    (hc : ∀ i, a i ≤ c i) (total : ∑ i ∈ s, p i = 1) :
    0 ≤ joint p a s - joint p a t ∧
    joint p a s - joint p a t ≤ min (1 - ∑ i ∈ t, p i) (joint p c s - joint p c t) := by
  classical
  rw [missing s t h p a, missing s t h p c]
  refine ⟨sum_nonneg fun i _ ↦ mul_nonneg (hp i) (h0 i), le_min ?_ (mono _ _ _ _ hp hc)⟩
  have he : 1 - ∑ i ∈ t, p i = ∑ i ∈ s \ t, p i := by
    rw [←total]
    exact (sum_sdiff_eq_sub h).symm
  rw [he]
  exact sum_le_sum fun i _ ↦ mul_le_of_le_one_right (hp i) (h1 i)

/-- The expected count can be accumulated by pattern or by start position. -/
theorem diagonal (s : Finset α) (p : α → ℝ) (f : α → β → ℝ) (starts : Finset β) :
    joint p (fun i ↦ ∑ j ∈ starts, f i j) s =
      ∑ j ∈ starts, ∑ i ∈ s, p i * f i j := by
  unfold joint
  simp only [mul_sum]
  exact sum_comm

/-- If retained candidates exhaust either bound then the uncertainty vanishes. -/
theorem exact_at_zero (mass hits lower truth : ℝ) (lo : lower ≤ truth)
    (hi : truth - lower ≤ min mass hits) (which : mass=0 ∨ hits=0) : truth=lower := by
  obtain ⟨hm,hc⟩ := le_min_iff.mp hi
  rcases which with h|h <;> linarith

theorem midpoint (a t width : ℝ) (lo : a ≤ t) (hi : t-a ≤ width) :
    |(a+width/2)-t| ≤ width/2 :=
  abs_le.mpr ⟨by linarith, by linarith⟩

theorem minimax (a width guess cost : ℝ)
    (lo : |guess-a| ≤ cost) (hi : |guess-(a+width)| ≤ cost) : width/2 ≤ cost := by
  obtain ⟨_,h⟩ := abs_le.mp lo
  obtain ⟨g,_⟩ := abs_le.mp hi
  linarith

theorem overlap (x : ℕ → α) (g : ℕ → α) (i k d : ℕ)
    (first : ∀ j < k, x (i+j) = g j) (second : ∀ j < k, x (i+d+j) = g j)
    (j : ℕ) (hj : d+j < k) : g (d+j) = g j := by
  rw [←first _ hj, ← Nat.add_assoc]
  exact second _ (lt_of_le_of_lt (Nat.le_add_left j d) hj)

end EquiSymbol.TwoImpressions
