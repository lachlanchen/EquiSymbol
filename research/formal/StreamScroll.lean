import Mathlib.Algebra.BigOperators.Intervals
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Algebra.BigOperators.Ring
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
A visual reader assigns a real logit to each legal interval inside a view.
All intervals are half open. No statement assumes a meaning for a glyph.
-/
namespace EquiSymbol.Scroll

/-- The window retiring this start has already seen the whole interval. -/
theorem complete (a next stop s e w : ℕ) (lo : a ≤ s)
    (hi : s < next) (len : e ≤ s+w) (over : next+w ≤ stop+1) :
    a ≤ s ∧ e ≤ stop := by omega

/-- A legal answer that still begins before the frontier cannot be in a later view. -/
theorem closed (s next a : ℕ) (old : s < next) (newer : next ≤ a) :
    ¬ a ≤ s := by omega

/-- Three radix-64 factors carry all start positions. -/
theorem factors (s : ℕ) (h : s < 64^3) :
    s / 4096 < 64 ∧ ((s / 4096) * 64 + (s / 64) % 64) * 64 + s % 64 = s := by
  omega

noncomputable def avg (n : ℕ) (s : ℕ → ℝ) : ℝ := (∑ i ∈ Finset.range n, s i) / n

/-- One free logit offset per window. -/
theorem shiftedMean (n : ℕ) (s : ℕ → ℝ) (c : ℝ) (hn : 0 < n) :
    avg n (fun i => s i + c) = avg n s + c := by
  have hp : 0 < (n:ℝ) := by exact_mod_cast hn
  unfold avg
  rw [Finset.sum_add_distrib,Finset.sum_const,Finset.card_range,nsmul_eq_mul,
    add_div,mul_div_cancel_left₀ _ hp.ne']

theorem constantMean (n : ℕ) (s : ℕ → ℝ) (c : ℝ) (hn : 0 < n)
    (h : ∀ i < n, s i = c) : avg n s = c := by
  have hp : 0 < (n:ℝ) := by exact_mod_cast hn
  unfold avg
  have u : (∑ i ∈ Finset.range n, s i) = ∑ _i ∈ Finset.range n, c :=
    Finset.sum_congr rfl (fun i hi => h i (Finset.mem_range.mp hi))
  rw [u, Finset.sum_const,Finset.card_range,nsmul_eq_mul,mul_div_cancel_left₀ _ hp.ne']

/-- The estimated shift minimizes the sum of squared disagreements in an overlap. -/
theorem residual (n : ℕ) (s : ℕ → ℝ) (c : ℝ) (hn : 0 < n) :
    (∑ i ∈ Finset.range n, (s i - c)^2) =
    (∑ i ∈ Finset.range n, (s i - avg n s)^2) + n*(c-avg n s)^2 := by
  have hp : 0 < (n:ℝ) := by exact_mod_cast hn
  have cent : ∑ i ∈ Finset.range n, (s i - avg n s) = 0 := by
    rw [Finset.sum_sub_distrib,Finset.sum_const,Finset.card_range,nsmul_eq_mul]
    unfold avg
    rw [mul_div_cancel₀ _ hp.ne',sub_self]
  have ident : ∀ i, (s i - c)^2 =
      (s i - avg n s)^2 + (c-avg n s)^2 - 2*(c-avg n s)*(s i - avg n s) := by
    intro i
    ring
  simp_rw [ident]
  rw [Finset.sum_sub_distrib,Finset.sum_add_distrib,← Finset.mul_sum,cent,
    mul_zero,sub_zero,Finset.sum_const,Finset.card_range,nsmul_eq_mul]

noncomputable def potential (n : ℕ → ℕ) (d : ℕ → ℕ → ℝ) (k : ℕ) : ℝ :=
  ∑ i ∈ Finset.range k, avg (n i) (d i)

/-- Each comparison may involve a different number of common intervals. -/
theorem telescopes (n : ℕ → ℕ) (d : ℕ → ℕ → ℝ) (b : ℕ → ℝ)
    (hn : ∀ i, 0 < n i)
    (diff : ∀ i j, j < n i → d i j = b (i+1)-b i) (k : ℕ) :
    potential n d k = b k - b 0 := by
  induction k with
  | zero => simp [potential]
  | succ k ih =>
    unfold potential at *
    rw [Finset.sum_range_succ,ih,constantMean _ _ _ (hn k) (diff k)]
    ring

/-- Adding arbitrary window constants changes ALL corrected local scores by one
common constant, even when there is no underlying consistent global predictor. -/
theorem invariant (n : ℕ → ℕ) (d : ℕ → ℕ → ℝ) (b : ℕ → ℝ)
    (hn : ∀ i, 0 < n i) (k : ℕ) (s : ℝ) :
    s + b k - potential n (fun i j => d i j + (b (i+1)-b i)) k =
    s - potential n d k + b 0 := by
  have step : ∀ k, potential n (fun i j => d i j + (b (i+1)-b i)) k =
      potential n d k + (b k - b 0) := by
    intro t
    induction t with
    | zero => simp [potential]
    | succ i ih =>
      unfold potential at *
      rw [Finset.sum_range_succ,Finset.sum_range_succ,ih,shiftedMean _ _ _ (hn i)]
      ring
  rw [step]
  ring

/-- Bounded error survives averaging. -/
theorem avgError (n : ℕ) (s : ℕ → ℝ) (c eps : ℝ) (hn : 0 < n)
    (h : ∀ i < n, |s i - c| ≤ eps) : |avg n s - c| ≤ eps := by
  have hp : 0 < (n:ℝ) := by exact_mod_cast hn
  have bound := Finset.sum_le_sum (s:=Finset.range n)
    (fun i hi => h i (Finset.mem_range.mp hi))
  have z := le_trans (Finset.abs_sum_le_sum_abs _ _) bound
  rw [Finset.sum_sub_distrib,Finset.sum_const,Finset.sum_const,
      Finset.card_range,nsmul_eq_mul,nsmul_eq_mul] at z
  unfold avg
  rw [div_sub' _ _ _ hp.ne',abs_div,abs_of_pos hp,div_le_iff₀ hp]
  simpa [mul_comm] using z

/-- Errors in offset estimates can accumulate along the overlap chain. -/
theorem errorGrowth (n : ℕ → ℕ) (d : ℕ → ℕ → ℝ) (b : ℕ → ℝ) (eps : ℝ)
    (hn : ∀ i, 0 < n i)
    (h : ∀ i j, j < n i → |d i j - (b (i+1)-b i)| ≤ eps)
    (k : ℕ) : |potential n d k - (b k - b 0)| ≤ k*eps := by
  induction k with
  | zero => simp [potential]
  | succ k ih =>
    have t := avgError _ _ _ _ (hn k) (h k)
    have step : potential n d (k+1)-(b (k+1)-b 0) =
      (potential n d k - (b k - b 0)) + (avg (n k) (d k) - (b (k+1)-b k)) := by
        unfold potential
        rw [Finset.sum_range_succ]
        ring
    rw [step,Nat.cast_succ,add_mul,one_mul]
    exact (abs_add_le _ _).trans (add_le_add ih t)

theorem strictWin (u v x y b r t : ℝ) (good : |x-(u+b)| ≤ r)
    (bad : |y-(v+b)| ≤ t) (gap : r+t < u-v) : y < x := by
  linarith [(abs_le.mp good).1, (abs_le.mp bad).2]

end EquiSymbol.Scroll
