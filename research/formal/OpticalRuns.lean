import Mathlib.Data.Real.Basic
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp

/-!
Optical evidence and an exact normalization for staggered runs.
Coordinates are one-based. Coordinate 0 kills a path. At a step each
axis advances by 1 + Bernoulli(1/4), independently, with a joint
continuation weight of 3/4. Nothing bridges a page boundary.
-/
noncomputable section
namespace EquiSymbol.OpticalRuns
open Finset

/-- Optical posteriors with a common prior, conditional independence under
the match hypothesis, independent mark identities under the alternative. -/
theorem shared_mark {C : Type*} (S : Finset C) (prior f g : C → ℝ)
    (positive : ∀ c ∈ S, 0 < prior c) (a b : ℝ) (ha : 0 < a) (hb : 0 < b) :
    (∑ c ∈ S, ((prior c * f c)/a)*((prior c * g c)/b) / prior c)
      = (∑ c ∈ S, prior c * f c * g c)/(a*b) := by
  rw [sum_div]
  apply sum_congr rfl
  intro i hi
  have := (positive i hi).ne'
  field_simp
  ring

/-- With either observation uninformative, a normalized reading gives
unit evidence. This is an assumption about probabilities, not OCR accuracy. -/
theorem neutral {C : Type*} (S : Finset C) (prior q : C → ℝ)
    (positive : ∀ c ∈ S, 0 < prior c) (hq : ∑ c ∈ S, q c = 1) :
    (∑ c ∈ S, q c * prior c / prior c) = 1 := by
  rw [← hq]
  apply sum_congr rfl
  intro c hc
  exact mul_div_cancel_right₀ _ (positive c hc).ne'

/-- Expectation over the number of skipped marks in k independent gaps. -/
def gaps : ℕ → (ℕ → ℝ) → ℝ
  | 0, f => f 0
  | k+1, f => (3/4)*gaps k f + (1/4)*gaps k (fun r => f (r+1))

theorem gaps_add (k : ℕ) (f g : ℕ → ℝ) :
    gaps k (fun r => f r + g r) = gaps k f + gaps k g := by
  induction k generalizing f g with
  | zero => rfl
  | succ k ih =>
    simp only [gaps]
    rw [ih f g, ih (fun r => f (r+1)) (fun r => g (r+1))]
    ring

theorem gaps_zero (k : ℕ) : gaps k (fun _ => 0) = 0 := by
  induction k with
  | zero => rfl
  | succ k ih => simp only [gaps,ih,mul_zero,add_zero]

/-- The span in sites of k gaps with r skips is k+r+1. -/
def slots (k n : ℕ) : ℝ := gaps k (fun r => ↑(n - (k+r)))
def fits (k n : ℕ) : ℝ := gaps k (fun r => if k+r < n then 1 else 0)

theorem fits_zero (k : ℕ) : fits k 0 = 0 := by
  simp [fits,gaps_zero]

theorem more_gaps (k n : ℕ) :
    fits (k+1) n = 3/4 * fits k (n-1) + 1/4 * fits k (n-2) := by
  unfold fits
  rw [gaps]
  have a : ∀ r : ℕ, k+1+r < n ↔ k+r < n-1 := by intro r; omega
  have b : ∀ r : ℕ, k+(r+1) < n-1 ↔ k+r < n-2 := by intro r; omega
  simp only [a,b]

theorem slots_step (k n : ℕ) :
    slots k (n+1) = slots k n + fits k (n+1) := by
  unfold slots fits
  rw [← gaps_add]
  congr 1
  funext r
  split
  · rw [show n + 1 - (k+r) = n - (k+r) + 1 by omega]
    simp
  · simp [show n+1-(k+r) = 0 by omega, show n-(k+r) = 0 by omega]

theorem axis (k n : ℕ) :
    (∑ i ∈ range n, fits k (i+1)) = slots k n := by
  induction n with
  | zero => simp [slots,gaps_zero]
  | succ n ih => rw [sum_range_succ,ih,slots_step]

abbrev Image := ℕ → ℕ → ℝ
def site (b : Image) (i j : ℕ) := if 0 < i ∧ 0 < j then b i j else 0

def extend (u : Image) (i j : ℕ) :=
  (27 * u (i-1) (j-1) + 9 * u (i-2) (j-1) +
    9 * u (i-1) (j-2) + 3 * u (i-2) (j-2))/64

/-- A fixed number of steps at a single endpoint. -/
def layer (b : Image) : ℕ → Image
  | 0 => site b
  | d+1 => fun i j => site b i j * extend (layer b d) i j

/-- Evaluate every permitted length together with a fresh start at each site. -/
def run (b : Image) : ℕ → Image
  | 0 => site b
  | d+1 => fun i j => site b i j * (1 + extend (run b d) i j)

theorem roll (b : Image) (d i j : ℕ) :
    run b d i j = ∑ k ∈ range (d+1), layer b k i j := by
  induction d generalizing i j with
  | zero => simp [run,layer]
  | succ d ih =>
    rw [run,sum_range_succ']
    simp only [layer,extend,ih,← sum_div,← mul_sum, sum_add_distrib]
    ring

def flat : Image := fun _ _ => 1

theorem factor (k i j : ℕ) :
    layer flat k i j = (3/4:ℝ)^k * fits k i * fits k j := by
  induction k generalizing i j with
  | zero =>
    simp only [layer,site,flat,fits,gaps,zero_add,pow_zero,one_mul]
    split_ifs <;> first | omega | ring
  | succ k ih =>
    by_cases h : 0 < i ∧ 0 < j
    · simp only [layer,site,flat,h,and_self,if_true,one_mul,extend,ih,more_gaps,pow_succ]
      ring
    · have x : i=0 ∨ j=0 := by omega
      rcases x with s|s
      · subst i; simp [layer,site,fits_zero]
      · subst j; simp [layer,site,fits_zero]

/-- On arbitrary marks, a mismatch (including a missing shared direction)
kills not just this length but every continuation through this endpoint. -/
theorem sparse (b : Image) (d i j : ℕ) (h : b i j = 0) :
    run b d i j = 0 := by
  cases d <;> simp [run,site,h]

/-- Normalizing by the path mass costs two one-dimensional placement tables.
The path-length cap is inclusive of d gaps, hence d+1 aligned positions. -/
theorem normalization (n m d : ℕ) :
    (∑ i ∈ range n, ∑ j ∈ range m, run flat d (i+1) (j+1)) =
      ∑ k ∈ range (d+1), (3/4:ℝ)^k * slots k n * slots k m := by
  simp_rw [roll,factor]
  simp_rw [sum_comm (s:=range m) (t:=range (d+1))]
  rw [sum_comm]
  apply sum_congr rfl
  intro k _
  simp_rw [← mul_sum,axis]
  rw [← sum_mul,← mul_sum,axis]

/-- No continuation survives once it has exhausted the question. -/
theorem width_limit (b : Image) (d i j : ℕ) (h : i ≤ d) :
    layer b d i j = 0 := by
  induction d generalizing i j with
  | zero =>
    have hi : i = 0 := by omega
    simp [layer,site,hi]
  | succ d ih =>
    have h1 : i-1 ≤ d := by omega
    have h2 : i-2 ≤ d := by omega
    simp [layer,extend,ih (i-1) _ h1,ih (i-2) _ h2]

theorem previous_slots (k n : ℕ) :
    slots (k+1) n = 3/4 * slots k (n-1) + 1/4 * slots k (n-2) := by
  have a : ∀ r : ℕ, n-(k+1+r) = n-1-(k+r) := by intro r; omega
  have b : ∀ r : ℕ, n-1-(k+(r+1)) = n-2-(k+r) := by intro r; omega
  unfold slots
  rw [gaps]
  simp only [a,b]

/-- Away from the boundary the clipped placement count is affine. -/
theorem interior (k n : ℕ) (h : 2*k ≤ n) :
    slots k n = (n : ℝ) - 5*(k:ℝ)/4 := by
  induction k generalizing n with
  | zero => simp [slots,gaps]
  | succ k ih =>
    rw [previous_slots,ih (n-1) (by omega),ih (n-2) (by omega)]
    rw [Nat.cast_sub (show 1 ≤ n by omega),Nat.cast_sub (show 2 ≤ n by omega)]
    push_cast
    ring

theorem slots_nonneg (k n : ℕ) : 0 ≤ slots k n := by
  induction k generalizing n with
  | zero => simp [slots,gaps]
  | succ k ih =>
    rw [previous_slots]
    exact add_nonneg (mul_nonneg (by norm_num) (ih _)) (mul_nonneg (by norm_num) (ih _))

theorem nonempty (n m d : ℕ) (hn : 0 < n) (hm : 0 < m) :
    0 < ∑ i ∈ range n, ∑ j ∈ range m, run flat d (i+1) (j+1) := by
  rw [normalization]
  apply sum_pos'
  · intro k _
    exact mul_nonneg (mul_nonneg (pow_nonneg (by norm_num) k) (slots_nonneg _ _))
      (slots_nonneg _ _)
  · refine ⟨0,by simp,?_⟩
    simpa [slots,gaps] using mul_pos (Nat.cast_pos.mpr hn : (0:ℝ) < n)
      (Nat.cast_pos.mpr hm : (0:ℝ) < m)

end EquiSymbol.OpticalRuns
