import Mathlib.Data.Real.Basic
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum

/-! Ordered matches between two sequences of pictured marks.

A mark carries a subprobability on proposed directions. Missing mass need
not match anything. The two histories step by one or two *positions*.
All results here are about real arithmetic, before the fitted page scorer.
-/
namespace EquiSymbol.ReadingLibrary

open Finset

variable {α : Type*}

noncomputable def hit (alphabet : Finset α) (x y : α → ℝ) : ℝ :=
  ∑ a ∈ alphabet, x a * y a

def Ink (s : Finset α) (x : α → ℝ) : Prop :=
  (∀ i ∈ s, 0 ≤ x i ∧ x i ≤ 1) ∧ (∑ i ∈ s, x i) ≤ 1

/-- A posting event can be absent only when its product vanishes.
In particular summing the intersection counts a collision exactly once. -/
theorem posting (t s : Finset α) (x y : α → ℝ) (sub : t ⊆ s)
    (skip : ∀ i ∈ s, i ∉ t → x i = 0 ∨ y i = 0) :
    hit t x y = hit s x y := by
  apply sum_subset sub
  intro i hi hn
  exact mul_eq_zero.mpr (skip i hi hn)

theorem match_range (s : Finset α) (x y : α → ℝ) (hx : Ink s x) (hy : Ink s y) :
    0 ≤ hit s x y ∧ hit s x y ≤ 1 := by
  constructor
  · exact sum_nonneg fun i hi => mul_nonneg (hx.1 i hi).1 (hy.1 i hi).1
  · apply le_trans _ hx.2
    exact sum_le_sum fun i hi =>
      mul_le_of_le_one_right (hx.1 i hi).1 (hy.1 i hi).2

/-- An alphabet-independent error budget. Only two sums of probability
weights enter, even if there are thousands of possible marks. -/
theorem shift (s : Finset α) (x y u v : α → ℝ)
    (hu : Ink s u) (hy : Ink s y) (δ : ℝ) (d : 0 ≤ δ)
    (a : ∀ i ∈ s, x i - u i ≤ δ) (b : ∀ i ∈ s, y i - v i ≤ δ) :
    hit s x y - hit s u v ≤ 2*δ := by
  unfold hit
  rw [← sum_sub_distrib]
  calc
    _ ≤ ∑ i ∈ s, (δ * y i + δ * u i) := by
      refine sum_le_sum ?_
      intro i hi
      nlinarith [mul_le_mul_of_nonneg_right (a i hi) (hy.1 i hi).1,
        mul_le_mul_of_nonneg_right (b i hi) (hu.1 i hi).1]
    _ ≤ 2*δ := by
      rw [sum_add_distrib, ← mul_sum, ← mul_sum]
      nlinarith [mul_le_mul_of_nonneg_left hy.2 d,
        mul_le_mul_of_nonneg_left hu.2 d]

theorem match_error (s : Finset α) (x y u v : α → ℝ)
    (hx : Ink s x) (hy : Ink s y) (hu : Ink s u) (hv : Ink s v)
    (δ : ℝ) (d : 0 ≤ δ) (a : ∀ i ∈ s, |x i - u i| ≤ δ)
    (b : ∀ i ∈ s, |y i - v i| ≤ δ) :
    |hit s x y - hit s u v| ≤ 2*δ := by
  have upper := shift s x y u v hu hy δ d (fun i hi => (abs_le.mp (a i hi)).2)
    (fun i hi => (abs_le.mp (b i hi)).2)
  have lower := shift s u v x y hx hv δ d
    (fun i hi => by linarith [(abs_le.mp (a i hi)).1])
    (fun i hi => by linarith [(abs_le.mp (b i hi)).1])
  exact abs_le.mpr ⟨by linarith,upper⟩

/-- Either outcome of rounding a proposed direction is within one tick,
assuming its pre-rounding value lies between the integer neighbours. -/
theorem one_tick (p : ℝ) (k : ℕ) (h : (k:ℝ) ≤ 255*p)
    (r : 255*p ≤ (k:ℝ) + 1) (m : ℕ) (sel : m = k ∨ m = k+1) :
    |p - (m:ℝ)/255| ≤ 1/255 := by
  rcases sel with rfl | rfl
  · exact abs_le.mpr ⟨by linarith,by linarith⟩
  · push_cast
    exact abs_le.mpr ⟨by linarith,by linarith⟩

abbrev Table := ℕ → ℤ → ℝ

def Valid (f : Table) := ∀ i p, 0 ≤ f i p ∧ f i p ≤ 1

noncomputable def chain (m : Table) : ℕ → ℤ → ℝ
  | 0, _ => 1
  | n+1, p => m n p * (4 * chain m n (p-1) + chain m n (p-2))/5

theorem chain_range (m : Table) (h : Valid m) (n : ℕ) (p : ℤ) :
    0 ≤ chain m n p ∧ chain m n p ≤ 1 := by
  induction n generalizing p with
  | zero => simp [chain]
  | succ n ih =>
    have a := ih (p-1)
    have b := ih (p-2)
    have c := h n p
    rw [chain]
    have q : 0 ≤ 4 * chain m n (p-1) + chain m n (p-2) := by linarith
    constructor
    · exact div_nonneg (mul_nonneg c.1 q) (by norm_num)
    · linarith [mul_le_mul_of_nonneg_right c.2 q]

/-- Dropping unvisited positions in a sparse accumulator is exact. -/
theorem absent (m : Table) (n : ℕ) (p : ℤ) (e : m n p = 0) :
    chain m (n+1) p = 0 := by simp [chain,e]

/-- The third channel of the two-stage recurrence sums all four ordered
placements of three consecutive query marks, allowing one skipped site per step. -/
theorem paths (m : Table) (p : ℤ) :
    chain m 3 p = m 2 p * (
      16 * m 1 (p-1) * m 0 (p-2) + 4 * m 1 (p-1) * m 0 (p-3)
      + 4 * m 1 (p-2) * m 0 (p-3) + m 1 (p-2) * m 0 (p-4)) / 25 := by
  have h1 : p-1-1=p-2 := by omega
  have h2 : p-1-2=p-3 := by omega
  have h3 : p-2-1=p-3 := by omega
  have h4 : p-2-2=p-4 := by omega
  simp only [chain,h1,h2,h3,h4]
  ring

/-- Even arbitrarily long runs cannot cross two empty sites. -/
theorem isolate (x y : Table) (k : ℤ)
    (same : ∀ n p, k ≤ p → x n p = y n p)
    (gap : ∀ n p, k-2 ≤ p → p < k → x n p = 0 ∧ y n p = 0)
    (n : ℕ) (p : ℤ) (start : k-2 ≤ p) :
    chain x n p = chain y n p := by
  induction n generalizing p with
  | zero => simp [chain]
  | succ n ih =>
    by_cases h : k ≤ p
    · rw [chain,chain,same n p h,ih (p-1) (by omega),ih (p-2) (by omega)]
    · have g := gap n p start (by omega)
      rw [absent x n p g.1, absent y n p g.2]

/-- One empty position still allows a spurious cross-page pair. -/
theorem one_gap_leaks :
    chain (fun i p => if (i = 0 ∧ p = 0) ∨ (i = 1 ∧ p = 2) then 1 else 0) 2 2
      = 1/5 := by norm_num [chain]

theorem chain_shift (x y : Table) (hx : Valid x) (hy : Valid y)
    (ε : ℝ) (nonneg : 0 ≤ ε) (diff : ∀ i p, x i p - y i p ≤ ε) (n : ℕ) (p : ℤ) :
    chain x n p - chain y n p ≤ (n:ℝ)*ε := by
  induction n generalizing p with
  | zero => simp [chain]
  | succ n ih =>
    have a := ih (p-1)
    have b := ih (p-2)
    let u := 4 * chain x n (p-1) + chain x n (p-2)
    let v := 4 * chain y n (p-1) + chain y n (p-2)
    have du : u - v ≤ 5 * (n:ℝ)*ε := by
      simp only [u,v]
      linarith
    have nv : 0 ≤ v := by
      simp only [v]
      linarith [(chain_range y hy n (p-1)).1,(chain_range y hy n (p-2)).1]
    have hv : v ≤ 5 := by
      simp only [v]
      linarith [(chain_range y hy n (p-1)).2,(chain_range y hy n (p-2)).2]
    have d : x n p * (u - v) ≤ 5 * (n:ℝ)*ε := by
      exact le_trans (mul_le_mul_of_nonneg_left du (hx n p).1)
        (mul_le_of_le_one_left (mul_nonneg (mul_nonneg (by norm_num) (Nat.cast_nonneg n)) nonneg) (hx n p).2)
    have step : (x n p - y n p)*v ≤ 5*ε := by
      have e := diff n p
      nlinarith [mul_le_mul_of_nonneg_right e nv, mul_le_mul_of_nonneg_left hv nonneg]
    rw [chain,chain]
    push_cast
    simp only [u,v] at d step
    linarith


/-- Alphabet-independent absolute uncertainty of a run of n matching
directions. A blank or rejected symbol may use a zero subdistribution. -/
theorem chain_rounded (s : Finset α) (x u : ℕ → α → ℝ) (y v : ℤ → α → ℝ)
    (hx : ∀ i, Ink s (x i)) (hu : ∀ i, Ink s (u i))
    (hy : ∀ j, Ink s (y j)) (hv : ∀ j, Ink s (v j))
    (a : ∀ i k, k ∈ s → |x i k - u i k| ≤ 1/255)
    (b : ∀ j k, k ∈ s → |y j k - v j k| ≤ 1/255)
    (n : ℕ) (p : ℤ) :
    |chain (fun i j => hit s (x i) (y j)) n p -
     chain (fun i j => hit s (u i) (v j)) n p| ≤ 2*(n:ℝ)/255 := by
  let f : Table := fun i j => hit s (x i) (y j)
  let g : Table := fun i j => hit s (u i) (v j)
  have h : Valid f := fun i j => match_range s _ _ (hx i) (hy j)
  have l : Valid g := fun i j => match_range s _ _ (hu i) (hv j)
  have t : ∀ i j, |f i j - g i j| ≤ 2*(1/255) :=
    fun i j => match_error s _ _ _ _ (hx i) (hy j) (hu i) (hv j)
      (1/255) (by norm_num) (a i) (b j)
  have fw := chain_shift f g h l (2*(1/255)) (by norm_num)
    (fun i j => (abs_le.mp (t i j)).2) n p
  have bw := chain_shift g f l h (2*(1/255)) (by norm_num)
    (fun i j => by linarith [(abs_le.mp (t i j)).1]) n p
  change |chain f n p - chain g n p| ≤ _
  exact abs_le.mpr ⟨by linarith,by linarith⟩

/-- A margin test on two local three-mark runs. No assertion about the
fitted page score, whose pooling and corpus weights need separate bounds. -/
theorem stable_local (a b x y : ℝ) (ea : |a - x| ≤ 6/255)
    (eb : |b - y| ≤ 6/255) (gap : 12/255 < x-y) : b < a := by
  linarith [(abs_le.mp ea).1,(abs_le.mp eb).2]

end EquiSymbol.ReadingLibrary
