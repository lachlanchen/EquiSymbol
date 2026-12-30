import Mathlib.Data.Real.Basic
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith

/-!
The deterministic limit of the workstation's overlapping-pattern reader.
A product of Kronecker factors is one matching run. A column sums over
distinct query runs. In the opposite direction, compute the chance of at
least one occurrence, even when occurrences overlap. The same result
holds with any set of proper borders and any real tail multipliers.
-/
noncomputable section
namespace EquiSymbol.PortableRuns
open Finset

variable {A I : Type} [DecidableEq A] [Fintype I]

def agree (u v : I → A) : ℝ := ∏ i, if u i = v i then (1 : ℝ) else 0

theorem whole (u v : I → A) :
    agree u v = if u = v then 1 else 0 := by
  by_cases h : u = v
  · subst v
    simp [agree]
  · rw [if_neg h]
    obtain ⟨i, hi⟩ : ∃ i, u i ≠ v i := by
      by_contra h0
      apply h
      funext j
      by_contra hj
      exact h0 ⟨j, hj⟩
    exact Finset.prod_eq_zero (Finset.mem_univ i) (if_neg hi)

theorem column (patterns : Finset (I → A)) (w : I → A) :
    ∑ p ∈ patterns, agree p w = if w ∈ patterns then 1 else 0 := by
  simp only [whole]
  rw [Finset.sum_ite_eq']

theorem repeated {J : Type} (indices : Finset J) (f : J → I → A) (w : I → A) :
    (∑ p ∈ indices.image f, agree p w) = 1 ↔ ∃ j ∈ indices, f j = w := by
  rw [column, ← Finset.mem_image]
  split <;> simp_all

def remainder (hits : ℕ → Prop) (n : ℕ) : ℝ := by
  classical
  exact if ∃ j < n, hits j then 0 else 1

def adjust (borders : ℕ → Finset ℕ) (coef : ℕ → ℕ → ℝ)
    (v : ℕ → ℝ) (j : ℕ) : ℝ :=
  ∑ d ∈ borders j, (v (j-d) - v (j-d+1)) * coef j d

variable (hits : ℕ → Prop) [DecidablePred hits]
variable (borders : ℕ → Finset ℕ) (coef : ℕ → ℕ → ℝ)
variable (lag : ℕ → ℕ) (v : ℕ → ℝ)

def step (j : ℕ) : ℝ :=
  min (v j) (max 0 (v (lag j) * (if hits j then (1 : ℝ) else 0) -
    adjust borders coef v j))

theorem first_step {n : ℕ} (now : ∀ j ≤ n, v j = 1)
    (proper : ∀ d ∈ borders n, 0 < d ∧ d ≤ n) (delay : lag n ≤ n) :
    step hits borders coef lag v n = if hits n then 1 else 0 := by
  have h : adjust borders coef v n = 0 := by
    apply Finset.sum_eq_zero
    intro d hd
    obtain ⟨hd1, hd2⟩ := proper d hd
    rw [now _ (Nat.sub_le _ _), now _ (by omega)]
    simp
  by_cases hw : hits n <;>
    simp [step, now n le_rfl, now _ delay, hw, h]

theorem stopped_step {n : ℕ} (empty : v n = 0) :
    step hits borders coef lag v n = 0 := by
  unfold step
  rw [empty]
  exact min_eq_left (le_max_left _ _)

theorem exact_recurrence
    (proper : ∀ n, ∀ d ∈ borders n, 0 < d ∧ d ≤ n)
    (delay : ∀ n, lag n ≤ n) (init : v 0 = 1)
    (update : ∀ n, v (n+1) = v n - step hits borders coef lag v n) :
    ∀ n, v n = remainder hits n := by
  classical
  intro n
  induction n using Nat.strong_induction_on with
  | h n ih =>
    cases n with
    | zero => simp [init, remainder]
    | succ j =>
      rw [update]
      by_cases early : ∃ k < j, hits k
      · have h : v j = 0 := by
          rw [ih j (Nat.lt_succ_self _)]
          simp [remainder, early]
        have more : ∃ k < j+1, hits k := by
          obtain ⟨k, hk, ok⟩ := early
          exact ⟨k, by omega, ok⟩
        rw [stopped_step hits borders coef lag v h, h]
        simp [remainder, more]
      · have fresh : ∀ i ≤ j, v i = 1 := by
          intro i hi
          have none : ¬∃ k < i, hits k := by
            rintro ⟨k,hk,h⟩
            exact early ⟨k, lt_of_lt_of_le hk hi,h⟩
          rw [ih i (by omega)]
          simp [remainder, none]
        have endhit : (∃ k < j+1, hits k) ↔ hits j := by
          constructor
          · rintro ⟨k,hk,h⟩
            by_cases hkj : k = j
            · exact hkj ▸ h
            exact False.elim (early ⟨k, by omega,h⟩)
          · exact fun h => ⟨j, by omega,h⟩
        rw [first_step hits borders coef lag v fresh (proper j) (delay j), fresh j le_rfl]
        by_cases h : hits j <;> simp [remainder,endhit,h]

theorem row
    (proper : ∀ n, ∀ d ∈ borders n, 0 < d ∧ d ≤ n)
    (delay : ∀ n, lag n ≤ n) (init : v 0 = 1)
    (update : ∀ n, v (n+1) = v n - step hits borders coef lag v n)
    (n : ℕ) :
    ∑ j ∈ range n, step hits borders coef lag v j = 1 - remainder hits n := by
  rw [← exact_recurrence hits borders coef lag v proper delay init update n]
  induction n with
  | zero => simp [init]
  | succ j ih =>
    rw [sum_range_succ, ih, update]
    linarith

end EquiSymbol.PortableRuns
