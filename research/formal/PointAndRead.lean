import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith

/-! A pointer into the question and a list of requested captions can make
correlated errors. A finite hidden state may determine both. A partial
scan of pointer cells retains the unconditional mass on their actual
optical readings, including separate cells pointing to the same glyph. -/

noncomputable section
open Finset
open scoped Classical
namespace EquiSymbol.PointAndRead

variable {Ω K H L : Type}

def mass (s : Finset Ω) (p : Ω → ℝ) (A : Ω → Prop) : ℝ :=
  ∑ w ∈ s, if A w then p w else 0

theorem inclusion (s : Finset Ω) (p : Ω → ℝ) (hg : ∀ w ∈ s, 0 ≤ p w)
    (A B : Ω → Prop) (sub : ∀ w ∈ s, A w → B w) :
    mass s p A ≤ mass s p B := by
  apply sum_le_sum
  intro w hw
  have h := hg w hw
  by_cases a : A w
  · simp [a, sub w hw a]
  · by_cases b : B w <;> simp [a,b,h]

theorem joint (s : Finset Ω) (p : Ω → ℝ) (hg : ∀ w ∈ s, 0 ≤ p w)
    (unit : ∑ w ∈ s, p w = 1) (A B : Ω → Prop) :
    mass s p A + mass s p B ≤ 1 + mass s p (fun w => A w ∧ B w) := by
  unfold mass
  rw [← unit, ← sum_add_distrib, ← sum_add_distrib]
  apply sum_le_sum
  intro w hw
  have h := hg w hw
  by_cases a : A w <;> by_cases b : B w <;> simp [a,b,h]

theorem disjoint (s : Finset Ω) (p : Ω → ℝ) (hg : ∀ w ∈ s, 0 ≤ p w)
    (unit : ∑ w ∈ s, p w = 1) (A B : Ω → Prop)
    (no : ∀ w, A w → B w → False) :
    mass s p A + mass s p B ≤ 1 := by
  have h := joint s p hg unit A B
  have eq : mass s p (fun w => A w ∧ B w) = 0 := by
    apply sum_eq_zero
    intro w _
    rw [if_neg]
    exact fun t => no w t.1 t.2
  simpa [eq] using h

/-- The sum over inspected addresses is legitimate even when their displayed
titles coincide. No probability from the uninspected set is reassigned. -/
theorem pool (s : Finset Ω) (p : Ω → ℝ) (hg : ∀ w ∈ s, 0 ≤ p w)
    (spot : Ω → K) (read : K → H) (t : H)
    (seen : Finset K) (checked : ∀ k ∈ seen, read k = t) :
    (∑ k ∈ seen, mass s p (fun w => spot w = k)) ≤
      mass s p (fun w => read (spot w) = t) := by
  unfold mass
  rw [sum_comm]
  apply sum_le_sum
  intro w hw
  by_cases a : spot w ∈ seen
  · rw [if_pos (checked _ a), sum_eq_single_of_mem (spot w) a]
    · simp
    · intro k _ h
      exact if_neg (Ne.symm h)
  · have hz : (∑ k ∈ seen, if spot w = k then p w else 0) = 0 := by
      apply sum_eq_zero
      intro k hk
      exact if_neg (fun e : spot w = k => a (e.symm ▸ hk))
    rw [hz]
    split
    · exact hg w hw
    · exact le_refl _

/-- A certificate for the whole reply. All possible frame paths count,
including those with unsupported lists. The point and path need not be
independent, even after conditioning on the photograph. -/
theorem certified (s : Finset Ω) (p : Ω → ℝ) (hg : ∀ w ∈ s, 0 ≤ p w)
    (unit : ∑ w ∈ s, p w = 1) (spot : Ω → K) (read : K → H)
    (sequence : Ω → L) (t : H) (l : L)
    (seen : Finset K) (checked : ∀ k ∈ seen, read k = t)
    (accept : 3/2 < (∑ k ∈ seen, mass s p (fun w => spot w = k)) +
       mass s p (fun w => sequence w = l)) :
    1/2 < mass s p (fun w => read (spot w) = t ∧ sequence w = l) := by
  have h := pool s p hg spot read t seen checked
  have hh := joint s p hg unit (fun w => read (spot w) = t)
    (fun w => sequence w = l)
  linarith

theorem unique (s : Finset Ω) (p : Ω → ℝ) (hg : ∀ w ∈ s, 0 ≤ p w)
    (unit : ∑ w ∈ s, p w = 1) (answer : Ω → H × L) (a b : H × L)
    (different : a ≠ b) (win : 1/2 < mass s p (fun w => answer w = a)) :
    mass s p (fun w => answer w = b) < mass s p (fun w => answer w = a) := by
  have h := disjoint s p hg unit (fun w => answer w = a)
    (fun w => answer w = b) (fun _ e f => different (e.symm.trans f))
  linarith

/-- The bound is attained by a four-outcome joint law. Here u is the
complete title margin. A failure with a partial scan can still be remedied
by reading another address. -/
theorem sharp (u v : ℝ) (hu : 0 ≤ u) (hu' : u ≤ 1)
    (hv : 0 ≤ v) (hv' : v ≤ 1) :
    ∃ a b c d : ℝ, 0 ≤ a ∧ 0 ≤ b ∧ 0 ≤ c ∧ 0 ≤ d ∧
      a + b + c + d = 1 ∧ a + b = u ∧ a + c = v ∧
      a = max 0 (u + v - 1) ∧ (1/2 < a ↔ 3/2 < u + v) := by
  by_cases h : 0 ≤ u+v-1
  · refine ⟨u+v-1, 1-v, 1-u, 0, ?_⟩
    rw [max_eq_right h]
    refine ⟨h, by linarith, by linarith, le_rfl, by linarith, by linarith, by linarith, rfl, ?_⟩
    constructor <;> intro h1 <;> linarith
  · refine ⟨0, u, v, 1-u-v, ?_⟩
    rw [max_eq_left (le_of_not_ge h)]
    refine ⟨le_rfl, hu, hv, by linarith, by linarith, by linarith, by linarith, rfl, ?_⟩
    constructor <;> intro h1 <;> linarith

theorem cannotCertify (u v remainder : ℝ)
    (small : u + v + remainder ≤ 3/2)
    (more : ℝ) (upper : more ≤ remainder) :
    ¬ 3/2 < u + more + v := by linarith

end EquiSymbol.PointAndRead
