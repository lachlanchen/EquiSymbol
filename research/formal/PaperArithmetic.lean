import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp
import Mathlib.Data.Real.Basic

/-!
A view is a way of finding an address. Overlaps change the probabilities
of the physical calculations if the views themselves are counted.
The stability bound applies to recomputing the same action distribution.
-/

noncomputable section
open Finset
namespace EquiSymbol.PaperArithmetic

variable {ι α : Type} [Fintype ι] [DecidableEq α]

/-- The sum of equal shares is the original unnormalised weight.
    For a pair the number of sightings factors over its two distinct ends. -/
theorem one_address (w m n : ℝ) (hm : 0 < m) (hn : 0 < n) :
    (m*n) * (w / (m*n)) = w := by
  field_simp

theorem reweight_ratio (a b u v z : ℝ) (hb : 0 < b)
    (hv : 0 < v) (hz : 0 < z) :
    (a*u/z) / (b*v/z) = (a/b) * (u/v) := by
  field_simp

omit [Fintype ι] in
theorem no_view_bias (w m : ι → ℝ)
    (hw : ∀ i, 0 < w i) {s t : ℝ} (hs : 0 < s) (ht : 0 < t) :
    (∀ i, w i * m i / t = w i / s) ↔ (∀ i, m i = t / s) := by
  constructor
  · intro h i
    have a := h i
    have b := hw i
    field_simp at a ⊢
    nlinarith
  · intro h i
    rw [h i]
    field_simp
    ring

theorem duplicate_reversal :
    (3:ℝ)/5 > 2/5 ∧ (3:ℝ)/5 < 2*(2/5) := by constructor <;> linarith

/-- A rank comparison cannot distinguish order-preserving scales. -/
theorem order_sites (v : ι → ℝ) (f : ℝ → ℝ) (hf : StrictMono f) (k : ι) :
    univ.filter (fun i => f (v i) < f (v k)) =
      univ.filter (fun i => v i < v k) := by
  ext i
  simp [hf.lt_iff_lt]

def mass (p : ι → ℝ) (write : ι → α) (a : α) :=
  ∑ i, if write i = a then p i else 0

def moved (p : ι → ℝ) (write next : ι → α) :=
  ∑ i, if write i = next i then 0 else p i

/-- For a fixed law on actions, a change of outcome moves at most the mass
    of the affected actions. Every action is counted at most once. -/
theorem rebound (p : ι → ℝ) (hp : ∀ i, 0 ≤ p i) (write next : ι → α) (a : α) :
    mass p write a ≤ mass p next a + moved p write next := by
  unfold mass moved
  rw [← sum_add_distrib]
  apply sum_le_sum
  intro i _
  by_cases same : write i = next i
  · simp [same]
  · rw [if_neg same]
    split_ifs <;> linarith [hp i]

/-- Certify a still-unique modal strip after rebinding operands. -/
theorem still_wins (p : ι → ℝ) (hp : ∀ i, 0 ≤ p i)
    (write next : ι → α) (a b : α)
    (gap : mass p write b + 2*moved p write next < mass p write a) :
    mass p next b < mass p next a := by
  have opposite : moved p next write = moved p write next := by
    unfold moved
    apply sum_congr rfl
    intro i _
    simp [eq_comm]
  linarith [rebound p hp write next a, rebound p hp next write b]

end EquiSymbol.PaperArithmetic
