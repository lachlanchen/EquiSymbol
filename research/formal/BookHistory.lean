import Mathlib.Data.Real.Basic
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
Optical overlap with two lossy observations. The query already has a fixed
finite set of successful readings. Their weights need not sum to one. A
page retains some of its probabilities and an upper bound on the rest.
No statement here identifies the edition, certifies a classifier as
calibrated or validates the geometry of individual drawings.
-/
noncomputable section
namespace EquiSymbol.BookHistory
open Finset
variable {C B : Type*}

/-- Overlap before compressing the page. The query sum is over nominated names. -/
def score (s : Finset C) (q p : C → ℝ) : ℝ := ∑ x ∈ s, q x * p x

def part (keep : C → Bool) (p : C → ℝ) (x : C) := if keep x then p x else 0

def missing (s : Finset C) (q : C → ℝ) (keep : C → Bool) : ℝ :=
  (∑ x ∈ s, q x) - ∑ x ∈ s, part keep q x

theorem missing_sum (s : Finset C) (q : C → ℝ) (keep : C → Bool) :
    missing s q keep = ∑ x ∈ s, if keep x then 0 else q x := by
  rw [missing, ← sum_sub_distrib]
  apply sum_congr rfl
  intro x _
  cases h : keep x <;> simp [part,h]

theorem exact_tail (s : Finset C) (q p : C → ℝ) (keep : C → Bool) :
    score s q p - score s q (part keep p) =
       ∑ x ∈ s, if keep x then 0 else q x * p x := by
  unfold score
  rw [← sum_sub_distrib]
  apply sum_congr rfl
  intro x _
  cases h : keep x <;> simp [part,h]

theorem two_sided (s : Finset C) (q p : C → ℝ) (keep : C → Bool) (cap : ℝ)
    (hq : ∀ x ∈ s, 0 ≤ q x)
    (hp : ∀ x ∈ s, keep x = false → 0 ≤ p x ∧ p x ≤ cap) :
    score s q (part keep p) ≤ score s q p ∧
    score s q p ≤ score s q (part keep p) + missing s q keep * cap := by
  have a := exact_tail s q p keep
  constructor
  · apply sub_nonneg.mp
    rw [a]
    apply sum_nonneg
    intro x hx
    cases b : keep x
    · simpa using mul_nonneg (hq x hx) (hp x hx b).1
    · simp
  · rw [add_comm, ← sub_le_iff_le_add, a, missing_sum, sum_mul]
    apply sum_le_sum
    intro x hx
    cases b : keep x
    · simpa using mul_le_mul_of_nonneg_left (hp x hx b).2 (hq x hx)
    · simp

/-- A strict acceptance preserves the unique full-distribution winner, even
if the omitted names and amounts are different on every page. -/
theorem preserves_winner (s : Finset C) (q : C → ℝ) (p : B → C → ℝ)
    (keep : B → C → Bool) (cap : B → ℝ) (winner : B) (floor : ℝ)
    (hq : ∀ x ∈ s, 0 ≤ q x)
    (hp : ∀ b x, x ∈ s → keep b x = false → 0 ≤ p b x ∧ p b x ≤ cap b)
    (lo : floor < score s q (part (keep winner) (p winner)))
    (gap : ∀ b, b ≠ winner →
       score s q (part (keep b) (p b)) + missing s q (keep b) * cap b <
       score s q (part (keep winner) (p winner))) :
    floor < score s q (p winner) ∧
    ∀ b, b ≠ winner → score s q (p b) < score s q (p winner) := by
  have bounds := fun b => two_sided s q (p b) (keep b) (cap b) hq (hp b)
  refine ⟨lo.trans_le (bounds winner).1, ?_⟩
  intro b h
  exact ((bounds b).2.trans_lt (gap b h)).trans_le (bounds winner).1

/-- Sufficient dense margin for the reduced test to accept, before any
separate question-reliability check. -/
theorem sufficient_gap {a b la lb da db : ℝ}
    (under : a ≤ la + da) (over : lb ≤ b)
    (margin : b + da + db < a) :
    lb + db < la := by linarith

/-- A multiset-only rule must return the same address for a reversal.
The targets are different PDF addresses in one book. -/
theorem twin_exclusion (read : Multiset C → Option B) (u v : Multiset C)
    (swap : u = v) (a b : B) (diff : a ≠ b) :
    ¬(read u = some a ∧ read v = some b) := by
  rintro ⟨hu,hv⟩
  rw [swap,hv] at hu
  exact diff (Option.some.inj hu.symm)

/-- For two independent draws from a common output law, p and q are the
probabilities of the disjoint correct-address events. -/
theorem independent_pair {p q : ℝ} (hp : 0 ≤ p) (hq : 0 ≤ q) (h : p + q ≤ 1) :
    p*q ≤ 1/4 := by
  have hh : (p+q)^2 ≤ 1 := by
    nlinarith [mul_nonneg (add_nonneg hp hq) (sub_nonneg.mpr h)]
  nlinarith [sq_nonneg (p-q)]

/-- If all four calls also use independent randomness, two prints impose
two separate constraints. Invariance is needed only within each print. -/
theorem both_prints {p q r s : ℝ} (hp : 0 ≤ p) (hq : 0 ≤ q) (hr : 0 ≤ r)
    (hs : 0 ≤ s) (hu : p+q ≤ 1) (hv : r+s ≤ 1) :
    (p*q)*(r*s) ≤ 1/16 := by
  have h := mul_le_mul (independent_pair hp hq hu) (independent_pair hr hs hv)
    (mul_nonneg hr hs) (by norm_num : (0:ℝ) ≤ 1/4)
  linarith

end EquiSymbol.BookHistory
