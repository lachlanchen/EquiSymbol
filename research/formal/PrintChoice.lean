import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum

/-! Repeated presentations of one problem.
A table can consist of non-negative counts or masses. The paired unit is
a problem. Disagreement here refers to correctness, not to answer wording.
No independence of the prints is assumed. -/

namespace EquiSymbol.PrintChoice

structure Table where
  both : ℝ
  one : ℝ
  two : ℝ
  neither : ℝ
  h00 : 0 ≤ neither
  h10 : 0 ≤ one
  h01 : 0 ≤ two
  h11 : 0 ≤ both

variable (p q : Table)

def first (x : Table) := x.both + x.one
def second (x : Table) := x.both + x.two
def switches (x : Table) := x.one + x.two
def total (x : Table) := x.both + x.one + x.two + x.neither

theorem accounting : 2*p.both = first p + second p - switches p := by
  unfold first second switches
  linarith

theorem gain_iff :
    q.both < p.both ↔ switches p - switches q <
    (first p - first q) + (second p - second q) := by
  constructor <;> intro h <;> linarith [accounting p, accounting q]

theorem lower : first p + second p - total p ≤ p.both := by
  unfold first second total
  linarith [p.h00]

theorem upper : p.both ≤ min (first p) (second p) :=
  le_min (le_add_of_nonneg_right p.h10) (le_add_of_nonneg_right p.h01)

theorem guaranteed (h : total p + min (first q) (second q) < first p + second p) :
    q.both < p.both := by linarith [lower p, upper q]

/-- With an additive tolerance on each marginal the gap can be large even if
both single-print regrets are zero. Requires a bound only on the two margins. -/
theorem regret (a b : ℝ) (h : first q ≤ first p + a)
    (k : second q ≤ second p + b) :
    2*(q.both - p.both) ≤ total p + a + b := by
  unfold first at h
  unfold second at k
  unfold total
  linarith [p.h00, p.h11, q.h10, q.h01]

theorem sharp :
    ∃ x y : Table, total x = 1 ∧ total y = 1 ∧ first x = first y ∧
    second x = second y ∧ 2 * (y.both - x.both) = 1 := by
  refine ⟨⟨0, 1/2, 1/2, 0, by norm_num, by norm_num, by norm_num, by norm_num⟩,
          ⟨1/2, 0, 0, 1/2, by norm_num, by norm_num, by norm_num, by norm_num⟩, ?_⟩
  norm_num [total, first, second]

theorem strict_reversal :
    ∃ x y : Table, total x = 5 ∧ total y = 5 ∧ first y < first x ∧
    second y < second x ∧ x.both < y.both := by
  refine ⟨⟨1, 2, 2, 0, by norm_num, by norm_num, by norm_num, by norm_num⟩,
          ⟨2, 0, 0, 3, by norm_num, by norm_num, by norm_num, by norm_num⟩, ?_⟩
  norm_num [total, first, second]

end EquiSymbol.PrintChoice
