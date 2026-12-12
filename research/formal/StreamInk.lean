import Mathlib.Algebra.BigOperators.Ring
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Data.Fintype.BigOperators

/-!
For an isolated letter, CTC accepts paths with exactly one nonempty interval
of the same letter and all other frames blank. Divide by the probability of
the all-blank path. The odds of the active interval then obey a scalar
recurrence. The common factor cancels when conditioning on a one-letter
output. All statements here are in exact arithmetic.
-/

noncomputable section
namespace EquiSymbol.Ink
open scoped BigOperators
variable {S G : Type} [Fintype S]

def run (odds : ℕ → ℝ) : ℕ → ℝ
 | 0 => 0
 | t+1 => odds t * (1 + run odds t)

def mass (o : ℕ → ℝ) (T : ℕ) := ∑ t ∈ Finset.range T, run o (t+1)

theorem run_nonneg {o : ℕ → ℝ} (ho : ∀ t, 0 ≤ o t) (T : ℕ) :
    0 ≤ run o T := by
  induction T with
  | zero => simp [run]
  | succ t ih =>
    rw [run]
    exact mul_nonneg (ho t) (add_nonneg zero_le_one ih)

theorem mass_nonneg {o : ℕ → ℝ} (ho : ∀ t, 0 ≤ o t) (T : ℕ) :
    0 ≤ mass o T :=
  Finset.sum_nonneg fun t _ => run_nonneg ho (t+1)

/-- Mixtures may use a different conditional distribution at every frame. -/
theorem run_bound {o : ℕ → ℝ} {w : S → ℕ → ℝ}
    (ho : ∀ t, 0 ≤ o t) (hw : ∀ s t, 0 ≤ w s t)
    (unit : ∀ t, ∑ s, w s t = 1) (T : ℕ) :
    (∑ s, run (fun t => o t * w s t) T) ≤ run o T := by
  induction T with
  | zero => simp [run]
  | succ t ih =>
    simp only [run]
    have small (s : S) : run (fun u => o u * w s u) t ≤ run o t :=
      le_trans (Finset.single_le_sum
        (f := fun j => run (fun u => o u * w j u) t)
        (fun j _ => run_nonneg (fun u => mul_nonneg (ho u) (hw j u)) t)
        (Finset.mem_univ s)) ih
    calc
      _ ≤ ∑ s, o t * w s t * (1 + run o t) := by
        refine Finset.sum_le_sum fun s _ => ?_
        exact mul_le_mul_of_nonneg_left (add_le_add_left (small s) 1)
          (mul_nonneg (ho t) (hw s t))
      _ = _ := by rw [← Finset.sum_mul, ← Finset.mul_sum, unit, mul_one]

theorem mass_bound {o : ℕ → ℝ} {w : S → ℕ → ℝ}
    (ho : ∀ t, 0 ≤ o t) (hw : ∀ s t, 0 ≤ w s t)
    (unit : ∀ t, ∑ s, w s t = 1) (T : ℕ) :
    (∑ s, mass (fun t => o t * w s t) T) ≤ mass o T := by
  unfold mass
  rw [Finset.sum_comm]
  exact Finset.sum_le_sum fun t _ => run_bound ho hw unit (t+1)

/-- In every group the bound controls the *sum*, not just each member. -/
theorem omitted {p : G → S → ℝ} {u : G → ℝ}
    (h : ∀ g, ∑ s, p g s ≤ u g) (rest : Finset G) :
    (∑ g ∈ rest, ∑ s, p g s) ≤ ∑ g ∈ rest, u g :=
  Finset.sum_le_sum fun g _ => h g

theorem winner {p : G → S → ℝ} {u : G → ℝ} {best : ℝ} (seen : Finset G)
    (hp : ∀ g s, 0 ≤ p g s) (total : ∀ g, ∑ s, p g s ≤ u g)
    (strict : ∀ g, g ∉ seen → u g < best) (g : G) (s : S)
    (competitive : best ≤ p g s) : g ∈ seen := by
  by_contra out
  have le : p g s ≤ u g := le_trans (Finset.single_le_sum
    (f := p g) (fun i _ => hp g i) (Finset.mem_univ s)) (total g)
  exact (not_le_of_gt (strict g out)) (competitive.trans le)

/-- The model reports lower and upper normalized scores after pruning. -/
theorem posterior {m z omittedMass envelope : ℝ} (hm : 0 ≤ m) (hz : 0 < z)
    (hr : 0 ≤ omittedMass) (hb : omittedMass ≤ envelope) :
    m / (z + envelope) ≤ m / (z + omittedMass) ∧ m / (z + omittedMass) ≤ m / z := by
  constructor
  · exact div_le_div_of_nonneg_left hm (add_pos_of_pos_of_nonneg hz hr) (by linarith)
  · exact div_le_div_of_nonneg_left hm hz (by linarith)

end EquiSymbol.Ink
end
