import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.FieldSimp

/-!
z is the mass of all correct occurrences. Partition the wrong intervals
by which correct endpoints they share. a shares only a start, b only an
end, c both (possibly from different occurrences). Disjoint intervals
are outside both conditional experiments.
-/
noncomputable section
open Real
namespace EquiSymbol.QuoteEnds

def loss (z a b c : ℝ) : ℝ :=
  (log ((z+a+c)/z) + log ((z+b+c)/z)) / 2

theorem product (z a b c : ℝ) (hz : 0 < z)
    (ha : 0 ≤ a) (hb : 0 ≤ b) (hc : 0 ≤ c) :
    exp (2 * loss z a b c) * z^2 =
      z*(z+a+b+c) + z*c + (a+c)*(b+c) := by
  unfold loss
  rw [mul_div_cancel₀ _ (by norm_num : (2:ℝ) ≠ 0), exp_add,
      exp_log (by positivity), exp_log (by positivity)]
  field_simp
  ring

theorem union_bound (z a b c : ℝ) (hz : 0 < z)
    (ha : 0 ≤ a) (hb : 0 ≤ b) (hc : 0 ≤ c) :
    a+b+c ≤ (exp (2 * loss z a b c) - 1)*z := by
  apply le_of_mul_le_mul_left _ hz
  nlinarith only [product z a b c hz ha hb hc,
    mul_nonneg hz.le hc, mul_nonneg (add_nonneg ha hc) (add_nonneg hb hc)]

theorem majority (z a b c : ℝ) (hz : 0 < z)
    (ha : 0 ≤ a) (hb : 0 ≤ b) (hc : 0 ≤ c)
    (h : loss z a b c < log 2 / 2) : a+b+c < z := by
  have he := exp_lt_exp.mpr (show 2 * loss z a b c < log 2 by linarith)
  rw [exp_log (by norm_num)] at he
  apply lt_of_le_of_lt (union_bound z a b c hz ha hb hc)
  nlinarith

theorem sharp (z : ℝ) (hz : 0 < z) : loss z z 0 0 = log 2 / 2 := by
  have eq : (z+z)/z = 2 := by
    field_simp
    ring
  simp [loss, eq, hz.ne']

theorem unrelated (d : ℝ) (hd : 1 < d) :
    loss 1 0 0 0 = 0 ∧ 1/(1+d) < d/(1+d) := by
  exact ⟨by simp [loss], div_lt_div_of_pos_right hd (by linarith)⟩

end EquiSymbol.QuoteEnds
