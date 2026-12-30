import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp

/-!
Each occurrence of a physical mark is placed in one run.  The same mark can
appear in runs from several overlapping windows.  A slot aggregates vectors,
so all identities apply coordinatewise.  The last two effects apply to the
final scalar score, including intervening nonlinear operations.
-/
noncomputable section
namespace EquiSymbol.FieldCommunication
open Finset Real
variable {M R S : Type} [Fintype M] [Fintype R] [Fintype S]

/-- Positive covers consist only of runs which include that document mark. -/
def share (cover : M → Finset R) (i : M) (r : R) [DecidableEq R] : ℝ :=
  if r ∈ cover i then 1 / ((cover i).card : ℝ) else 0

omit [Fintype M] in
theorem one_vote [DecidableEq R] (cover : M → Finset R)
    (i : M) (hi : (cover i).Nonempty) : ∑ r, share cover i r = 1 := by
  have h : (0 : ℝ) < (cover i).card := by exact_mod_cast card_pos.mpr hi
  unfold share
  rw [← sum_filter]
  have h' : univ.filter (fun r => r ∈ cover i) = cover i := by ext; simp
  rw [h', sum_const, nsmul_eq_mul]
  field_simp

def mass (g : M → R → ℝ) (r : R) : ℝ := ∑ i, g i r

theorem total_mass (g : M → R → ℝ) (cover : ∀ i, ∑ r, g i r = 1) :
    ∑ r, mass g r = (Fintype.card M : ℝ) := by
  unfold mass
  rw [sum_comm]
  simp [cover]

/-- Re-expand a run accumulator (numerator or denominator) over physical
    marks. Invariance requires the per-mark feature to agree on its copies. -/
theorem expand (g : M → R → ℝ) (f : R → ℝ) :
    ∑ r, mass g r * f r = ∑ i, ∑ r, g i r * f r := by
  simp_rw [mass, sum_mul]
  rw [sum_comm]

theorem consistent (g : M → R → ℝ) (cover : ∀ i, ∑ r, g i r = 1)
    (f : R → ℝ) (v : M → ℝ) (same : ∀ i r, g i r ≠ 0 → f r = v i) :
    ∑ r, mass g r * f r = ∑ i, v i := by
  rw [expand]
  apply sum_congr rfl
  intro i _
  calc
    ∑ r, g i r * f r = ∑ r, g i r * v i := by
      apply sum_congr rfl
      intro r _
      by_cases h : g i r = 0
      · simp [h]
      · rw [same i r h]
    _ = v i := by rw [← sum_mul, cover, one_mul]

def slot {A : Type} [Fintype A] (m a v : A → ℝ) : ℝ :=
  (∑ r, m r * (exp (a r) * v r)) / (∑ r, m r * exp (a r))

theorem same_copies (g : M → R → ℝ) (cover : ∀ i, ∑ r, g i r = 1)
    (a v : R → ℝ) (b u : M → ℝ)
    (same : ∀ i r, g i r ≠ 0 → a r = b i ∧ v r = u i) :
    slot (mass g) a v = slot (fun _ => 1) b u := by
  have n := consistent g cover (fun r => exp (a r) * v r) (fun i => exp (b i) * u i)
    (by intro i r h; dsimp; rw [(same i r h).1, (same i r h).2])
  have d := consistent g cover (fun r => exp (a r)) (fun i => exp (b i))
    (by intro i r h; dsimp; rw [(same i r h).1])
  unfold slot
  rw [n, d]
  simp

/-- One shared log shift per request leaves the slot unchanged. -/
theorem stable (m a v : R → ℝ) (b : ℝ) :
    slot m (fun r => a r - b) v = slot m a v := by
  have n : ∑ r, m r * (exp (a r - b) * v r) =
      (∑ r, m r * (exp (a r) * v r)) / exp b := by
    rw [sum_div]
    apply sum_congr rfl
    intro r _
    rw [exp_sub]
    ring
  have d : ∑ r, m r * exp (a r - b) = (∑ r, m r * exp (a r)) / exp b := by
    rw [sum_div]
    apply sum_congr rfl
    intro r _
    rw [exp_sub, mul_div_assoc]
  unfold slot
  rw [n, d]
  rw [div_div_div_cancel_right₀ (exp_ne_zero b)]

/-- Direct change in one receiver coordinate when remote writes are blocked.
    L,W are the local and remote sums of unnormalised slot weights. -/
theorem displace (L W l w : ℝ) (h : 0 < L) (j : 0 ≤ W) :
    (L*l + W*w)/(L+W) - l = W/(L+W) * (w-l) := by
  field_simp
  ring

theorem receiver_bound (L W l w p : S → ℝ) (h : ∀ s, 0 < L s)
    (j : ∀ s, 0 ≤ W s) (k : ∀ s, 0 ≤ p s)
    (D : ℝ) (diam : ∀ s, |w s - l s| ≤ D) :
    |(∑ s, p s * ((L s*l s + W s*w s)/(L s+W s))) - (∑ s, p s * l s)| ≤
      (∑ s, p s * (W s/(L s+W s))) * D := by
  rw [← sum_sub_distrib, sum_mul]
  apply le_trans (abs_sum_le_sum_abs _ _)
  apply sum_le_sum
  intro s _
  rw [← mul_sub, displace _ _ _ _ (h s) (j s), ← mul_assoc, abs_mul]
  have hp := mul_nonneg (k s) (div_nonneg (j s) (add_nonneg (h s).le (j s)))
  rw [abs_of_nonneg hp]
  exact mul_le_mul_of_nonneg_left (diam s) hp

/-- Average over both orders in which the switches can be opened. -/
def early (a b c d : ℝ) := ((b-a)+(d-c))/2
def late (a b c d : ℝ) := ((c-a)+(d-b))/2

theorem total_effect (a b c d : ℝ) : early a b c d + late a b c d = d-a := by
  unfold early late
  ring

/-- The route average uniquely splits a score if each isolated effect
    receives the same share of their interaction. -/
theorem unique_effect (a b c d x y : ℝ) (all : x+y = d-a)
    (equal : x-(b-a) = y-(c-a)) :
    x = early a b c d ∧ y = late a b c d := by
  unfold early late
  constructor <;> linarith

end EquiSymbol.FieldCommunication
