import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Data.Fintype.Order
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-!
Two wording choices select two sites. Two parallel changes put different
characters at the same sites. A score is the log weight of the first site
minus the log weight of the second. The sites can be disjoint pools, and
the remainder of the page need not have zero probability. Later statements
charge that remainder too. No assumption of independence across prints.
-/
noncomputable section
namespace EquiSymbol.SubjectRole
open Finset

/-- Rows change which slot the words request, columns exchange occupants. -/
structure Readings where
  front : ℝ
  frontSwap : ℝ
  back : ℝ
  backSwap : ℝ

variable (r : Readings)
def preference := (r.front + r.frontSwap + r.back + r.backSwap) / 4
def role := (r.front + r.frontSwap - r.back - r.backSwap) / 4
def identityBias := (r.front - r.frontSwap + r.back - r.backSwap) / 4
def interaction := (r.front - r.frontSwap - r.back + r.backSwap) / 4

theorem decompose :
    r.front = preference r + role r + identityBias r + interaction r ∧
    r.back = preference r - role r + identityBias r - interaction r ∧
    r.frontSwap = preference r + role r - identityBias r - interaction r ∧
    r.backSwap = preference r - role r - identityBias r + interaction r := by
  unfold preference role identityBias interaction
  constructor
  · ring
  constructor
  · ring
  constructor <;> ring

def changeBias (place name : ℝ) : Readings :=
  ⟨r.front + place + name, r.frontSwap + place - name,
   r.back + place + name, r.backSwap + place - name⟩

theorem response_cancels (place name : ℝ) :
    role (changeBias r place name) = role r ∧
    interaction (changeBias r place name) = interaction r := by
  simp only [role, interaction, changeBias]
  constructor <;> ring

theorem square_budget :
    (r.front^2 + r.frontSwap^2 + r.back^2 + r.backSwap^2)/4 =
    preference r ^ 2 + role r ^ 2 + identityBias r ^ 2 + interaction r ^ 2 := by
  unfold preference role identityBias interaction
  ring

def worst := min (min r.front (-r.back)) (min r.frontSwap (-r.backSwap))

/-- The opposite wording must beat both the image bias and any interaction. -/
def cost := max (|preference r + identityBias r| - interaction r)
    (|preference r - identityBias r| + interaction r)

theorem smaller (a b : ℝ) : min (a+b) (a-b) = a - |b| := by
  rcases le_total 0 b with h|h
  · rw [abs_of_nonneg h, min_eq_right (by linarith : a-b ≤ a+b)]
  · rw [abs_of_nonpos h, min_eq_left (by linarith : a+b ≤ a-b)]
    ring

theorem subtract_larger (a b d : ℝ) : min (a-b) (a-d) = a-max b d := by
  rcases le_total b d with h|h
  · rw [max_eq_right h, min_eq_right (by linarith : a-d ≤ a-b)]
  · rw [max_eq_left h, min_eq_left (by linarith : a-b ≤ a-d)]

theorem response_margin : worst r = role r - cost r := by
  obtain ⟨h1,h2,h3,h4⟩ := decompose r
  have a : min r.front (-r.back) =
      role r - (|preference r + identityBias r| - interaction r) := by
    rw [show r.front = (role r + interaction r) + (preference r + identityBias r) by linarith,
        show -r.back = (role r + interaction r) - (preference r + identityBias r) by linarith,
        smaller]
    ring
  have b : min r.frontSwap (-r.backSwap) =
      role r - (|preference r - identityBias r| + interaction r) := by
    rw [show r.frontSwap = (role r - interaction r) + (preference r - identityBias r) by linarith,
        show -r.backSwap = (role r - interaction r) - (preference r - identityBias r) by linarith,
        smaller]
    ring
  unfold worst cost
  rw [a, b, subtract_larger]

theorem exact_decision :
    (0 < r.front ∧ r.back < 0) ∧ (0 < r.frontSwap ∧ r.backSwap < 0) ↔ cost r < role r := by
  rw [← (show 0 < role r - cost r ↔ cost r < role r from sub_pos), ← response_margin]
  simp only [worst, lt_min_iff, neg_pos]

theorem penalty_floor : |interaction r| ≤ cost r := by
  unfold cost
  apply abs_le.mpr
  constructor
  · have h := le_max_left (|preference r + identityBias r| - interaction r)
          (|preference r - identityBias r| + interaction r)
    linarith [abs_nonneg (preference r + identityBias r)]
  · have h := le_max_right (|preference r + identityBias r| - interaction r)
          (|preference r - identityBias r| + interaction r)
    linarith [abs_nonneg (preference r - identityBias r)]

theorem strictly_requires_role (h : 0 < worst r) : 0 < role r := by
  rw [response_margin] at h
  linarith [abs_nonneg (interaction r), penalty_floor r]

/-- Even a strictly positive response can accompany two failed readings. -/
theorem response_alone_insufficient :
    ∃ v : Readings, 0 < role v ∧ worst v < 0 := by
  refine ⟨⟨3,3,1,1⟩, ?_⟩
  norm_num [role, worst, min_def]

theorem cue_blind (a b : ℝ) : worst ⟨a,b,a,b⟩ ≤ 0 := by
  by_contra! h
  have h1 := strictly_requires_role _ h
  simp only [role] at h1
  linarith

/-- The log odds remove any shared normalization, including unrelated sites. -/
theorem partition (a b z : ℝ) (h : 0 < z) :
    Real.log (Real.exp a / z) - Real.log (Real.exp b / z) = a-b := by
  rw [Real.log_div (Real.exp_pos _).ne' h.ne',
      Real.log_div (Real.exp_pos _).ne' h.ne', Real.log_exp, Real.log_exp]
  ring

/-- The conditional association is the log of the cross ratio. -/
theorem log_cycle (a b c d : ℝ) (ha : 0 < a) (hb : 0 < b) (hc : 0 < c) (hd : 0 < d) :
    (Real.log a - Real.log b) - (Real.log c - Real.log d) =
      Real.log (a*d/(b*c)) := by
  rw [Real.log_div (mul_pos ha hd).ne' (mul_pos hb hc).ne',
      Real.log_mul ha.ne' hd.ne', Real.log_mul hb.ne' hc.ne']
  ring

namespace Loss

variable {I : Type} [Fintype I] [Nonempty I]

def groupLoss (p : I → ℝ) := Real.log ((∑ i, (p i)⁻¹) / Fintype.card I)

theorem inverse_log (p : ℝ) (hp : 0 < p) : Real.exp (-Real.log p) = p⁻¹ := by
  rw [Real.exp_neg, Real.exp_log hp]

theorem exp_group (p : I → ℝ) (hp : ∀ i, 0 < p i) :
    Real.exp (groupLoss p) = (∑ i, (p i)⁻¹) / Fintype.card I := by
  apply Real.exp_log
  have hz : (0:ℝ) < Fintype.card I := by exact_mod_cast Fintype.card_pos
  apply div_pos _ hz
  exact Finset.sum_pos (fun i _ => inv_pos.mpr (hp i)) univ_nonempty

/-- A charge for every target whose competition ties or outweighs it. -/
def charge (p : ℝ) : ℝ := if p ≤ 1 / 2 then 1 else 0

theorem charge_nonneg (p : ℝ) : 0 ≤ charge p := by
  unfold charge
  split <;> norm_num

theorem pays (p : ℝ) (hp : 0 < p) (h1 : p ≤ 1) :
    1 + charge p ≤ p⁻¹ := by
  rw [← one_div, le_div_iff₀ hp]
  unfold charge
  split <;> linarith

theorem charge_bound (p : I → ℝ) (hp : ∀ i, 0 < p i) (h1 : ∀ i, p i ≤ 1) :
    (∑ i, charge (p i)) ≤ Fintype.card I * (Real.exp (groupLoss p) - 1) := by
  have hz : (0:ℝ) < Fintype.card I := by exact_mod_cast Fintype.card_pos
  have b := sum_le_sum (s := (univ : Finset I)) (fun i _ => pays _ (hp i) (h1 i))
  rw [sum_add_distrib, sum_const, card_univ, nsmul_eq_mul, mul_one] at b
  rw [exp_group p hp, mul_sub, mul_one, mul_div_cancel₀ _ hz.ne']
  linarith

theorem enough (p : I → ℝ) (hp : ∀ i, 0 < p i) (h1 : ∀ i, p i ≤ 1)
    (h : groupLoss p < Real.log (1 + 1 / Fintype.card I)) (j : I) : 1/2 < p j := by
  have hz : (0:ℝ) < Fintype.card I := by exact_mod_cast Fintype.card_pos
  have he := Real.exp_lt_exp.mpr h
  rw [Real.exp_log (by positivity : (0:ℝ) < 1 + 1 / Fintype.card I)] at he
  have limit : (Fintype.card I:ℝ) * (Real.exp (groupLoss p) - 1) < 1 := by
    have hq : Real.exp (groupLoss p) - 1 < 1 / Fintype.card I := by linarith
    have ht := mul_lt_mul_of_pos_left hq hz
    rwa [mul_div_cancel₀ _ hz.ne'] at ht
  have one := single_le_sum (f := fun i => charge (p i))
    (fun i _ => charge_nonneg (p i)) (mem_univ j)
  by_contra! hb
  have : charge (p j) = 1 := if_pos hb
  linarith [charge_bound p hp h1]

theorem tight : (2+1+1+(1:ℝ))/4 = 1+1/4 ∧ charge (1/2) = 1 := by
  norm_num [charge]

theorem unique_over_rest (p other : ℝ) (h : 1/2 < p) (bound : p+other ≤ 1) :
    other < p := by linarith

end Loss

end EquiSymbol.SubjectRole
