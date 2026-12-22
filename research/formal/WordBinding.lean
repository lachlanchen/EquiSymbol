import Mathlib.Algebra.BigOperators.Ring
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum

/-!
One candidate answer, a set of context roles and one site or the
unoccupied state for each role. The interaction is conditional
on the candidate. Site depletion acts on the interaction layer alone.
-/
noncomputable section
open Finset
namespace EquiSymbol.WordBinding

variable {R S A : Type} [Fintype R] [Fintype S]

def mass (b : ℝ) (w : R → S → ℝ) := b * ∏ r, ∑ s, w r s

def expanded [DecidableEq R] (b : ℝ) (w : R → S → ℝ) :=
  ∑ f : R → S, b * ∏ r, w r (f r)

theorem marginal [DecidableEq R] (b : ℝ) (w : R → S → ℝ) :
    expanded b w = mass b w := by
  unfold expanded mass
  rw [← mul_sum, ← Fintype.prod_sum (κ := fun _ : R => S) w]

theorem mass_pos {b : ℝ} {w : R → S → ℝ} (hb : 0 < b) (hw : ∀ r s, 0 ≤ w r s)
    (empty : S) (he : ∀ r, 0 < w r empty) : 0 < mass b w :=
  mul_pos hb (prod_pos fun r _ =>
    sum_pos' (fun s _ => hw r s) ⟨empty, mem_univ _, he r⟩)

def post (w : R → S → ℝ) (r : R) (s : S) := w r s / ∑ t, w r t

omit [Fintype R] in
theorem posterior (w : R → S → ℝ) (r : R) (h : (∑ s, w r s) ≠ 0) :
    ∑ s, post w r s = 1 := by
  unfold post
  rw [← sum_div, div_self h]

def survive (w : R → S → ℝ) (d : R → S → ℝ) :=
  ∏ r, ∑ s, post w r s * d r s

/-- A single sweep computes the effect of any multiplicative site intervention. -/
theorem reweight (b : ℝ) (w d : R → S → ℝ) (h : ∀ r, (∑ s, w r s) ≠ 0) :
    mass b (fun r s => w r s * d r s) = mass b w * survive w d := by
  unfold mass survive
  rw [mul_assoc, ← prod_mul_distrib]
  apply congrArg (b * ·)
  apply prod_congr rfl
  intro r _
  rw [mul_sum]
  apply sum_congr rfl
  intro s _
  unfold post
  field_simp [h r]

/-- Removing one site from all roles keeps exactly the intact configurations
that use no copy of that site. -/
theorem deplete [DecidableEq S] (b : ℝ) (w : R → S → ℝ) (j : S)
    (h : ∀ r, (∑ s, w r s) ≠ 0) :
    mass b (fun r s => w r s * (if s = j then 0 else 1)) =
    mass b w * ∏ r, (1 - post w r j) := by
  rw [reweight b w (fun _ s => if s = j then 0 else 1) h]
  apply congrArg (mass b w * ·)
  unfold survive
  apply prod_congr rfl
  intro r _
  have eq (s : S) : post w r s * (if s = j then 0 else 1) =
      post w r s - (if s = j then post w r s else 0) := by
    split <;> simp
  simp_rw [eq]
  rw [sum_sub_distrib, posterior w r (h r)]
  simp

/-- Normalize only after composing independent roles conditional on the
answer. A mixture over answers need not have independent roles. -/
def choice [Fintype A] (u : A → ℝ) (i : A) := u i / ∑ a, u a

theorem choice_total [Fintype A] (u : A → ℝ) (h : (∑ a, u a) ≠ 0) :
    ∑ i, choice u i = 1 := by
  unfold choice
  rw [← sum_div, div_self h]

theorem choice_edit [Fintype A] (u d : A → ℝ) (i : A) (h : (∑ a, u a) ≠ 0) :
    choice (fun a => u a * d a) i =
      choice u i * d i / (∑ a, choice u a * d a) := by
  unfold choice
  simp_rw [div_mul_eq_mul_div]
  rw [← sum_div]
  simpa only [div_eq_mul_inv] using
    (mul_div_mul_right (u i * d i) (∑ a, u a * d a) (inv_ne_zero h)).symm

theorem winner_stable (u d : A → ℝ) (i : A) (hu : ∀ a, 0 ≤ u a)
    (hd : ∀ a, d a ≤ 1) (gap : ∀ a, a ≠ i → u a < u i * d i) :
    ∀ a, a ≠ i → u a * d a < u i * d i := by
  intro a ha
  exact lt_of_le_of_lt (mul_le_of_le_one_right (hu a) (hd a)) (gap a ha)

theorem survival_bounds (p : R → ℝ) (h : ∀ r, p r ∈ Set.Icc (0 : ℝ) 1) :
    0 ≤ (∏ r, (1 - p r)) ∧ (∏ r, (1 - p r)) ≤ 1 := by
  have ha (r : R) : 0 ≤ 1 - p r := sub_nonneg.mpr (h r).2
  refine ⟨prod_nonneg (fun r _ => ha r), ?_⟩
  simpa using (prod_le_prod (s := (univ : Finset R)) (f := fun r => 1 - p r)
    (g := fun _ => (1 : ℝ)) (fun r _ => ha r) (fun r _ => sub_le_self _ (h r).1))

/-- Posterior mass on one site can be removed from several roles.
Counting a path twice only increases the bound. -/
theorem loss_bound (p : R → ℝ) (h : ∀ r, p r ∈ Set.Icc (0 : ℝ) 1) :
    1 - ∏ r, (1 - p r) ≤ ∑ r, p r := by
  classical
  suffices ∀ t : Finset R, 1 - ∏ r ∈ t, (1 - p r) ≤ ∑ r ∈ t, p r from this univ
  intro t
  induction t using Finset.induction_on with
  | empty => simp
  | @insert a s ha ih =>
    rw [prod_insert ha, sum_insert ha]
    have hr := mul_le_mul_of_nonneg_left ih (sub_nonneg.mpr (h a).2)
    have hn : 0 ≤ ∑ i ∈ s, p i := sum_nonneg (fun i _ => (h i).1)
    linarith only [hr, mul_nonneg (h a).1 hn]

theorem certify (p : R → ℝ) (h : ∀ r, p r ∈ Set.Icc (0 : ℝ) 1)
    {a b : ℝ} (ha : 0 ≤ a) (gap : b < a * (1 - ∑ r, p r)) :
    b < a * ∏ r, (1 - p r) := by
  apply lt_of_lt_of_le gap
  apply mul_le_mul_of_nonneg_left _ ha
  linarith only [loss_bound p h]

/-- Multiplicative sites with no candidate dependence cancel in the
answer decision even when their weights vary over roles. -/
theorem gauge (b : ℝ) (w : R → S → ℝ) (k : R → ℝ) :
    mass b (fun r s => w r s * k r) = mass b w * ∏ r, k r := by
  simp_rw [mass, ← sum_mul, prod_mul_distrib, mul_assoc]

/-- Exponentiating the mean contact energy underestimates the partition
factor, and the gap can depend on the candidate answer. -/
theorem concentration (p e : S → ℝ) (hp : ∀ j, 0 ≤ p j) (hn : ∑ j, p j = 1) :
    Real.exp (∑ j, p j * e j) ≤ ∑ j, p j * Real.exp (e j) := by
  let m := ∑ j, p j * e j
  have step (j : S) :
      (p j * e j - p j * m + p j) * Real.exp m ≤ p j * Real.exp (e j) := by
    have lt := mul_le_mul_of_nonneg_left (Real.add_one_le_exp (e j - m)) (hp j)
    have big := mul_le_mul_of_nonneg_right lt (Real.exp_pos m).le
    rw [Real.exp_sub, mul_assoc (p j) (_ / _), div_mul_cancel₀ _ (Real.exp_pos _).ne'] at big
    convert big using 1
    ring
  have agg := sum_le_sum (s := univ) (fun j _ => step j)
  rw [← sum_mul, sum_add_distrib, sum_sub_distrib, ← sum_mul, hn] at agg
  change (m - 1 * m + 1) * Real.exp m ≤ _ at agg
  simpa [m] using agg

theorem two_site_reversal :
    (3:ℝ)*3 > 1*8 ∧ (3:ℝ)+3 < 1+8 := by norm_num

end EquiSymbol.WordBinding
