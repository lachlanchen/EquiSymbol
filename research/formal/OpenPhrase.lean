import Mathlib.Algebra.BigOperators.Ring
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum

/-!
Four missing marks can be emitted jointly or independently. Coincident
histories add at a physical strip. No lexical uniqueness assumption.
-/
noncomputable section
open Finset
namespace EquiSymbol.OpenPhrase

variable {A B I : Type} [Fintype B] [Fintype I]

/-- Push forward every visual address. Two addresses may name identical ink. -/
def pooled [DecidableEq A] (ink : B → A) (bank : B → ℝ) (x : A) :=
  ∑ i, if ink i = x then bank i else 0

lemma pooled_nonneg [DecidableEq A] (ink : B → A) (q : B → ℝ)
    (h : ∀ i, 0 ≤ q i) (x : A) : 0 ≤ pooled ink q x := by
  apply sum_nonneg
  intro i _
  split
  · exact h _
  · exact le_rfl

lemma pooled_total [Fintype A] [DecidableEq A] (ink : B → A) (q : B → ℝ) :
    ∑ x, pooled ink q x = ∑ i, q i := by
  unfold pooled
  rw [sum_comm]
  simp

lemma outside [DecidableEq A] (ink : B → A) (q : B → ℝ)
    {x : A} (h : ∀ i, ink i ≠ x) : pooled ink q x = 0 := by
  simp [pooled, h]

/-- A position may include an unresolved mark as one legitimate outcome. -/
def product (p : I → A → ℝ) (x : I → A) := ∏ i, p i (x i)

theorem product_total [Fintype A] [DecidableEq I] (p : I → A → ℝ) (h : ∀ i, ∑ j, p i j = 1) :
    ∑ x, product p x = 1 := by
  unfold product
  rw [← Fintype.prod_sum (κ := fun _ : I => A) p]
  simp [h]

theorem product_mode (p : I → A → ℝ) (hp : ∀ i a, 0 ≤ p i a)
    (m : I → A) (hm : ∀ i a, p i a ≤ p i (m i)) (x : I → A) :
    product p x ≤ product p m := by
  exact Finset.prod_le_prod (fun i _ => hp i (x i)) (fun i _ => hm i (x i))

def mass (ρ : ℝ) (q p : A → ℝ) (x : A) := ρ * q x + (1 - ρ) * p x

theorem mass_total [Fintype A] (ρ : ℝ) (q p : A → ℝ)
    (hq : ∑ x, q x = 1) (hp : ∑ x, p x = 1) : ∑ x, mass ρ q p x = 1 := by
  unfold mass
  rw [sum_add_distrib, ← mul_sum, ← mul_sum, hq, hp]
  ring

theorem strip_law [Fintype A] [DecidableEq A] [DecidableEq I]
    (ρ : ℝ) (ink : B → I → A) (q : B → ℝ) (p : I → A → ℝ)
    (hq : ∑ i, q i = 1) (hp : ∀ i, ∑ a, p i a = 1) :
    ∑ x, mass ρ (pooled ink q) (product p) x = 1 := by
  apply mass_total
  · exact (pooled_total ink q).trans hq
  · exact product_total p hp

theorem mass_nonneg {ρ : ℝ} (hρ : 0 ≤ ρ) (hr : ρ ≤ 1)
    {q p : A → ℝ} (hq : ∀ x, 0 ≤ q x) (hp : ∀ x, 0 ≤ p x) (x : A) :
    0 ≤ mass ρ q p x :=
  add_nonneg (mul_nonneg hρ (hq x)) (mul_nonneg (sub_nonneg.mpr hr) (hp x))

/-- One independent mode and all in-bank strips suffice for a global maximizer.
The weak inequalities include bank collisions and tied independent modes. -/
theorem shortlist {ρ : ℝ} (hρ : 0 ≤ ρ) (hr : ρ ≤ 1)
    {q p : A → ℝ} (hq : ∀ x, 0 ≤ q x) {m w : A}
    (hm : ∀ x, p x ≤ p m)
    (one : mass ρ q p m ≤ mass ρ q p w)
    (bank : ∀ x, q x ≠ 0 → mass ρ q p x ≤ mass ρ q p w) :
    ∀ x, mass ρ q p x ≤ mass ρ q p w := by
  intro x
  by_cases hx : q x = 0
  · apply le_trans _ one
    unfold mass
    apply add_le_add
    · exact mul_le_mul_of_nonneg_left (by rw [hx]; exact hq m : q x ≤ q m) hρ
    · exact mul_le_mul_of_nonneg_left (hm x) (sub_nonneg.mpr hr)
  · exact bank x hx

theorem absent_winner {ρ : ℝ} (hρ : 0 ≤ ρ) (hr : ρ < 1)
    {q p : A → ℝ} (hq : ∀ x, 0 ≤ q x) {w : A} (zero : q w = 0)
    (win : ∀ x, mass ρ q p x ≤ mass ρ q p w) :
    ∀ x, p x ≤ p w := by
  intro x
  by_contra! h
  have less := mul_lt_mul_of_pos_left h (sub_pos.mpr hr)
  have z := mul_nonneg hρ (hq x)
  have worse := win x
  unfold mass at worse
  rw [zero, mul_zero] at worse
  linarith

/-- Exact crossover. No logarithms and no division by a vanishing bank mass. -/
theorem opening {ρ : ℝ} {p q : A → ℝ} {m : A} (zero : q m = 0) (x : A) :
    mass ρ q p x ≤ mass ρ q p m ↔
    ρ * (q x + (p m - p x)) ≤ p m - p x := by
  unfold mass
  rw [zero]
  constructor <;> intro h <;> linarith

theorem critical_weight {ρ : ℝ} {p q : A → ℝ} {m : A} (zero : q m = 0)
    (best : ∀ x, p x ≤ p m) {x : A} (h : 0 < q x) :
    mass ρ q p x ≤ mass ρ q p m ↔
    ρ ≤ (p m - p x) / (q x + (p m - p x)) := by
  rw [opening zero, le_div_iff₀ (add_pos_of_pos_of_nonneg h (sub_nonneg.mpr (best x)))]

theorem third_wins :
    let q : Fin 3 → ℝ := fun i => if i = 0 then 0.55 else if i = 1 then 0.05 else 0.40
    let p : Fin 3 → ℝ := fun i => if i = 0 then 0.05 else if i = 1 then 0.55 else 0.40
    q 2 < q 0 ∧ p 2 < p 1 ∧ mass (1/2) q p 0 < mass (1/2) q p 2 ∧
    mass (1/2) q p 1 < mass (1/2) q p 2 := by
  have hz : (2 : Fin 3) ≠ 0 := by decide
  have ho : (2 : Fin 3) ≠ 1 := by decide
  norm_num [mass, hz, ho]

/-- Balance between two binding channels. -/
theorem balance {a b : ℝ} (ha : 0 < a) (hb : 0 < b) :
    a/(a+b) / (1-a/(a+b)) = a/b := by
  have h : a+b ≠ 0 := by positivity
  have : 1-a/(a+b) = b/(a+b) := by field_simp
  rw [this]
  field_simp

theorem log_odds {a b : ℝ} (ha : 0 < a) (hb : 0 < b) :
    Real.log (a/(a+b) / (1-a/(a+b))) = Real.log a - Real.log b := by
  rw [balance ha hb, Real.log_div ha.ne' hb.ne']

end EquiSymbol.OpenPhrase
