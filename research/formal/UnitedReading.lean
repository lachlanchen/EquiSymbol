import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.BigOperators.Ring
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum

/-!
Compress a law on legal quotations. An action may point to a whole answer
panel or refer to a pair of ordinary addresses. Temperature is absorbed
into the two score vectors. The legal set is arbitrary and the teacher's
joint distribution need not factorize over endpoints.
-/
noncomputable section
namespace EquiSymbol.UnitedReading
open Finset Real
variable {α ι : Type} [Fintype ι] [DecidableEq ι]

def marginal (S : Finset α) (w : α → ℝ) (addr : α → ι) (i : ι) : ℝ :=
  ∑ a ∈ S, if addr a = i then w a else 0

def value (S : Finset α) (w : α → ℝ) (L R : α → ι) (s e : ι → ℝ) : ℝ :=
  ∑ a ∈ S, w a * (s (L a) + e (R a))

theorem projection (S : Finset α) (w : α → ℝ) (A : α → ι) (v : ι → ℝ) :
    (∑ a ∈ S, w a * v (A a)) = ∑ i, marginal S w A i * v i := by
  simp only [marginal, Finset.sum_mul]
  rw [Finset.sum_comm (s := Finset.univ)]
  apply Finset.sum_congr rfl
  intro a _
  simp [ite_mul]

theorem additive (S : Finset α) (w : α → ℝ) (L R : α → ι) (s e : ι → ℝ) :
    value S w L R s e =
      (∑ i, marginal S w L i * s i) + ∑ i, marginal S w R i * e i := by
  simp only [value, mul_add, Finset.sum_add_distrib, ← projection]

/-- The exact normalized objective used to train the masked student. -/
theorem crossEntropy (S : Finset α) (w : α → ℝ) (L R : α → ι) (s e : ι → ℝ)
    (hw : ∑ a ∈ S, w a = 1) (Z : ℝ) (hz : 0 < Z) :
    (∑ a ∈ S, w a * -log (exp (s (L a) + e (R a)) / Z)) =
    log Z - ((∑ i, marginal S w L i * s i) + ∑ i, marginal S w R i * e i) := by
  rw [← additive]
  simp only [log_div (Real.exp_pos _).ne' hz.ne', Real.log_exp, neg_sub, mul_sub,
    Finset.sum_sub_distrib, ← Finset.sum_mul, hw, one_mul, value]

/-- These two vectors capture precisely the distinctions that an additive
student can test. The reverse direction uses a single-site perturbation. -/
theorem iff_marginals (S : Finset α) (p q : α → ℝ) (L R : α → ι) :
    (∀ s e : ι → ℝ, value S p L R s e = value S q L R s e) ↔
      marginal S p L = marginal S q L ∧ marginal S p R = marginal S q R := by
  constructor
  · intro h
    constructor
    · funext i
      simpa [additive, mul_ite] using h (fun j => if j = i then 1 else 0) (fun _ => 0)
    · funext i
      simpa [additive, mul_ite] using h (fun _ => 0) (fun j => if j = i then 1 else 0)
  · rintro ⟨hL,hR⟩ s e
    rw [additive, additive, hL, hR]

/-- Four legal intervals (two starts followed by two ends). Integer
masses with denominator ten. The favorite moves to the other end. -/
theorem joint_information_loss (s t u v : ℝ) :
    5 * (s+u) + 1 * (s+v) + 0 * (t+u) + 4 * (t+v) =
    1 * (s+u) + 5 * (s+v) + 4 * (t+u) + 0 * (t+v) ∧
    (5:ℝ) > max 4 (max 1 0) := by
  constructor
  · ring
  · norm_num [lt_max_iff, gt_iff_lt, max_lt_iff]

/-- A pairwise feature restores sensitivity exactly when the mixed
second difference is nonzero. -/
theorem interaction (x y z w : ℝ) :
    5*x + y + 4*w - (x + 5*y + 4*z) = 4*(x + w - (y+z)) := by
  ring

end EquiSymbol.UnitedReading
