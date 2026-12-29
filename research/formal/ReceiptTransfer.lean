import Mathlib.Data.Real.Sqrt
import Mathlib.Data.Fintype.Option
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-!
The pen needs one more visible letter without sacrificing the decisions it
already knows. The labels used for that pen can identify several locations.
-/

noncomputable section
open Finset
namespace EquiSymbol.ReceiptTransfer
variable {n : ℕ}

/-- Keep the first n coordinates after reflecting the all-ones direction
to the final axis. The distinguished last letter has no retained coordinate of its own. -/
def code (a b : ℝ) (i : Fin n) (j : Option (Fin n)) :=
  match j with
  | none => a
  | some k => (if i = k then 1 else 0) - b

theorem increment (n : ℕ) (h : 0 < n) :
    let a := 1 / Real.sqrt (n + 1)
    let b := (a*a)/(1-a)
    0 < a ∧ a < 1 ∧ (n+1:ℝ)*a^2 = 1 ∧ (n:ℝ)*b = 1+a := by
  let r := Real.sqrt (n + 1)
  have hpos : (0:ℝ) < n := by positivity
  have hq : r ^ 2 = (n:ℝ)+1 := Real.sq_sqrt (by positivity)
  have hr : 1 < r := by
    have hn : 0 ≤ r := Real.sqrt_nonneg _
    nlinarith
  have hp : 0 < r := by linarith
  have hu : 1/r < 1 := (div_lt_one hp).mpr hr
  have hn : 1-1/r ≠ 0 := by linarith
  refine ⟨one_div_pos.mpr hp, hu, ?_, ?_⟩
  · change ((n:ℝ)+1)*(1/r)^2=1
    rw [← hq]
    field_simp
  · change (n:ℝ)*((1/r)*(1/r)/(1-1/r)) = 1+1/r
    rw [← mul_div_assoc]
    apply (div_eq_iff hn).mpr
    field_simp
    nlinarith

theorem gram (a b : ℝ) (ha : (n+1:ℝ)*a^2 = 1) (hb : (n:ℝ)*b = 1+a)
    (j k : Option (Fin n)) :
    ∑ i : Fin n, code a b i j * code a b i k =
      (if j=k then (1:ℝ) else 0) - a^2 := by
  cases j with
  | none =>
    cases k with
    | none =>
      simp [code]
      nlinarith
    | some v =>
      simp [code, mul_sub, mul_ite, sum_sub_distrib]
      nlinarith [congrArg (fun z => z * a) hb]
  | some u =>
    cases k with
    | none =>
      simp [code, sub_mul, ite_mul, sum_sub_distrib]
      nlinarith [congrArg (fun z => z * a) hb]
    | some v =>
      simp [code, sub_mul, mul_sub, sum_sub_distrib, ite_mul, mul_ite]
      have hn : (0:ℝ) < n := by exact_mod_cast Nat.lt_of_le_of_lt (Nat.zero_le _) u.isLt
      have hc : b*(1-a) = a^2 := by
        apply mul_left_cancel₀ hn.ne'
        rw [← mul_assoc, hb]
        nlinarith
      have h2 := congrArg (fun z => z * b) hb
      simp only at h2
      by_cases he : u = v
      · subst v
        simp
        nlinarith
      · simp [he, Ne.symm he]
        nlinarith

theorem common_offset (a b : ℝ) (ha : (n+1:ℝ)*a^2 = 1) (hb : (n:ℝ)*b = 1+a)
    (z : Option (Fin n) → ℝ) (k : Option (Fin n)) :
    ∑ i : Fin n, (∑ j, z j * code a b i j) * code a b i k =
      z k - (∑ j, z j) * a^2 := by
  simp_rw [sum_mul, mul_assoc]
  rw [sum_comm]
  simp_rw [← mul_sum, gram _ _ ha hb]
  simp [mul_sub, mul_ite, sum_sub_distrib, sum_mul]

theorem same_log_odds (a b : ℝ) (ha : (n+1:ℝ)*a^2 = 1) (hb : (n:ℝ)*b = 1+a)
    (z : Option (Fin n) → ℝ) (i j : Option (Fin n)) :
    (∑ k : Fin n, (∑ r, z r * code a b k r) * code a b k i) -
      (∑ k : Fin n, (∑ r, z r * code a b k r) * code a b k j) = z i - z j := by
  rw [common_offset a b ha hb, common_offset a b ha hb]
  ring

/-- Gradient in one compatible logit. Remaining eligible mass is u,
other possible positions have mass v. -/
theorem allowed (z u v : ℝ) (hu : 0 ≤ u) (hv : 0 ≤ v) :
    HasDerivAt (fun x => Real.log (Real.exp x+u+v)-Real.log (Real.exp x+u))
     (Real.exp z/(Real.exp z+u+v)-Real.exp z/(Real.exp z+u)) z := by
  have hx := (Real.hasDerivAt_exp z).add_const u
  exact ((hx.add_const v).log (by positivity)).sub (hx.log (by positivity))

theorem excluded (z u v : ℝ) (hu : 0 < u) (hv : 0 ≤ v) :
    HasDerivAt (fun x => Real.log (Real.exp x+u+v)-Real.log u)
      (Real.exp z/(Real.exp z+u+v)) z :=
  ((((Real.hasDerivAt_exp z).add_const u).add_const v).log (by positivity)).sub_const _

theorem gradient_reversal (z u v : ℝ) (hu : 0 < u) (hv : 0 < v) :
    0 < Real.exp z/(Real.exp z+u+v) ∧
    Real.exp z/(Real.exp z+u+v)-Real.exp z/(Real.exp z+u) < 0 := by
  refine ⟨by positivity, sub_neg.mpr ?_⟩
  exact div_lt_div_of_pos_left (Real.exp_pos z) (by positivity) (by linarith)

/-- If all the evidence is already explained by the legal sites, their
relative preferences are unidentified. -/
theorem no_identification (a b u v : ℝ) (h : a+b=u+v) (w : ℝ) :
    Real.log (a+b+w) - Real.log (a+b) =
      Real.log (u+v+w) - Real.log (u+v) := by rw [h]

end EquiSymbol.ReceiptTransfer
