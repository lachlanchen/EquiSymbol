import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Order.Interval.Finset.Fin
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-!
Separate evidence of an answer from the choice of an interval.
The real law below is distinct from the empirical operating rule. Order the
scores of correct calibration proposals by increasing value, with repeats.
-/

namespace EquiSymbol.EvidencePass
noncomputable section

def gate (t : ℝ) := Real.exp t / (1 + Real.exp t)

def missing (t : ℝ) := 1 / (1 + Real.exp t)

theorem split (t : ℝ) : missing t + gate t = 1 := by
  have h : 0 < 1 + Real.exp t := by linarith [Real.exp_pos t]
  unfold gate missing
  rw [← add_div, div_self h.ne']

theorem total {I : Type*} (S : Finset I) (p : I → ℝ)
    (hp : ∑ i ∈ S, p i = 1) (t : ℝ) :
    missing t + ∑ i ∈ S, gate t * p i = 1 := by
  rw [← Finset.mul_sum, hp, mul_one, split]

/-- A support decision cannot reorder the conditional intervals. -/
theorem order_fixed (t u v : ℝ) : gate t * u ≤ gate t * v ↔ u ≤ v := by
  have h : 0 < gate t := div_pos (Real.exp_pos _) (by linarith [Real.exp_pos t])
  exact mul_le_mul_left h

/-- The empty result wins at equality. This is a statement about a
    whole outcome. A cut conditional on support has no such test. -/
theorem choose (t p : ℝ) (hp : 0 < p) :
    missing t < gate t * p ↔ 0 < t + Real.log p := by
  have h : 0 < 1 + Real.exp t := by linarith [Real.exp_pos t]
  unfold missing gate
  rw [div_mul_eq_mul_div, div_lt_div_right h]
  rw [← Real.exp_lt_exp (x := 0) (y := t + Real.log p), Real.exp_zero, Real.exp_add,
      Real.exp_log hp]

theorem pair (good bad : ℝ) :
    (∃ z : ℝ, bad < z ∧ z ≤ good) ↔ bad < good := by
  constructor
  · rintro ⟨_, h, g⟩
    exact h.trans_le g
  · intro h
    exact ⟨good, h, le_rfl⟩

/-- Tied scores at the cutoff are all kept. With a budget of k errors,
    index k (zero-based) gives the largest feasible real cutoff. -/
theorem cutoff {n : ℕ} (score : Fin n → ℝ) (ord : Monotone score)
    (k : Fin n) (z : ℝ) :
    (Finset.univ.filter (fun i => score i < z)).card ≤ k.val ↔ z ≤ score k := by
  constructor
  · intro h
    by_contra passed
    have high : score k < z := lt_of_not_ge passed
    have included : Finset.Iic k ⊆ Finset.univ.filter (fun i => score i < z) := by
      intro i hi
      exact Finset.mem_filter.mpr
        ⟨Finset.mem_univ i, (ord (Finset.mem_Iic.mp hi)).trans_lt high⟩
    have bad := (Finset.card_le_card included).trans h
    rw [Fin.card_Iic] at bad
    exact Nat.not_succ_le_self _ bad
  · intro h
    have included : Finset.univ.filter (fun i => score i < z) ⊆ Finset.Iio k := by
      intro i hi
      apply Finset.mem_Iio.mpr
      by_contra nope
      have tmp := h.trans (ord (le_of_not_gt nope))
      exact not_lt_of_ge tmp (Finset.mem_filter.mp hi).2
    have right := Finset.card_le_card included
    rwa [Fin.card_Iio] at right

theorem bilingual_cutoff {m n : ℕ} (en : Fin m → ℝ) (zh : Fin n → ℝ)
    (a : Monotone en) (b : Monotone zh) (i : Fin m) (j : Fin n) (z : ℝ) :
    ((Finset.univ.filter (fun k => en k < z)).card ≤ i.val ∧
    (Finset.univ.filter (fun k => zh k < z)).card ≤ j.val) ↔
    z ≤ min (en i) (zh j) := by
  rw [cutoff en a, cutoff zh b, le_min_iff]

/-- A page can pass the order test in isolation but be infeasible when
    a common cutoff must also preserve a weaker correct answer. -/
theorem incompatible :
    (∃ z : ℝ, 1 < z ∧ z ≤ 2) ∧ (∃ z : ℝ, 3 < z ∧ z ≤ 4) ∧
    ¬ ∃ z : ℝ, (1 < z ∧ z ≤ 2) ∧ (3 < z ∧ z ≤ 4) := by
  rw [pair, pair]
  refine ⟨by norm_num, by norm_num, ?_⟩
  rintro ⟨_, ⟨_, l⟩, r, _⟩
  linarith

end
end EquiSymbol.EvidencePass
