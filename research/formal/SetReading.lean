import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
A page with finitely many possible intervals. Different addresses can display
the same ordered ink. A user sees the set of distinct replies. A missing item
contributes its silence probability and a present item the complement.
-/
noncomputable section
open Real Finset
namespace EquiSymbol.SetReading

variable {A G : Type} [DecidableEq G]

def rate (P : Finset A) (view : A → G) (w : A → ℝ) (g : G) :=
  ∑ a ∈ P.filter (fun i => view i = g), w a

def seen (r : ℝ) : ℝ := 1 - exp (-r)

theorem zero_events (P : Finset A) (w : A → ℝ) :
    (∏ a ∈ P, exp (-w a)) = exp (-(∑ a ∈ P, w a)) := by
  rw [← Real.exp_sum, sum_neg_distrib]

theorem presence (P : Finset A) (view : A → G) (w : A → ℝ) (g : G) :
    1 - (∏ a ∈ P.filter (fun i => view i = g), exp (-w a)) =
      seen (rate P view w g) := by
  rw [zero_events]
  rfl

theorem rate_nonneg (P : Finset A) (view : A → G) {w : A → ℝ}
    (h : ∀ a ∈ P, 0 ≤ w a) (g : G) : 0 ≤ rate P view w g := by
  exact sum_nonneg fun i hi => h i (mem_filter.mp hi).1

theorem columns (P : Finset A) (view : A → G) {w : A → ℝ}
    (h : ∀ a ∈ P, 0 ≤ w a) (len : G → ℕ) (g : G) :
    rate P view w g ≤ ∑ a ∈ P.filter (fun i => len (view i) = len g), w a := by
  apply sum_le_sum_of_subset_of_nonneg
  · intro i hi
    obtain ⟨ip,ig⟩ := mem_filter.mp hi
    exact mem_filter.mpr ⟨ip,congrArg len ig⟩
  · intro i hi _
    exact h i (mem_filter.mp hi).1

theorem low_column (P : Finset A) (view : A → G) {w : A → ℝ}
    (h : ∀ a ∈ P, 0 ≤ w a) (len : G → ℕ) (g : G)
    (low : (∑ a ∈ P.filter (fun i => len (view i) = len g), w a) ≤ log 2) :
    ¬ log 2 < rate P view w g :=
  not_lt.mpr ((columns P view h len g).trans low)

variable [Fintype G]

theorem charge_once (P : Finset A) (view : A → G) (w : A → ℝ) :
    (∑ g, rate P view w g) = ∑ a ∈ P, w a := by
  exact sum_fiberwise P view w

def weight (r : G → ℝ) (Y : Finset G) (i : G) : ℝ :=
  if i ∈ Y then seen (r i) else exp (-r i)

def likelihood (r : G → ℝ) (Y : Finset G) := ∏ i, weight r Y i

def choose (r : G → ℝ) := univ.filter (fun i => log 2 < r i)

theorem split_set (r : G → ℝ) (Y : Finset G) :
    likelihood r Y = (∏ i ∈ Y, seen (r i)) * ∏ i ∈ univ \ Y, exp (-r i) := by
  unfold likelihood
  rw [← prod_sdiff (subset_univ Y), mul_comm]
  congr 1
  · exact prod_congr rfl fun i hi => if_pos hi
  · exact prod_congr rfl fun i hi => if_neg (mem_sdiff.mp hi).2

theorem total (r : G → ℝ) :
    (∑ Y ∈ (univ : Finset G).powerset, likelihood r Y) = 1 := by
  simp_rw [split_set]
  rw [← prod_add (fun i => seen (r i)) (fun i => exp (-r i))]
  simp [seen]

omit [Fintype G] in
theorem displayed_nonneg {r : G → ℝ} (ok : ∀ i, 0 ≤ r i) (Y : Finset G) (i : G) :
    0 ≤ weight r Y i := by
  unfold weight
  split
  · exact sub_nonneg.mpr (exp_le_one_iff.mpr (neg_nonpos.mpr (ok i)))
  · exact (exp_pos _).le

theorem probability {r : G → ℝ} (ok : ∀ i, 0 ≤ r i) (Y : Finset G) :
    0 ≤ likelihood r Y := prod_nonneg fun i _ => displayed_nonneg ok Y i

theorem cutoff (x : ℝ) : exp (-x) < seen x ↔ log 2 < x := by
  have t : (0:ℝ) < 2 := by norm_num
  have hx : log 2 < x ↔ 2 < exp x := by
    conv_lhs => rw [← exp_lt_exp, exp_log t]
  rw [hx]
  unfold seen
  rw [exp_neg]
  have e := exp_pos x
  rw [inv_eq_one_div]
  constructor
  · intro lt
    have : 1 / exp x < 1/2 := by linarith
    have step := (div_lt_iff e).mp this
    linarith
  · intro lt
    have : 1 / exp x < 1/2 := (div_lt_iff e).mpr (by linarith)
    linarith

theorem complete_mode {r : G → ℝ} (ok : ∀ i, 0 ≤ r i) (Y : Finset G) :
    likelihood r Y ≤ likelihood r (choose r) := by
  apply prod_le_prod (fun i _ => displayed_nonneg ok Y i)
  intro i _
  have t : i ∈ choose r ↔ exp (-r i) < seen (r i) := by simp [choose,cutoff]
  unfold weight
  by_cases hi : i ∈ choose r
  · rw [if_pos hi]
    split
    · exact le_rfl
    · exact (t.mp hi).le
  · rw [if_neg hi]
    split
    · exact le_of_not_gt (mt t.mpr hi)
    · exact le_rfl

theorem cost (r : G → ℝ) (Y : Finset G) (hp : ∀ i ∈ Y, 0 < r i) :
    -log (likelihood r Y) =
      (∑ i, r i) - ∑ i ∈ Y, (r i + log (seen (r i))) := by
  have pos : ∀ i ∈ Y, seen (r i) ≠ 0 := fun i hi =>
    ne_of_gt (sub_pos.mpr (exp_lt_one_iff.mpr (neg_neg_of_pos (hp i hi))))
  have rest : (∏ i ∈ univ \ Y, exp (-r i)) ≠ 0 :=
    ne_of_gt (prod_pos fun i _ => exp_pos _)
  rw [split_set, log_mul (prod_ne_zero_iff.mpr pos) rest, log_prod _ _ pos,
    zero_events, log_exp, sum_add_distrib]
  have splitCost := sum_sdiff (f:=r) (subset_univ Y)
  linarith

theorem sparse_cost (P : Finset A) (view : A → G) (w : A → ℝ)
    (Y : Finset G) (hp : ∀ i ∈ Y, 0 < rate P view w i) :
    -log (likelihood (rate P view w) Y) = (∑ a ∈ P, w a) -
      ∑ i ∈ Y, (rate P view w i + log (seen (rate P view w i))) := by
  rw [cost _ _ hp, charge_once]

end EquiSymbol.SetReading
