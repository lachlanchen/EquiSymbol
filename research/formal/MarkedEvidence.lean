import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-!
A finite conditional law of marked regions. No assumption on the family
of legal actions except that both regions being compared are available.
The units of loss are nats, before multiplication by the training scale.
-/

noncomputable section
open Finset Real
namespace EquiSymbol.MarkedEvidence

variable {ι ω : Type} [Fintype ι] [DecidableEq ι] [Fintype ω]

def mark (A : Finset ι) (i : ι) : ℝ :=
  if i ∈ A then 1 / √(A.card : ℝ) else 0

def readout (x : ι → ℝ) (A : Finset ι) : ℝ :=
  ∑ i, x i * mark A i

def average (w : ω → ℝ) (Y : ω → Finset ι) (i : ι) : ℝ :=
  ∑ y, w y * mark (Y y) i

def height (w : ω → ℝ) (Y : ω → Finset ι) : ℝ := ∑ i, average w Y i

def forecast (w : ω → ℝ) (Y : ω → Finset ι) (i : ι) : ℝ :=
  average w Y i / height w Y

def value (w : ω → ℝ) (Y : ω → Finset ι) (A : Finset ι) : ℝ :=
  ∑ y, w y * readout (mark (Y y)) A

def loss (w : ω → ℝ) (Y : ω → Finset ι) (p : ι → ℝ) : ℝ :=
  ∑ y, w y * readout (fun i => -Real.log (p i)) (Y y)

def CE (q p : ι → ℝ) : ℝ := ∑ i, q i * (-Real.log (p i))

def risk (q p : ι → ℝ) : ℝ := CE q p - CE q q

def H2 (q p : ι → ℝ) : ℝ := ∑ i, (√(q i) - √(p i))^2

theorem mass_score (x : ι → ℝ) (A : Finset ι) :
    readout x A = (∑ i ∈ A, x i) / √(A.card : ℝ) := by
  unfold readout mark
  simp_rw [mul_ite, mul_zero, ← mul_div_assoc, mul_one]
  rw [← sum_filter, filter_mem_eq_inter, univ_inter, sum_div]

theorem agreement (A B : Finset ι) :
    readout (mark A) B = ((A ∩ B).card : ℝ) / (√(A.card : ℝ) * √(B.card : ℝ)) := by
  rw [mass_score]
  unfold mark
  rw [← sum_filter, filter_mem_eq_inter, inter_comm, sum_const, nsmul_eq_mul]
  simp only [div_eq_mul_inv, mul_inv_rev]
  ring

theorem unit_norm (A : Finset ι) (h : A.Nonempty) :
    readout (mark A) A = 1 := by
  have ha : 0 < (A.card : ℝ) := by exact_mod_cast card_pos.mpr h
  rw [agreement, inter_self, Real.mul_self_sqrt ha.le, div_self ha.ne']

omit [Fintype ι] in
theorem bounded (A : Finset ι) (i : ι) : 0 ≤ mark A i ∧ mark A i ≤ 1 := by
  unfold mark
  split_ifs with h
  · have hc : 1 ≤ (A.card : ℝ) := by
      exact_mod_cast (card_pos.mpr (show A.Nonempty from ⟨i,h⟩))
    have hs := Real.sqrt_le_sqrt hc
    rw [Real.sqrt_one] at hs
    exact ⟨by positivity, (div_le_one (by linarith : 0 < √(A.card : ℝ))).mpr hs⟩
  · simp

omit [Fintype ι] in
theorem mean_nonneg (w : ω → ℝ) (Y : ω → Finset ι) (hw : ∀ y, 0 ≤ w y) (i : ι) :
    0 ≤ average w Y i :=
  sum_nonneg fun y _ => mul_nonneg (hw y) (bounded (Y y) i).1

theorem length_scale (w : ω → ℝ) (Y : ω → Finset ι) :
    height w Y = ∑ y, w y * √((Y y).card : ℝ) := by
  unfold height average
  rw [sum_comm]
  apply sum_congr rfl
  intro y _
  rw [← mul_sum]
  congr 1
  unfold mark
  rw [← sum_filter, filter_mem_eq_inter, univ_inter, sum_const, nsmul_eq_mul, mul_one_div]
  exact Real.div_sqrt

theorem simplex (w : ω → ℝ) (Y : ω → Finset ι)
    (hw : ∀ y, 0 ≤ w y) (hz : 0 < height w Y) :
    (∀ i, 0 ≤ forecast w Y i) ∧ ∑ i, forecast w Y i = 1 := by
  constructor
  · exact fun i => div_nonneg (mean_nonneg _ _ hw i) hz.le
  · unfold forecast
    rw [← sum_div]
    exact div_self hz.ne'

theorem average_eq (w : ω → ℝ) (Y : ω → Finset ι) (hz : 0 < height w Y) (i : ι) :
    height w Y * forecast w Y i = average w Y i := by
  unfold forecast
  field_simp

theorem expected_cosine (w : ω → ℝ) (Y : ω → Finset ι)
    (hz : 0 < height w Y) (A : Finset ι) :
    value w Y A = height w Y * readout (forecast w Y) A := by
  unfold value readout
  simp_rw [mul_sum, ← mul_assoc, average_eq w Y hz]
  rw [sum_comm]
  apply sum_congr rfl
  intro i _
  rw [average, sum_mul]

theorem bayes (w : ω → ℝ) (Y : ω → Finset ι)
    (hz : 0 < height w Y) (A B : Finset ι) :
    value w Y A ≤ value w Y B ↔ readout (forecast w Y) A ≤ readout (forecast w Y) B := by
  rw [expected_cosine w Y hz A,expected_cosine w Y hz B]
  exact ⟨fun h => le_of_mul_le_mul_left h hz, fun h => mul_le_mul_of_nonneg_left h hz.le⟩

theorem loss_formula (w : ω → ℝ) (Y : ω → Finset ι)
    (hz : 0 < height w Y) (p : ι → ℝ) :
    loss w Y p = height w Y * CE (forecast w Y) p := by
  unfold loss readout CE
  simp_rw [mul_sum, ← mul_assoc, average_eq w Y hz]
  rw [sum_comm]
  apply sum_congr rfl
  intro i _
  rw [average, sum_mul]
  apply sum_congr rfl
  intro y _
  ring

/-- A sitewise bound that remains valid for sites outside all annotations. -/
theorem local_excess (p q : ℝ) (hp : 0 < p) (hq : 0 ≤ q) :
    (√q - √p)^2 ≤ q * (-Real.log p) - q * (-Real.log q) + (p-q) := by
  rcases hq.eq_or_lt with h|h
  · rw [← h, Real.sqrt_zero, zero_sub, neg_sq, Real.sq_sqrt hp.le]
    simp
  have u := Real.sqrt_pos.2 h
  have v := Real.sqrt_pos.2 hp
  have f := Real.log_le_sub_one_of_pos (div_pos v u)
  rw [Real.log_div v.ne' u.ne', Real.log_sqrt hp.le, Real.log_sqrt h.le] at f
  have m := mul_le_mul_of_nonneg_left f h.le
  have d : q * (√p / √q) = √p * √q := by
    rw [← mul_div_assoc, div_eq_iff u.ne']
    calc
      _ = √p * q := mul_comm _ _
      _ = _ := by rw [mul_assoc,Real.mul_self_sqrt h.le]
  rw [mul_sub q, mul_sub q, d, mul_one] at m
  nlinarith [Real.sq_sqrt hp.le,Real.sq_sqrt h.le]

omit [DecidableEq ι] in
theorem excess (p q : ι → ℝ) (hp : ∀ i, 0 < p i) (hq : ∀ i, 0 ≤ q i)
    (np : ∑ i, p i = 1) (nq : ∑ i, q i = 1) :
    H2 q p ≤ risk q p := by
  have h := sum_le_sum (s:=univ) (fun i _ => local_excess _ _ (hp i) (hq i))
  rw [sum_add_distrib, sum_sub_distrib, sum_sub_distrib, np,nq,sub_self,add_zero] at h
  exact h

omit [DecidableEq ι] in
theorem strict_target (p q : ι → ℝ) (hp : ∀ i, 0 < p i) (hq : ∀ i, 0 ≤ q i)
    (np : ∑ i, p i = 1) (nq : ∑ i, q i = 1) (tie : CE q p ≤ CE q q) : p = q := by
  have r := excess _ _ hp hq np nq
  have bound : H2 q p ≤ 0 := r.trans (sub_nonpos.mpr tie)
  funext i
  have le : (√(q i) - √(p i))^2 ≤ H2 q p :=
    single_le_sum (f:=fun j => (√(q j)-√(p j))^2) (fun j _ => sq_nonneg _) (mem_univ i)
  have eq : √(q i) = √(p i) := sub_eq_zero.mp (sq_eq_zero_iff.mp (le_antisymm
    (le.trans bound) (sq_nonneg _)))
  rw [← Real.sq_sqrt (hp i).le, ← eq, Real.sq_sqrt (hq i)]

theorem calibration (w : ω → ℝ) (Y : ω → Finset ι)
    (hw : ∀ y, 0 ≤ w y) (hz : 0 < height w Y)
    (p : ι → ℝ) (hp : ∀ i, 0 < p i) (np : ∑ i, p i = 1) :
    height w Y * H2 (forecast w Y) p ≤ loss w Y p - loss w Y (forecast w Y) := by
  have q := simplex w Y hw hz
  rw [loss_formula _ _ hz, loss_formula _ _ hz, ← mul_sub]
  exact mul_le_mul_of_nonneg_left (excess _ _ hp q.1 np q.2) hz.le

/-- Cauchy bound for the signed advantage of any pair of legal highlights. -/
theorem advantage (p q : ι → ℝ) (hp : ∀ i, 0 < p i) (hq : ∀ i, 0 ≤ q i)
    (np : ∑ i, p i = 1) (nq : ∑ i, q i = 1) (A B : Finset ι) :
    ((readout q A - readout q B) - (readout p A - readout p B))^2 ≤ 4 * H2 q p := by
  let f := fun i => √(q i) - √(p i)
  let g := fun i => (√(q i) + √(p i)) * (mark A i - mark B i)
  have same : readout q A - readout q B - (readout p A - readout p B) = ∑ i, f i * g i := by
    unfold readout
    rw [← sum_sub_distrib, ← sum_sub_distrib, ← sum_sub_distrib]
    apply sum_congr rfl
    intro i _
    dsimp only [f,g]
    rw [← mul_assoc, mul_comm (√(q i) - √(p i)) (√(q i) + √(p i)), ← sq_sub_sq, Real.sq_sqrt (hq i),Real.sq_sqrt (hp i).le]
    ring
  have bound (i : ι) : (g i)^2 ≤ 2 * (q i + p i) := by
    have t := bounded A i
    have u := bounded B i
    have l : (mark A i - mark B i)^2 ≤ 1 := by
      have a : 0 ≤ 1 - (mark A i - mark B i) := by linarith
      have b : 0 ≤ 1 + (mark A i - mark B i) := by linarith
      nlinarith [mul_nonneg a b]
    dsimp only [g]
    rw [mul_pow]
    apply (mul_le_of_le_one_right (sq_nonneg _) l).trans
    nlinarith [Real.sq_sqrt (hq i),Real.sq_sqrt (hp i).le,sq_nonneg (√(q i) - √(p i))]
  have hg : ∑ i, (g i)^2 ≤ 4 := by
    have b := sum_le_sum (s:=univ) (fun i _ => bound i)
    rw [← mul_sum, sum_add_distrib, np,nq] at b
    linarith
  rw [same]
  apply (sum_mul_sq_le_sq_mul_sq univ f g).trans
  rw [mul_comm 4]
  exact mul_le_mul_of_nonneg_left hg (sum_nonneg fun i _ => sq_nonneg _)

/-- An excess-risk guarantee for the requested visual operation.
No estimate of uncertainty in the reply or text model is assumed. -/
theorem decision_regret (w : ω → ℝ) (Y : ω → Finset ι)
    (hw : ∀ y, 0 ≤ w y) (hz : 0 < height w Y)
    (p : ι → ℝ) (hp : ∀ i, 0 < p i) (np : ∑ i, p i = 1)
    (best observed : Finset ι)
    (opt : value w Y observed ≤ value w Y best)
    (choose : readout p best ≤ readout p observed) :
    (value w Y best - value w Y observed)^2 ≤
    4 * height w Y * (loss w Y p - loss w Y (forecast w Y)) := by
  have d := simplex w Y hw hz
  have a := advantage _ _ hp d.1 np d.2 best observed
  have b := calibration w Y hw hz p hp np
  have h := (bayes w Y hz observed best).mp opt
  rw [expected_cosine _ _ hz, expected_cosine _ _ hz, ← mul_sub, mul_pow]
  have c : (readout (forecast w Y) best - readout (forecast w Y) observed)^2 ≤
      4 * H2 (forecast w Y) p := by
    apply le_trans _ a
    exact pow_le_pow_left (sub_nonneg.mpr h) (by linarith) _
  apply le_trans (mul_le_mul_of_nonneg_left c (sq_nonneg _))
  linarith [mul_le_mul_of_nonneg_left b hz.le]

theorem squared_decision (p : ι → ℝ) (hp : ∀ i, 0 ≤ p i) (A B : Finset ι) :
    readout p A ≤ readout p B ↔
      (∑ i ∈ A, p i)^2 / (A.card : ℝ) ≤ (∑ i ∈ B, p i)^2 / (B.card : ℝ) := by
  have he (X : Finset ι) : (readout p X)^2 = (∑ i ∈ X, p i)^2 / (X.card:ℝ) := by
    rw [mass_score,div_pow,Real.sq_sqrt (by positivity)]
  have ha (X : Finset ι) : 0 ≤ readout p X :=
    sum_nonneg fun i _ => mul_nonneg (hp i) (bounded X i).1
  rw [← he A, ← he B]
  constructor
  · exact fun h => pow_le_pow_left (ha A) h _
  · intro h
    nlinarith [ha A,ha B]

/-- A strict loss-dependent certificate for a displayed region over a rival,
expressed in the same unsquared scores returned by the decoder. -/
theorem strict_choice (w : ω → ℝ) (Y : ω → Finset ι)
    (hw : ∀ y, 0 ≤ w y) (hz : 0 < height w Y)
    (p : ι → ℝ) (hp : ∀ i, 0 < p i) (np : ∑ i, p i = 1)
    (win alt : Finset ι) (ahead : readout p alt < readout p win)
    (gap : 4 * (loss w Y p - loss w Y (forecast w Y)) <
      height w Y * (readout p win - readout p alt)^2) :
    value w Y alt < value w Y win := by
  have d := simplex w Y hw hz
  have a := advantage _ _ hp d.1 np d.2 alt win
  have b := calibration w Y hw hz p hp np
  by_contra! bad
  have less := (bayes w Y hz win alt).mp bad
  have e : (readout p win - readout p alt)^2 ≤ 4 * H2 (forecast w Y) p := by
    apply le_trans _ a
    exact pow_le_pow_left (sub_nonneg.mpr ahead.le) (by linarith) _
  linarith [mul_le_mul_of_nonneg_left e hz.le]

end EquiSymbol.MarkedEvidence
