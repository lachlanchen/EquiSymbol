import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
Conditional evidence and the price of coupling two readings.
These are exact population statements for strictly interior probabilities.
-/

noncomputable section
namespace EquiSymbol.ParallelVacancy
open Real

def occupied (a : ℝ) : ℝ := exp a / (1 + exp a)
def exclusive (p q : ℝ) : ℝ := p * (1 - q) / (p * (1 - q) + (1 - p) * q)

theorem interior (a : ℝ) : 0 < occupied a ∧ occupied a < 1 := by
  unfold occupied
  constructor
  · positivity
  · rw [div_lt_iff (by positivity : 0 < 1 + exp a)]
    linarith

theorem complement (a : ℝ) : 1 - occupied a = 1 / (1 + exp a) := by
  unfold occupied
  field_simp

theorem odds (a : ℝ) : occupied a / (1 - occupied a) = exp a := by
  rw [complement]
  unfold occupied
  field_simp

theorem condition_on_one (a b : ℝ) :
    exclusive (occupied a) (occupied b) = occupied (a - b) := by
  unfold exclusive
  rw [complement, complement]
  unfold occupied
  rw [exp_sub]
  field_simp
  ring

theorem common_offset (a b t : ℝ) :
    exclusive (occupied (a + t)) (occupied (b + t)) =
    exclusive (occupied a) (occupied b) := by
  rw [condition_on_one,condition_on_one]
  congr 1
  ring

theorem log_odds (a : ℝ) : log (occupied a / (1 - occupied a)) = a := by
  rw [odds, log_exp]

theorem exact_content (a b c d : ℝ) :
    exclusive (occupied a) (occupied b) = exclusive (occupied c) (occupied d)
      ↔ ∃ t, c = a + t ∧ d = b + t := by
  constructor
  · rw [condition_on_one, condition_on_one]
    intro h
    have s : a - b = c - d := by
      calc
        a - b = log (occupied (a-b) / (1 - occupied (a-b))) := (log_odds _).symm
        _ = c - d := by rw [h, log_odds]
    exact ⟨c - a, by ring, by linarith⟩
  · rintro ⟨t,rfl,rfl⟩
    exact (common_offset a b t).symm

theorem matched_loss (a b : ℝ) :
    -(log (exclusive (occupied a) (occupied b))) = log (1 + exp (b - a)) := by
  rw [condition_on_one]
  have h : occupied (a-b) = (1+exp (b-a))⁻¹ := by
    unfold occupied
    rw [exp_sub,exp_sub]
    field_simp
    ring
  rw [h,log_inv,neg_neg]

theorem target_odds (a h : ℝ) :
    log (occupied a * occupied h / (1 - occupied a)) =
      a - log (1 + exp (-h)) := by
  have p := (interior h).1
  have r : -log (occupied h) = log (1 + exp (-h)) := by
    simpa only [condition_on_one, sub_zero, zero_sub] using matched_loss h 0
  rw [show occupied a * occupied h / (1 - occupied a) =
    (occupied a / (1 - occupied a)) * occupied h by ring]
  rw [odds,log_mul (exp_pos a).ne' p.ne',log_exp]
  linarith

def excess (p q : ℝ) := p * log (p / q) + (1-p) * log ((1-p)/(1-q))

theorem one_term {p q : ℝ} (hp : 0 < p) (hq : 0 < q) :
    p - q ≤ p * log (p / q) := by
  have h := mul_le_mul_of_nonneg_left (log_le_sub_one_of_pos (div_pos hq hp)) hp.le
  rw [log_div hq.ne' hp.ne', mul_sub p (_ / _), mul_div_cancel₀ _ hp.ne'] at h
  rw [log_div hp.ne' hq.ne']
  linarith

theorem strict_term {p q : ℝ} (hp : 0 < p) (hq : 0 < q) (hne : p ≠ q) :
    p - q < p * log (p / q) := by
  have hn : q / p ≠ 1 := fun h => hne ((div_eq_one_iff_eq hp.ne').mp h).symm
  have h := mul_lt_mul_of_pos_left (log_lt_sub_one_of_pos (div_pos hq hp) hn) hp
  rw [log_div hq.ne' hp.ne', mul_sub p (_ / _), mul_div_cancel₀ _ hp.ne'] at h
  rw [log_div hp.ne' hq.ne']
  linarith

def risk (p q : ℝ) := -(p * log q) - (1 - p) * log (1 - q)

theorem excess_eq {p q : ℝ} (hp : 0 < p ∧ p < 1) (hq : 0 < q ∧ q < 1) :
    excess p q = risk p q - risk p p := by
  unfold risk excess
  rw [log_div hp.1.ne' hq.1.ne',
      log_div (sub_pos.mpr hp.2).ne' (sub_pos.mpr hq.2).ne']
  ring

theorem proper {p q : ℝ} (hp : 0 < p ∧ p < 1) (hq : 0 < q ∧ q < 1) :
    0 ≤ excess p q ∧ (excess p q = 0 ↔ p = q) := by
  have h := one_term (sub_pos.mpr hp.2) (sub_pos.mpr hq.2)
  unfold excess
  constructor
  · linarith [one_term hp.1 hq.1]
  · constructor
    · intro hz
      by_contra hn
      linarith [strict_term hp.1 hq.1 hn]
    · rintro rfl
      rw [div_self hp.1.ne',div_self (sub_pos.mpr hp.2).ne',log_one]
      ring

def objective (p q x y : ℝ) := risk p x + risk q y + 2 * (x - y)^2

theorem price_of_agreement {p q x y : ℝ}
    (hp : 0 < p ∧ p < 1) (hq : 0 < q ∧ q < 1)
    (hx : 0 < x ∧ x < 1) (hy : 0 < y ∧ y < 1)
    (h : objective p q x y ≤ objective p q p q) :
    excess p x + excess q y + 2 * (x - y)^2 ≤ 2 * (p - q)^2 := by
  rw [excess_eq hp hx,excess_eq hq hy]
  unfold objective at h
  linarith

theorem aligned_identification {p x y : ℝ}
    (hp : 0 < p ∧ p < 1) (hx : 0 < x ∧ x < 1) (hy : 0 < y ∧ y < 1)
    (h : objective p p x y ≤ objective p p p p) : x = p ∧ y = p := by
  have k := price_of_agreement hp hp hx hy h
  rw [sub_self] at k
  have a := proper hp hx
  have b := proper hp hy
  have s := sq_nonneg (x-y)
  exact ⟨(a.2.mp (by linarith [b.1,a.1])).symm,(b.2.mp (by linarith [a.1,b.1])).symm⟩

end EquiSymbol.ParallelVacancy
