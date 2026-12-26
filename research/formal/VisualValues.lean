import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Positivity

/-! The visible part of one attention head, holding the arriving states fixed.

s indexes one image. Entries of the weights can be zero for masked locations.
A second application to the difference of two weight fields bounds how far
the same page memory can drive two readings apart. The theorem about minimum
energy is sharp on the full subspace of centred updates. A single shared
matrix learned over a collection can have less freedom than this.
-/

noncomputable section

open Finset
namespace EquiSymbol.VisualValues

variable {I J : Type}

def avg (s : Finset I) (u : I → ℝ) := (∑ i ∈ s, u i) / (s.card : ℝ)
def centre (s : Finset I) (u : I → ℝ) (i : I) := u i - avg s u
def response (s : Finset I) (a v : I → ℝ) := ∑ i ∈ s, a i * v i
def power (s : Finset I) (v : I → ℝ) := ∑ i ∈ s, (v i)^2

theorem conserved (s : Finset I) (v : I → ℝ) :
    ∑ i ∈ s, centre s v i = 0 := by
  rcases s.eq_empty_or_nonempty with h | h
  · simp [h]
  have pos : (s.card : ℝ) ≠ 0 := by
    have := card_pos.mpr h
    positivity
  simp only [centre, sum_sub_distrib, sum_const, nsmul_eq_mul, avg]
  field_simp

theorem twice (s : Finset I) (v : I → ℝ) :
    centre s (centre s v) = centre s v := by
  funext i
  change centre s v i - avg s (centre s v) = centre s v i
  simp only [avg, conserved, zero_div, sub_zero]

theorem energy_split (s : Finset I) (v : I → ℝ) :
    power s v = power s (centre s v) + (s.card : ℝ) * (avg s v)^2 := by
  calc
    _ = ∑ i ∈ s, ((centre s v i)^2 + 2 * avg s v * centre s v i + (avg s v)^2) := by
      apply sum_congr rfl
      intro i _
      unfold centre
      ring
    _ = _ := by
      rw [sum_add_distrib, sum_add_distrib, ← mul_sum, conserved, mul_zero, add_zero]
      simp only [sum_const, nsmul_eq_mul, power]

theorem exact_omission (s : Finset I) (a v : I → ℝ) :
    response s a v - response s a (centre s v) = (∑ i ∈ s, a i) * avg s v := by
  simp only [response, centre, mul_sub, sum_sub_distrib, ← sum_mul]
  ring

theorem matrix_commutes (s : Finset I) (t : Finset J) (b : J → ℝ) (x : I → J → ℝ) (i : I) :
    (∑ k ∈ t, b k * centre s (fun j => x j k) i) =
      centre s (fun j => ∑ k ∈ t, b k * x j k) i := by
  simp only [centre, avg, mul_sub, sum_sub_distrib, mul_div_assoc', mul_sum, sum_div]
  congr 1
  rw [sum_comm]

theorem remove_mean (s : Finset I) (a v : I → ℝ)
    (zero : ∑ i ∈ s, v i = 0) :
    response s a v = response s (centre s a) v := by
  simp only [response, centre, sub_mul, sum_sub_distrib, ← mul_sum, zero, mul_zero, sub_zero]

theorem blind (s : Finset I) (a v : I → ℝ) (c : ℝ) (flat : ∀ i ∈ s, a i = c) :
    response s a (centre s v) = 0 := by
  calc
    _ = ∑ i ∈ s, c * centre s v i := sum_congr rfl fun i hi => by rw [flat i hi]
    _ = 0 := by rw [← mul_sum, conserved, mul_zero]

theorem sharp_bound (s : Finset I) (a v : I → ℝ)
    (zero : ∑ i ∈ s, v i = 0) :
    response s a v ^ 2 ≤ power s (centre s a) * power s v := by
  rw [remove_mean s a v zero]
  exact sum_mul_sq_le_sq_mul_sq s (centre s a) v

theorem vector_bound (s : Finset I) (t : Finset J) (a : I → ℝ) (v : J → I → ℝ)
    (zero : ∀ j ∈ t, ∑ i ∈ s, v j i = 0) :
    (∑ j ∈ t, response s a (v j) ^ 2) ≤
      power s (centre s a) * ∑ j ∈ t, power s (v j) := by
  rw [mul_sum]
  exact sum_le_sum fun j hj => sharp_bound s a (v j) (zero j hj)

theorem difference (s : Finset I) (a b v : I → ℝ) :
    response s a v - response s b v = response s (fun i => a i - b i) v := by
  simp only [response, sub_mul, sum_sub_distrib]

theorem separate_questions (s : Finset I) (a b v : I → ℝ)
    (zero : ∑ i ∈ s, v i = 0) :
    (response s a v - response s b v)^2 ≤ power s (centre s (fun i => a i - b i)) * power s v := by
  rw [difference]
  exact sharp_bound s _ _ zero

def cheapest (s : Finset I) (a : I → ℝ) (target : ℝ) (i : I) :=
  target / power s (centre s a) * centre s a i

theorem cheapest_zero (s : Finset I) (a : I → ℝ) (y : ℝ) :
    ∑ i ∈ s, cheapest s a y i = 0 := by
  simp only [cheapest, ← mul_sum, conserved, mul_zero]

theorem reaches (s : Finset I) (a : I → ℝ) (y : ℝ) (h : 0 < power s (centre s a)) :
    response s a (cheapest s a y) = y := by
  rw [remove_mean _ _ _ (cheapest_zero s a y)]
  calc
    _ = (y / power s (centre s a)) * power s (centre s a) := by
      unfold response
      rw [show (y / power s (centre s a)) * power s (centre s a) =
          ∑ i ∈ s, y / power s (centre s a) * centre s a i ^ 2 from mul_sum _ _ _]
      exact sum_congr rfl fun i _ => by unfold cheapest; ring
    _ = y := div_mul_cancel₀ _ h.ne'

theorem minimum (s : Finset I) (a v : I → ℝ) (y : ℝ)
    (h : 0 < power s (centre s a)) (zero : ∑ i ∈ s, v i = 0)
    (wanted : response s a v = y) :
    power s (cheapest s a y) = y^2 / power s (centre s a) ∧
    power s (cheapest s a y) ≤ power s v := by
  have exactCost : power s (cheapest s a y) = y^2 / power s (centre s a) := by
    calc
      _ = (y / power s (centre s a))^2 * power s (centre s a) := by
        simp only [power, cheapest, mul_pow, mul_sum]
      _ = _ := by simp only [div_pow, sq (power s (centre s a))]; field_simp [h.ne']; ring
  refine ⟨exactCost, ?_⟩
  rw [exactCost, div_le_iff₀ h, mul_comm, ← wanted]
  exact sharp_bound s a v zero

theorem two_question_budget (s : Finset I) (a b v : I → ℝ) (y : ℝ)
    (h : 0 < power s (centre s (fun i => a i - b i)))
    (zero : ∑ i ∈ s, v i = 0)
    (wanted : response s a v - response s b v = y) :
    let w := cheapest s (fun i => a i - b i) y
    (∑ i ∈ s, w i) = 0 ∧ response s a w - response s b w = y ∧ power s w ≤ power s v := by
  rw [difference] at wanted
  refine ⟨cheapest_zero _ _ _, ?_, (minimum s _ v y h zero wanted).2⟩
  rw [difference]
  exact reaches _ _ _ h

theorem rounding (s : Finset I) (a v seen : I → ℝ) (zero : ∑ i ∈ s, v i = 0) :
    response s a seen =
      response s (centre s a) v + response s a (fun i => seen i - v i) := by
  rw [← remove_mean s a v zero]
  unfold response
  rw [← sum_add_distrib]
  exact sum_congr rfl fun i _ => by ring

theorem residual_bound (s : Finset I) (a v seen : I → ℝ) (zero : ∑ i ∈ s, v i = 0) :
    (response s a seen - response s (centre s a) v)^2 ≤
       power s a * power s (fun i => seen i - v i) := by
  rw [rounding s a v seen zero, add_sub_cancel_left]
  exact sum_mul_sq_le_sq_mul_sq s _ _

end EquiSymbol.VisualValues
