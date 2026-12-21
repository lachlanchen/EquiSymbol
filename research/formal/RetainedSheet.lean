import Mathlib.Analysis.Normed.Module.Basic
import Mathlib.Data.Real.Sqrt
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Abel

/-!
Selection for a page that must support several future questions.
The response bound freezes every observed head at its own intact prompt.
It makes no assumption about how later layers react to a changed sequence.
-/

noncomputable section
namespace EquiSymbol.RetainedSheet

open Finset
variable {I H V : Type} [NormedAddCommGroup V] [NormedSpace ℝ V]

def total (f : I → ℝ) (D : Finset I) : ℝ := ∑ i ∈ D, f i

def reserve (m : I → ℝ) (D : Finset I) : ℝ := 1 - total m D

def output (a : I → ℝ) (v : I → V) (P : Finset I) : V :=
  ∑ i ∈ P, a i • v i

def updated (a : I → ℝ) (v : I → V) (P D : Finset I) : V :=
  (reserve a D)⁻¹ • (output a v P - output a v D)

theorem retained_sum [DecidableEq I] (a : I → ℝ) (v : I → V) (P D : Finset I)
    (sub : D ⊆ P) (full : total a P = 1) :
    updated a v P D =
      (total a (P \ D))⁻¹ • output a v (P \ D) := by
  classical
  have h : total a (P \ D) = reserve a D := by
    unfold reserve
    rw [← full]
    exact eq_sub_of_add_eq (sum_sdiff sub)
  have k : output a v (P \ D) = output a v P - output a v D :=
    eq_sub_of_add_eq (sum_sdiff sub)
  rw [h, k]
  rfl

theorem fixed_query (a : I → ℝ) (v : I → V) (P D : Finset I)
    (keep : 0 < reserve a D) :
    reserve a D • (updated a v P D - output a v P) =
      ∑ i ∈ D, a i • (output a v P - v i) := by
  simp only [updated, smul_sub, smul_inv_smul₀ keep.ne', sum_sub_distrib, ← sum_smul]
  unfold reserve total
  rw [sub_smul, one_smul]
  unfold output
  abel

def cost (a : I → ℝ) (v : I → V) (P : Finset I) (s : ℝ) (i : I) : ℝ :=
  a i * ‖v i - output a v P‖ / s

theorem response_bound (a : I → ℝ) (v : I → V) (P D : Finset I) (s : ℝ)
    (ha : ∀ i ∈ D, 0 ≤ a i) (hs : 0 ≤ s) (keep : 0 < reserve a D) :
    reserve a D * (‖updated a v P D - output a v P‖ / s) ≤ total (cost a v P s) D := by
  have h := norm_sum_le D (fun i => a i • (output a v P - v i))
  rw [← fixed_query a v P D keep, norm_smul, Real.norm_of_nonneg keep.le] at h
  unfold total cost
  rw [← mul_div_assoc, ← sum_div]
  apply div_le_div_of_nonneg_right _ hs
  refine h.trans (sum_le_sum ?_)
  intro i hi
  rw [norm_smul, Real.norm_of_nonneg (ha i hi), norm_sub_rev]

theorem unit_budget (a d : I → ℝ) (P : Finset I)
    (ha : ∀ i ∈ P, 0 ≤ a i)
    (full : total a P = 1) :
    total (fun i => a i * d i / Real.sqrt (total (fun j => a j * d j ^ 2) P)) P ≤ 1 := by
  let s := Real.sqrt (total (fun i => a i * d i ^ 2) P)
  have hs : 0 ≤ s := Real.sqrt_nonneg _
  have hp : 0 ≤ total (fun i => a i * d i ^ 2) P :=
    sum_nonneg fun i hi => mul_nonneg (ha i hi) (sq_nonneg _)
  have rms : (total (fun i => a i * d i) P)^2 ≤ s^2 := by
    have h := sum_mul_sq_le_sq_mul_sq P (fun i => Real.sqrt (a i))
      (fun i => Real.sqrt (a i) * d i)
    have one : (∑ i ∈ P, (Real.sqrt (a i))^2) = 1 := by
      rw [← full]
      exact sum_congr rfl fun i hi => Real.sq_sqrt (ha i hi)
    have data : (∑ i ∈ P, Real.sqrt (a i) * (Real.sqrt (a i) * d i)) =
        total (fun i => a i * d i) P := by
      apply sum_congr rfl
      intro i hi
      rw [← mul_assoc, ← sq, Real.sq_sqrt (ha i hi)]
    have squares : (∑ i ∈ P, (Real.sqrt (a i) * d i)^2) = s^2 := by
      dsimp [s]
      rw [Real.sq_sqrt hp]
      apply sum_congr rfl
      intro i hi
      rw [mul_pow, Real.sq_sqrt (ha i hi)]
    rwa [one, one_mul, data, squares] at h
  change (∑ i ∈ P, a i * d i / s) ≤ 1
  rw [← sum_div]
  rcases hs.eq_or_lt with z|pos
  · rw [← z, div_zero]
    exact zero_le_one
  apply (div_le_one pos).mpr
  change total (fun i => a i * d i) P ≤ s
  by_contra! bad
  have badsq := mul_pos (sub_pos.mpr bad)
    (add_pos_of_pos_of_nonneg (hs.trans_lt bad) hs)
  nlinarith only [rms,badsq]

def avg (heads : Finset H) (w : H → ℝ) (a : H → I → ℝ) (i : I) : ℝ :=
  ∑ h ∈ heads, w h * a h i

theorem swap_total (heads : Finset H) (w : H → ℝ) (a : H → I → ℝ) (D : Finset I) :
    total (avg heads w a) D = ∑ h ∈ heads, w h * total (a h) D := by
  unfold total avg
  simp_rw [mul_sum]
  rw [sum_comm]

def risk (b m : I → ℝ) (D : Finset I) : ℝ := total b D / reserve m D

theorem pooled_bound (heads : Finset H) (w : H → ℝ) (a b : H → I → ℝ)
    (loss : H → ℝ) (D : Finset I) (hw : ∀ h ∈ heads, 0 ≤ w h)
    (unit : (∑ h ∈ heads, w h) = 1)
    (entry : ∀ h ∈ heads, reserve (a h) D * loss h ≤ total (b h) D)
    (positive : 0 < reserve (avg heads w a) D) :
    (∑ h ∈ heads, w h * (reserve (a h) D * loss h)) /
      (∑ h ∈ heads, w h * reserve (a h) D) ≤
    risk (avg heads w b) (avg heads w a) D := by
  have scale : (∑ h ∈ heads, w h * reserve (a h) D) = reserve (avg heads w a) D := by
    simp only [reserve, mul_sub, mul_one, sum_sub_distrib, swap_total, unit]
  rw [scale, risk, swap_total]
  exact div_le_div_of_nonneg_right (sum_le_sum fun h hh =>
    mul_le_mul_of_nonneg_left (entry h hh) (hw h hh)) positive.le

def score (b m : I → ℝ) (t : ℝ) (i : I) : ℝ := b i + t * m i

def excess (b m : I → ℝ) (D : Finset I) (t : ℝ) : ℝ :=
  total b D - t * reserve m D

theorem linear (b m : I → ℝ) (D : Finset I) (t : ℝ) :
    excess b m D t = total (score b m t) D - t := by
  unfold excess reserve total score
  rw [sum_add_distrib, ← mul_sum]
  ring

theorem at_ratio (b m : I → ℝ) (D : Finset I) (h : 0 < reserve m D) :
    excess b m D (risk b m D) = 0 := by
  unfold excess risk
  rw [div_mul_cancel₀ _ h.ne', sub_self]

theorem linear_iff (b m : I → ℝ) (D E : Finset I)
    (d : 0 < reserve m D) (e : 0 < reserve m E) :
    risk b m D ≤ risk b m E ↔
      total (score b m (risk b m D)) D ≤ total (score b m (risk b m D)) E := by
  have hd := at_ratio b m D d
  rw [linear, sub_eq_zero] at hd
  rw [hd]
  change risk b m D ≤ total b E / reserve m E ↔ _
  rw [le_div_iff₀ e, ← sub_nonneg]
  change 0 ≤ excess b m E (risk b m D) ↔ _
  rw [linear, sub_nonneg]

theorem threshold [DecidableEq I] (f : I → ℝ) (D E : Finset I)
    (k : D.card = E.card) (t : ℝ)
    (inside : ∀ i ∈ D \ E, f i ≤ t)
    (outside : ∀ i ∈ E \ D, t ≤ f i) :
    total f D ≤ total f E := by
  have size : (D \ E).card = (E \ D).card := by
    have x := card_sdiff_add_card_inter D E
    have y := card_sdiff_add_card_inter E D
    rw [inter_comm] at y
    exact Nat.add_right_cancel (x.trans (k.trans y.symm))
  have one := sum_le_sum inside
  have two := sum_le_sum outside
  rw [sum_const, size] at one
  rw [sum_const] at two
  have dd : D \ E = D \ (D ∩ E) := by ext; simp
  have ee : E \ D = E \ (D ∩ E) := by ext; simp
  have cmp := one.trans two
  rw [dd, ee] at cmp
  have fin := add_le_add_left cmp (∑ i ∈ D ∩ E, f i)
  rw [add_comm, add_comm (∑ i ∈ D ∩ E, f i), sum_sdiff (inter_subset_left : D ∩ E ⊆ D),
    sum_sdiff (inter_subset_right : D ∩ E ⊆ E)] at fin
  exact fin

theorem ranked_minimum [DecidableEq I] (b m : I → ℝ) (D E : Finset I)
    (d : 0 < reserve m D) (e : 0 < reserve m E)
    (k : D.card = E.card) (t : ℝ)
    (inside : ∀ i ∈ D \ E, score b m (risk b m D) i ≤ t)
    (outside : ∀ i ∈ E \ D, t ≤ score b m (risk b m D) i) :
    risk b m D ≤ risk b m E :=
  (linear_iff b m D E d e).mpr (threshold _ D E k t inside outside)

theorem descent (b m : I → ℝ) (D E : Finset I)
    (d : 0 < reserve m D) (e : 0 < reserve m E)
    (improved : total (score b m (risk b m D)) E < total (score b m (risk b m D)) D) :
    risk b m E < risk b m D := by
  exact lt_of_not_ge fun h => improved.not_le ((linear_iff b m D E d e).mp h)

/-- Error in a guessed linear test at any set, from errors of the two measures. -/
theorem prediction (b m p q : I → ℝ) (D : Finset I) (t B M : ℝ) (ht : 0 ≤ t)
    (hb : |total p D - total b D| ≤ B) (hm : |total q D - total m D| ≤ M) :
    |excess p q D t - excess b m D t| ≤ B + t * M := by
  have z : excess p q D t - excess b m D t =
      (total p D - total b D) + t * (total q D - total m D) := by
    unfold excess reserve
    ring
  rw [z]
  apply (abs_add _ _).trans
  rw [abs_mul, abs_of_nonneg ht]
  exact add_le_add hb (mul_le_mul_of_nonneg_left hm ht)

/-- Risk under the true measures, including errors of learning and of the
numerical solver. D is the selected removal, E any feasible comparison. -/
theorem regret (b m p q : I → ℝ) (D E : Finset I)
    (t eps tol gap r : ℝ) (rpos : 0 < r)
    (err : 0 ≤ eps) (stop : 0 ≤ tol) (slack : 0 ≤ gap)
    (rd : r ≤ reserve m D) (re : r ≤ reserve m E)
    (hd : |excess p q D t - excess b m D t| ≤ eps)
    (he : |excess p q E t - excess b m E t| ≤ eps)
    (fit : |excess p q D t| ≤ tol)
    (ranked : total (score p q t) D ≤ total (score p q t) E + gap) :
    risk b m D - risk b m E ≤ (2*(tol+eps) + gap) / r := by
  have comp : excess p q D t ≤ excess p q E t + gap := by
    rw [linear, linear]
    linarith only [ranked]
  have top : excess b m D t ≤ tol+eps := by
    linarith only [(abs_le.mp hd).1, (abs_le.mp fit).2]
  have bottom : -(tol+eps+gap) ≤ excess b m E t := by
    linarith only [(abs_le.mp he).2, (abs_le.mp fit).1, comp]
  have up : risk b m D - t ≤ (tol+eps)/r := by
    have eq : risk b m D - t = excess b m D t / reserve m D := by
      unfold risk excess
      rw [sub_div, mul_div_cancel_right₀ _ (rpos.trans_le rd).ne']
    rw [eq]
    exact (div_le_div_of_nonneg_right top (rpos.le.trans rd)).trans
      (div_le_div_of_nonneg_left (add_nonneg stop err) rpos rd)
  have down : t - risk b m E ≤ (tol+eps+gap)/r := by
    have eq : t - risk b m E = -excess b m E t / reserve m E := by
      unfold risk excess
      rw [neg_sub, sub_div, mul_div_cancel_right₀ _ (rpos.trans_le re).ne']
    rw [eq]
    exact (div_le_div_of_nonneg_right (neg_le.mp bottom) (rpos.le.trans re)).trans
      (div_le_div_of_nonneg_left (add_nonneg (add_nonneg stop err) slack) rpos re)
  have h := add_le_add up down
  rw [← add_div] at h
  rw [show 2*(tol+eps)+gap = tol+eps+(tol+eps+gap) by ring]
  linarith only [h]

/-- Total variation after filling the remaining mass in one extra bin. -/
def variation (P : Finset I) (p b : I → ℝ) : ℝ :=
  (total (fun i => |p i-b i|) P + |total p P - total b P|)/2

theorem subset_error [DecidableEq I] (P D : Finset I) (sub : D ⊆ P) (p b : I → ℝ) :
    |total p D - total b D| ≤ variation P p b := by
  let z (i : I) := |p i-b i|
  have split (f : I → ℝ) : total f (P \ D) + total f D = total f P :=
    sum_sdiff sub
  have each (F : Finset I) : |total p F - total b F| ≤ total z F := by
    unfold total
    rw [← sum_sub_distrib]
    exact abs_sum_le_sum_abs _ _
  have move : |total p D - total b D| ≤
      |total p P - total b P| + total z (P \ D) := by
    have eq : total p D - total b D =
        total p P - total b P - (total p (P \ D) - total b (P \ D)) := by
      linarith only [split p, split b]
    rw [eq]
    exact (abs_sub _ _).trans (add_le_add_left (each _) _)
  change _ ≤ (total z P + |total p P - total b P|)/2
  linarith only [move, each D, split z]

theorem learned_test [DecidableEq I] (b m p q : I → ℝ) (P D : Finset I)
    (sub : D ⊆ P) (t : ℝ) (ht : 0 ≤ t) :
    |excess p q D t - excess b m D t| ≤ variation P p b + t * variation P q m :=
  prediction b m p q D t _ _ ht (subset_error P D sub p b) (subset_error P D sub q m)

/-- The same attention mass can value a central and an outlying vector
differently. If the central value equals the intact mean, it can be removed
without any local change even when it has high weight. -/
theorem central_unchanged (a : I → ℝ) (v : I → V) (P D : Finset I)
    (keep : 0 < reserve a D) (central : ∀ i ∈ D, v i = output a v P) :
    updated a v P D = output a v P := by
  have h := fixed_query a v P D keep
  rw [sum_eq_zero (fun i hi => by rw [central i hi, sub_self, smul_zero])] at h
  exact sub_eq_zero.mp ((smul_eq_zero.mp h).resolve_left keep.ne')

end EquiSymbol.RetainedSheet
end
