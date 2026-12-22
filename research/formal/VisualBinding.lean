import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
A partition of the legal title intervals of a *single printed question*.
Each class can contain a different number of intervals. Retain the
location odds within the class and replace its total weight. All laws
below are positive on this fixed support. No assumption of independent
image cues is needed. An absent class is omitted before applying the law.
-/
noncomputable section
open Real Finset
open scoped Classical
namespace EquiSymbol.VisualBinding

variable {K : Type} {I : K → Type} [Fintype K] [∀ k, Fintype (I k)]

abbrev Field (I : K → Type) := (k : K) → I k → ℝ

def mass (p : Field I) (k : K) := ∑ i, p k i

def replace (p : Field I) (r : K → ℝ) : Field I :=
  fun k i => (r k / mass p k) * p k i

def term (u v : ℝ) := u * Real.log (u / v)

def cost (u v : Field I) := ∑ k, ∑ i, term (u k i) (v k i)

def law (p : Field I) := ∀ k i, 0 < p k i

variable {p u : Field I} {r : K → ℝ}

omit [Fintype K] in
theorem positive_mass [∀ k, Nonempty (I k)] (hp : law p) (k : K) :
    0 < mass p k :=
  sum_pos (fun i _ => hp k i) univ_nonempty

omit [Fintype K] in
theorem mass_after (h : ∀ k, 0 < mass p k) (r : K → ℝ) (k : K) :
    mass (replace p r) k = r k := by
  simp only [mass, replace, ← mul_sum]
  exact div_mul_cancel₀ _ (h k).ne'

theorem normalized (h : ∀ k, 0 < mass p k) (hr : ∑ k, r k = 1) :
    ∑ k, ∑ i, replace p r k i = 1 := by
  change ∑ k, mass (replace p r) k = 1
  simp_rw [mass_after h r]
  exact hr

omit [Fintype K] in
theorem positive_replacement (hp : law p) (h : ∀ k, 0 < mass p k)
    (hr : ∀ k, 0 < r k) : law (replace p r) :=
  fun k i => mul_pos (div_pos (hr k) (h k)) (hp k i)

omit [Fintype K] in
theorem same_odds (h : ∀ k, 0 < mass p k)
    (hr : ∀ k, 0 < r k) (k : K) (i j : I k) :
    replace p r k i / replace p r k j = p k i / p k j := by
  unfold replace
  have t := div_pos (hr k) (h k)
  exact mul_div_mul_left _ _ t.ne'

omit [Fintype K] in
theorem same_rank (h : ∀ k, 0 < mass p k) (hr : ∀ k, 0 < r k)
    (k : K) (i j : I k) : replace p r k i ≤ replace p r k j ↔ p k i ≤ p k j :=
  ⟨fun e => le_of_mul_le_mul_left e (div_pos (hr k) (h k)),
   fun e => mul_le_mul_of_nonneg_left e (div_pos (hr k) (h k)).le⟩

omit [Fintype K] in
theorem apply_twice (h : ∀ k, 0 < mass p k) (hr : ∀ k, 0 < r k) (s : K → ℝ) :
    replace (replace p r) s = replace p s := by
  funext k i
  change s k / mass (replace p r) k * (r k / mass p k * p k i) = _
  rw [mass_after h]
  unfold replace
  have t := (hr k).ne'
  have v := (h k).ne'
  field_simp
  ring

omit [Fintype K] in
theorem baseline (p : Field I) (h : ∀ k, 0 < mass p k) :
    replace p (mass p) = p := by
  funext k i
  simp [replace, div_self (h k).ne']

omit [Fintype K] in
theorem log_change (hp : law p) (h : ∀ k, 0 < mass p k) (hr : ∀ k, 0 < r k)
    (k : K) (i : I k) :
    log (replace p r k i) - log (p k i) = log (r k / mass p k) := by
  rw [replace, log_mul (div_pos (hr k) (h k)).ne' (hp k i).ne']
  ring

omit [Fintype K] in
theorem class_cost (hu : law u) (hp : law p) (h : ∀ k, 0 < mass p k)
    (hr : ∀ k, 0 < r k) (k : K) :
    (∑ i, term (u k i) (p k i)) - ∑ i, term (u k i) (replace p r k i) =
      mass u k * log (r k / mass p k) := by
  rw [← sum_sub_distrib, mass, sum_mul]
  apply sum_congr rfl
  intro i _
  unfold term
  rw [← log_change hp h hr k i, log_div (hu k i).ne' (hp k i).ne',
      log_div (hu k i).ne' (positive_replacement hp h hr k i).ne']
  ring

theorem expected_change (hu : law u) (hp : law p) (h : ∀ k, 0 < mass p k)
    (hr : ∀ k, 0 < r k) :
    cost u p - cost u (replace p r) = ∑ k, mass u k * log (r k / mass p k) := by
  rw [cost, cost, ← sum_sub_distrib]
  exact sum_congr rfl fun k _ => class_cost hu hp h hr k

theorem pythagoras (hu : law u) (hp : law p) (h : ∀ k, 0 < mass p k)
    (hr : ∀ k, 0 < r k) (fits : mass u = r) :
    cost u p = cost u (replace p r) + cost (replace p r) p := by
  have a := expected_change hu hp h hr
  rw [fits] at a
  have b := expected_change (positive_replacement hp h hr) hp h hr
  simp_rw [mass_after h r] at b
  have self : cost (replace p r) (replace p r) = 0 := by
    simp [cost, term, div_self (positive_replacement hp h hr _ _).ne']
  rw [self, sub_zero] at b
  linarith

theorem lower_term {x y : ℝ} (hx : 0 < x) (hy : 0 < y) :
    x - y ≤ term x y := by
  have g := mul_le_mul_of_nonneg_left (log_le_sub_one_of_pos (div_pos hy hx)) hx.le
  rw [mul_sub, mul_div_cancel₀ _ hx.ne', mul_one, log_div hy.ne' hx.ne'] at g
  rw [term, log_div hx.ne' hy.ne']
  linarith

theorem strict_term {x y : ℝ} (hx : 0 < x) (hy : 0 < y) (diff : x ≠ y) :
    x - y < term x y := by
  have t : y / x ≠ 1 := fun e => diff.symm ((div_eq_one_iff_eq hx.ne').mp e)
  have g := mul_lt_mul_of_pos_left (log_lt_sub_one_of_pos (div_pos hy hx) t) hx
  rw [mul_sub, mul_div_cancel₀ _ hx.ne', mul_one, log_div hy.ne' hx.ne'] at g
  rw [term, log_div hx.ne' hy.ne']
  linarith

theorem cost_strict (hu : law u) (hp : law p) (same : mass u = mass p)
    (diff : u ≠ p) : 0 < cost u p := by
  obtain ⟨k,i,d⟩ : ∃ k i, u k i ≠ p k i := by
    by_contra! h
    exact diff (funext fun k => funext (h k))
  calc
    0 = ∑ a, ∑ j, (u a j - p a j) := by
      have same' : ∀ a, ∑ j, u a j = ∑ j, p a j := fun a => congrFun same a
      simp_rw [sum_sub_distrib, same', sub_self]
    _ < cost u p := by
      refine sum_lt_sum (fun a _ => sum_le_sum fun j _ =>
        lower_term (hu a j) (hp a j)) ?_
      exact ⟨k, mem_univ _, sum_lt_sum (fun j _ => lower_term (hu k j) (hp k j))
        ⟨i, mem_univ _, strict_term (hu k i) (hp k i) d⟩⟩

theorem unique_minimum (hu : law u) (hp : law p) (h : ∀ k, 0 < mass p k)
    (hr : ∀ k, 0 < r k) (fits : mass u = r) (diff : u ≠ replace p r) :
    cost (replace p r) p < cost u p := by
  have strict := cost_strict hu (positive_replacement hp h hr)
    (fits.trans (funext (mass_after h r)).symm) diff
  rw [pythagoras hu hp h hr fits]
  exact lt_add_of_pos_left _ strict

theorem correction_helps (hu : law u) (hp : law p) (h : ∀ k, 0 < mass p k)
    (hr : ∀ k, 0 < r k) (fits : mass u = r)
    (norm : ∑ k, mass p k = ∑ k, r k) (diff : mass p ≠ r) :
    cost u (replace p r) < cost u p := by
  have d : ∃ k, mass p k ≠ r k := by
    by_contra! e
    exact diff (funext e)
  have lt : 0 < ∑ k, term (r k) (mass p k) := by
    obtain ⟨k,kd⟩ := d
    calc
      0 = ∑ a, (r a - mass p a) := by rw [sum_sub_distrib, norm, sub_self]
      _ < _ := sum_lt_sum (fun a _ => lower_term (hr a) (h a))
        ⟨k, mem_univ _, strict_term (hr k) (h k) kd.symm⟩
  have gain := expected_change hu hp h hr
  rw [fits] at gain
  exact sub_pos.mp (gain.symm ▸ lt : 0 < cost u p - cost u (replace p r))

/-- The number of equally good intervals that would have the same
    total weight as a class, at the height of one specific interval. -/
def multiplicity (p : Field I) (k : K) (i : I k) := mass p k / p k i

omit [Fintype K] in
theorem at_least_one (hp : law p) (k : K) (i : I k) :
    1 ≤ multiplicity p k i := by
  rw [multiplicity, le_div_iff₀ (hp k i), one_mul]
  exact single_le_sum (f := p k) (fun j _ => (hp k j).le) (mem_univ i)

omit [Fintype K] in
theorem at_most_count (hp : law p) (k : K) (i : I k) (best : ∀ j, p k j ≤ p k i) :
    multiplicity p k i ≤ Fintype.card (I k) := by
  rw [multiplicity, div_le_iff₀ (hp k i)]
  calc
    mass p k ≤ ∑ _j : I k, p k i := sum_le_sum fun j _ => best j
    _ = _ := by simp

omit [Fintype K] in
theorem replacement_height (k : K) (i : I k) :
    replace p r k i = r k / multiplicity p k i := by
  rw [replace, multiplicity, div_div_eq_mul_div, div_mul_eq_mul_div]

omit [Fintype K] in
theorem frontier (hp : law p) (h : ∀ k, 0 < mass p k)
    (hr : ∀ k, 0 < r k) (a b : K) (i : I a) (j : I b) :
    replace p r b j < replace p r a i ↔
      multiplicity p a i / multiplicity p b j < r a / r b := by
  have x : 0 < multiplicity p a i := div_pos (h a) (hp a i)
  have y : 0 < multiplicity p b j := div_pos (h b) (hp b j)
  rw [replacement_height, replacement_height, div_lt_div_iff y x,
      div_lt_div_iff y (hr b), mul_comm (r b)]

omit [Fintype K] in
theorem correct_singleton (hp : law p) (h : ∀ k, 0 < mass p k)
    (hr : ∀ k, 0 < r k) (a b : K) (i : I a) (j : I b)
    (unique : ∀ l : I a, l = i) (majority : r b < r a) :
    replace p r b j < replace p r a i := by
  have ha : multiplicity p a i = 1 := by
    have total : mass p a = p a i := by
      unfold mass
      exact sum_eq_single_of_mem i (mem_univ _) (fun l _ hl => (hl (unique l)).elim)
    rw [multiplicity, total, div_self (hp a i).ne']
  rw [frontier hp h hr, ha]
  have one : 1 / multiplicity p b j ≤ 1 := by
    have gt : 0 < multiplicity p b j := div_pos (h b) (hp b j)
    rw [div_le_iff₀ gt, one_mul]
    exact at_least_one hp b j
  exact lt_of_le_of_lt one ((one_lt_div (hr b)).mpr majority)

omit [Fintype K] in
/-- A replacement cannot improve a location error inside the right class. -/
theorem no_internal_repair (h : ∀ k, 0 < mass p k) (hr : ∀ k, 0 < r k)
    (k : K) (truth rival : I k) (error : p k truth < p k rival) :
    replace p r k truth < replace p r k rival :=
  mul_lt_mul_of_pos_left error (div_pos (hr k) (h k))

omit [Fintype K] in
theorem combine_maxima (h : ∀ k, 0 < mass p k) (hr : ∀ k, 0 < r k)
    (j : (k : K) → I k) (best : ∀ k i, p k i ≤ p k (j k))
    (a : K) (winner : ∀ b, r b / multiplicity p b (j b) ≤ r a / multiplicity p a (j a)) :
    ∀ b i, replace p r b i ≤ replace p r a (j a) := by
  intro b i
  apply le_trans ((same_rank h hr b i (j b)).mpr (best b i))
  rw [replacement_height, replacement_height]
  exact winner b

end EquiSymbol.VisualBinding
