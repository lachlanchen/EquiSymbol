import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-!
A bounded second observation.  The chemistry analogy is a single occupied
site with an independent local multiplicative weight at each possible site.
We prove facts about the model, not the independence of real observations.
-/

noncomputable section
open Real Finset
namespace EquiSymbol.ReturnOriginal

def tilt (k x : ℝ) : ℝ := (k*x + 1) / (x + k)
def bias (x : ℝ) : ℝ := (x - 1)/(x + 1)

variable {k h x y : ℝ}

theorem local_odds (hy : 0 < y) (x : ℝ) :
    tilt k (x/y) = (k*x + y)/(x+k*y) := by
  have h0 : y ≠ 0 := hy.ne'
  unfold tilt
  rw [← mul_div_assoc, div_add_one h0, div_add' _ _ _ h0]
  simp [div_div_div_cancel_right₀ h0, mul_comm]

theorem neutral (hk : 0 < k) : tilt k 1 = 1 := by
  unfold tilt
  rw [mul_one, add_comm k, div_self (by positivity : 1 + k ≠ 0)]

theorem positive (hk : 0 < k) (hx : 0 ≤ x) : 0 < tilt k x := by
  unfold tilt
  positivity

theorem below (hk : 1 ≤ k) (hx : 0 ≤ x) : tilt k x ≤ k := by
  rw [tilt, div_le_iff₀ (by linarith : 0 < x + k)]
  nlinarith

theorem above (hk : 1 ≤ k) (hx : 0 ≤ x) : 1/k ≤ tilt k x := by
  rw [tilt, div_le_div_iff (by linarith : 0 < k) (by linarith : 0 < x+k)]
  have h1 := mul_nonneg (show 0 ≤ k*k-1 by nlinarith) hx
  nlinarith

theorem ordering (hk : 1 ≤ k) (hx : 0 ≤ x) (hxy : x ≤ y) :
    tilt k x ≤ tilt k y := by
  rw [tilt, tilt, div_le_div_iff (by linarith : 0 < x+k) (by linarith : 0 < y+k)]
  have z := mul_nonneg (show 0 ≤ k*k-1 by nlinarith) (sub_nonneg.mpr hxy)
  nlinarith

theorem contraction (hk : 0 < k) (hx : 0 ≤ x) :
    bias (tilt k x) = bias k * bias x := by
  have u : x+k ≠ 0 := by positivity
  unfold bias tilt
  field_simp
  ring

theorem cascade (hk : 0 < k) (hh : 0 < h) (hx : 0 ≤ x) :
    tilt h (tilt k x) = tilt ((h*k+1)/(h+k)) x := by
  unfold tilt
  field_simp
  ring

theorem polarity (hx : 0 < x) :
    tilt k (1/x) = (tilt k x)⁻¹ := by
  rw [local_odds hx, tilt, inv_div, mul_one, add_comm k, add_comm 1]

theorem log_bracket (hk : 1 ≤ k) (hx : 0 ≤ x) :
    -log k ≤ log (tilt k x) ∧ log (tilt k x) ≤ log k := by
  have p : 0 < k := by linarith
  constructor
  · simpa using log_le_log (by positivity : 0 < 1/k) (above hk hx)
  · exact log_le_log (positive p hx) (below hk hx)

/-- Posterior on an event with prior masses p and 1-p, after summing local weights. -/
def event (p a b : ℝ) := p*a / (p*a + (1-p)*b)

theorem odds_cap (hk : 1 ≤ k) {p a b : ℝ} (h0 : 0 ≤ p) (h1 : p ≤ 1)
    (pa : 0 < a) (pb : 0 < b) (ha : a ≤ k) (hb : 1/k ≤ b) :
    event p a b ≤ event p k (1/k) := by
  have kp : 0 < k := by linarith
  have tmp (u v : ℝ) (hu : 0 < u) (hv : 0 < v) : 0 < p*u+(1-p)*v := by
    rcases h0.eq_or_lt with e|e
    · subst p; simpa using hv
    · exact add_pos_of_pos_of_nonneg (by positivity) (mul_nonneg (by linarith) hv.le)
  rw [event, event, div_le_div_iff (tmp a b pa pb) (tmp k (1/k) kp (by positivity))]
  have le := mul_le_mul ha hb (by positivity) kp.le
  have z := mul_le_mul_of_nonneg_left le (show 0 ≤ p*(1-p) from mul_nonneg h0 (by linarith))
  linarith

theorem event_shift (hk : 1 ≤ k) {p a b : ℝ} (h0 : 0 ≤ p) (h1 : p ≤ 1)
    (pa : 0 < a) (pb : 0 < b) (ha : a ≤ k) (hb : 1/k ≤ b) :
    event p a b - p ≤ bias k := by
  have kp : 0 < k := by linarith
  have z := odds_cap hk h0 h1 pa pb ha hb
  suffices t : event p k (1/k) ≤ p + bias k by linarith
  have hD : 0 < p*k*k + (1-p) := by
    rcases h0.eq_or_lt with e|e
    · subst p; norm_num
    · exact add_pos_of_pos_of_nonneg (by positivity) (by linarith)
  have D : event p k (1/k) = p*k*k/(p*k*k+(1-p)) := by
    unfold event
    rw [← mul_div_mul_right _ _ kp.ne']
    congr 1
    rw [add_mul, mul_assoc (1-p), one_div, inv_mul_cancel₀ kp.ne', mul_one]
  rw [D, bias, div_le_iff₀ hD]
  have hs := mul_nonneg (sub_nonneg.mpr hk) (sq_nonneg ((k+1)*p-1))
  have kt : 0 < k+1 := by linarith
  apply le_of_mul_le_mul_right _ kt
  field_simp
  nlinarith

theorem attained (hk : 1 ≤ k) :
    event (1/(k+1)) k (1/k) - 1/(k+1) = bias k := by
  have d : 1/(k+1)*k + (1-1/(k+1))*(1/k) = 1 := by
    field_simp
    ring
  rw [event,d,div_one,bias]
  field_simp

variable {I : Type} [Fintype I]

def part (w : I → ℝ) := ∑ i, w i
def law (w : I → ℝ) (i : I) := w i / part w

theorem mass_one (w : I → ℝ) (z : 0 < part w) : ∑ i, law w i = 1 := by
  unfold law
  rw [← sum_div]
  exact div_self z.ne'

theorem likelihood_ratio (w R : I → ℝ) (scale : ℝ) (hs : 0 < scale) :
    law (fun i => w i * (R i * scale)) = law (fun i => w i * R i) := by
  funext i
  simp only [law,part,← mul_assoc,← sum_mul]
  rw [mul_div_mul_right _ _ hs.ne']

theorem rank (w : I → ℝ) (z : 0 < part w) (i j : I) :
    law w i ≤ law w j ↔ w i ≤ w j :=
  div_le_div_right z


/-- The inclusive preference is reflexive. A tie goes to the first source index. -/
def beats (i : ℕ) (u : ℝ) (j : ℕ) (v : ℝ) :=
    v < u ∨ (u = v ∧ i ≤ j)

variable {i j : ℕ} {u v lo hi : ℝ}

theorem weaker (e : beats i u j v) (w : x ≤ v) : beats i u j x := by
  rcases e with h|⟨h,o⟩
  · exact Or.inl (lt_of_le_of_lt w h)
  · rcases w.eq_or_lt with a|a
    · exact Or.inr ⟨h.trans a.symm,o⟩
    · exact Or.inl (a.trans_eq h.symm)

theorem strict_cut (h : hi < u) (w : v ≤ hi) : beats i u j v :=
  Or.inl (lt_of_le_of_lt w h)

theorem sharp_cut (a : lo ≤ hi) :
    (∀ y : ℝ, lo ≤ y → y ≤ hi → beats i u j y) ↔ beats i u j hi :=
  ⟨fun e => e hi a le_rfl, fun h _ _ z => weaker h z⟩

theorem earlier (e : j < i) : beats i u j v ↔ v < u := by
  simp [beats, Nat.not_le.mpr e]

theorem later (e : i ≤ j) : beats i u j v ↔ v ≤ u := by
  simp [beats,e]
  exact ⟨fun h => h.elim le_of_lt (fun a => a.ge),
         fun h => h.lt_or_eq.imp id Eq.symm⟩

theorem suffix {score upper : ℕ → ℝ} (seen : ℕ → Prop)
    (known : ∀ j, seen j → beats i u j (score j))
    (cap : ∀ j, ¬seen j → score j ≤ upper j)
    (prune : ∀ j, ¬seen j → beats i u j (upper j)) :
    ∀ j, beats i u j (score j) := by
  intro j
  by_cases a : seen j
  · exact known j a
  · exact weaker (prune j a) (cap j a)

theorem separated_base (hk : 1 ≤ k) (hx : 0 ≤ x) (hy : 0 ≤ y)
    (gap : 2*log k < u-v) :
    v + log (tilt k y) < u + log (tilt k x) := by
  linarith [(log_bracket hk hx).1,(log_bracket hk hy).2]

end EquiSymbol.ReturnOriginal
