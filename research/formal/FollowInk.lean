import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
A query-dependent visual path. For any complete finite page, two answer pieces can
occupy disjoint sets of cells, with arbitrary distributions inside those sets.
A small mean spatial loss then forces a change in where the model looks.
The bound counts a loss before a decoding step. It is independent of the
language output and applies to a prediction even when the decoder stops.
-/
noncomputable section
namespace EquiSymbol.FollowInk
open Finset Real

variable {I : Type*}

def cost (s : Finset I) (w p : I → ℝ) : ℝ :=
  ∑ i ∈ s, w i * (log (w i) - log (p i))

def mass (s : Finset I) (p : I → ℝ) : ℝ := ∑ i ∈ s, p i

theorem support (s : Finset I) (w p : I → ℝ)
    (hw : ∀ i ∈ s, 0 < w i) (hp : ∀ i ∈ s, 0 < p i)
    (unit : mass s w = 1) (h : 0 < mass s p) :
    -log (mass s p) ≤ cost s w p := by
  have each : ∀ i ∈ s, w i - p i / mass s p ≤
      w i * (log (w i) - log (p i)) + w i * log (mass s p) := by
    intro i hi
    have a := hw i hi
    have b := hp i hi
    have k := div_pos b h
    have L := mul_le_mul_of_nonneg_left
      (log_le_sub_one_of_pos (div_pos k a)) a.le
    rw [log_div k.ne' a.ne', log_div b.ne' h.ne', mul_sub (w i) (_ / _),
        mul_div_cancel₀ _ a.ne'] at L
    linarith
  have m := sum_le_sum each
  rw [sum_sub_distrib, sum_add_distrib, ← sum_div, ← sum_mul,
      show (∑ i ∈ s, w i) = 1 from unit,
      show (∑ i ∈ s, p i) = mass s p from rfl, div_self h.ne'] at m
  unfold cost
  linarith

theorem insufficient_mass {s : Finset I} {w p : I → ℝ}
    (hw : ∀ i ∈ s, 0 < w i) (hp : ∀ i ∈ s, 0 < p i)
    (unit : mass s w = 1) (h : 0 < mass s p)
    {k : ℝ} (hm : mass s p ≤ k) :
    -log k ≤ cost s w p :=
  le_trans (neg_le_neg (log_le_log h hm)) (support s w p hw hp unit h)

theorem two_regions {a b r : ℝ} (ha : 0 < a) (hb : 0 < b)
    (h : a+b ≤ 2*r) : -2 * log r ≤ -log a - log b := by
  have hr : 0 < r := by linarith
  have prod : a*b ≤ r*r := by
    have k := pow_le_pow_left (add_pos ha hb).le h 2
    nlinarith [sq_nonneg (a-b)]
  have l := log_le_log (mul_pos ha hb) prod
  rw [log_mul ha.ne' hb.ne', log_mul hr.ne' hr.ne'] at l
  linarith

variable [Fintype I]

theorem separated (s t : Finset I) (p : I → ℝ)
    (hd : Disjoint s t) (hp : ∀ i, 0 ≤ p i) (sp : ∑ i, p i = 1) :
    mass s p + mass t p ≤ 1 := by
  classical
  unfold mass
  rw [← sum_union hd]
  exact le_trans (sum_le_sum_of_subset_of_nonneg (subset_univ _) (fun i _ _ => hp i)) sp.le


/-- An outside co-maximizer forces a definite cost, even when an occupied
letter straddles a large number of cells. -/
theorem outside {s : Finset I} {p w : I → ℝ}
    (hw : ∀ i ∈ s, 0 < w i) (hp : ∀ i, 0 < p i)
    (sw : mass s w = 1) (sp : ∑ i, p i = 1) (a : 0 < mass s p)
    {j : I} (out : j ∉ s) (top : ∀ i ∈ s, p i ≤ p j) :
    -log ((s.card:ℝ) / ((s.card:ℝ)+1)) ≤ cost s w p := by
  have b := separated s {j} p (by simpa using out) (fun i => (hp i).le) sp
  rw [show mass {j} p = p j by simp [mass]] at b
  have h : mass s p ≤ (s.card:ℝ)*p j := by
    simpa [mass] using sum_le_sum top
  have n : 0 ≤ (s.card:ℝ) := Nat.cast_nonneg _
  apply insufficient_mass hw (fun i _ => hp i) sw a
  apply (le_div_iff₀ (by linarith : 0 < (s.card:ℝ)+1)).mpr
  nlinarith [mul_le_mul_of_nonneg_left b n]

/-- A loss below the threshold forces the first region's probability to move by
more than δ as the second question replaces the first. -/
theorem movement (s t : Finset I) (w v p q : I → ℝ)
    (hd : Disjoint s t)
    (hw : ∀ i ∈ s, 0 < w i) (hv : ∀ i ∈ t, 0 < v i)
    (hp : ∀ i, 0 < p i) (hq : ∀ i, 0 < q i)
    (sw : mass s w = 1) (sv : mass t v = 1)
    (sq : ∑ i, q i = 1) (a : 0 < mass s p) (b : 0 < mass t q)
    (δ : ℝ) (small : cost s w p + cost t v q < -2*log ((1+δ)/2)) :
    δ < mass s p - mass s q := by
  by_contra! e
  have low := support s w p hw (fun i _ => hp i) sw a
  have hi := support t v q hv (fun i _ => hq i) sv b
  have un := separated s t q hd (fun i => (hq i).le) sq
  have ll := two_regions a b (r:=(1+δ)/2) (by linarith)
  linarith

theorem blind (s t : Finset I) (w v p : I → ℝ)
    (hd : Disjoint s t)
    (hw : ∀ i ∈ s, 0 < w i) (hv : ∀ i ∈ t, 0 < v i)
    (hp : ∀ i, 0 < p i) (sw : mass s w = 1) (sv : mass t v = 1)
    (sp : ∑ i, p i = 1) (a : 0 < mass s p) (b : 0 < mass t p) :
    2*log 2 ≤ cost s w p + cost t v p := by
  by_contra! e
  have z : cost s w p + cost t v p < -2*log ((1+(0:ℝ))/2) := by
    rw [add_zero, one_div, log_inv]
    linarith
  have m := movement s t w v p p hd hw hv hp hp sw sv sp a b 0 z
  linarith

theorem latent (u v z : I → ℝ) :
    ∑ i, (u i - v i)^2 ≤
      2 * ((∑ i, (z i - u i)^2) + ∑ i, (z i - v i)^2) := by
  rw [← sum_add_distrib, mul_sum]
  exact sum_le_sum fun i _ => by nlinarith [sq_nonneg (2*z i-u i-v i)]

theorem assignment {a b c d : ℝ}
    (ha : 0 < a) (hb : 0 < b) (hc : 0 < c) (hd : 0 < d) :
    log c + log d < log a + log b ↔ c*d < a*b := by
  rw [← log_mul hc.ne' hd.ne', ← log_mul ha.ne' hb.ne']
  exact log_lt_log_iff (mul_pos hc hd) (mul_pos ha hb)

end EquiSymbol.FollowInk
end
