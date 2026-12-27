import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.BigOperators.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
A visual reader assigns mass sᵢ eⱼ to a proposed quotation. Only legal crops
can be returned. The fitting event may include several copies at different
locations. At deployment the maximal *single* crop is returned.
-/
noncomputable section
namespace EquiSymbol.WholeIntervals
open Finset Real
variable {ι : Type}

def weight (s e : ι → ℝ) (p : ι × ι) : ℝ := s p.1 * e p.2

/-- Multiplying two separate endpoint normalizers charges all out-of-order pairs. -/
theorem fullRectangle (S : Finset ι) (s e : ι → ℝ) :
    (∑ p ∈ S ×ˢ S, weight s e p) = (∑ i ∈ S, s i) * ∑ j ∈ S, e j := by
  rw [Finset.sum_product, Finset.sum_mul]
  exact Finset.sum_congr rfl fun i _ => (Finset.mul_sum S e (s i)).symm

theorem legalMass (S : Finset ι) (L : Finset (ι × ι)) (s e : ι → ℝ)
    (hl : L ⊆ S ×ˢ S) (hs : ∀ i, 0 ≤ s i) (he : ∀ i, 0 ≤ e i) :
    (∑ p ∈ L, weight s e p) ≤ (∑ i ∈ S, s i) * ∑ j ∈ S, e j := by
  rw [← fullRectangle]
  exact sum_le_sum_of_subset_of_nonneg hl fun p _ _ => mul_nonneg (hs p.1) (he p.2)

/-- The independent loss exceeds the event loss by *two* terms, even with
the same network and logits. Smaller training loss alone cannot certify a gain. -/
theorem lossIdentity (point event legal full : ℝ)
    (hp : 0 < point) (ha : 0 < event) (hz : 0 < legal) (hf : 0 < full) :
    -log (point / full) = -log (event / legal) + log (full / legal) + log (event / point) := by
  rw [log_div hp.ne' hf.ne', log_div ha.ne' hz.ne', log_div hf.ne' hz.ne',
      log_div ha.ne' hp.ne']
  ring

theorem eventDominates (point event legal full : ℝ)
    (hp : 0 < point) (ha : point ≤ event) (hz : 0 < legal) (hf : legal ≤ full) :
    -log (event / legal) ≤ -log (point / full) := by
  rw [lossIdentity point event legal full hp (hp.trans_le ha) hz (hz.trans_le hf)]
  have a := log_nonneg ((one_le_div hp).mpr ha)
  have b := log_nonneg ((one_le_div hz).mpr hf)
  linarith

/-- A sharp guarantee for returning a *particular address*, up to the equivalence
of valid occurrences. Unit event mass is unnecessary, a bare majority can fail. -/
theorem maximalIsAccepted [DecidableEq ι] (U A : Finset ι) (m : ι → ℝ)
    (h : A ⊆ U) (pos : ∀ i, 0 ≤ m i) (winner : ι) (hw : winner ∈ U)
    (top : ∀ j ∈ U, m j ≤ m winner)
    (threshold : (A.card : ℝ) * (∑ j ∈ U \ A, m j) < ∑ j ∈ A, m j) :
    winner ∈ A := by
  by_contra missed
  have hd : winner ∈ U \ A := mem_sdiff.mpr ⟨hw, missed⟩
  have hp : m winner ≤ ∑ j ∈ U \ A, m j :=
    single_le_sum (f := m) (fun j _ => pos j) hd
  have upper := sum_le_sum (s := A) (f := m)
    (g := fun _ => ∑ j ∈ U \ A, m j) fun j hj => (top j (h hj)).trans hp
  rw [sum_const, nsmul_eq_mul] at upper
  exact (not_le.mpr threshold) upper

/-- Two occurrences together can easily be more probable than the mode. -/
theorem majorityCanMiss : (30 : ℝ) + 30 > 40 ∧ (30 : ℝ) < 40 ∧
    ¬ (2 : ℝ) * 40 < 30 + 30 := by
  constructor
  · linarith
  constructor <;> linarith

/-- With equal masses on reversed questions, both reciprocal choices have
a joint probability of at most a quarter. This is tight at the tie. -/
theorem blindJoint (a b : ℝ) (pa : 0 < a) (pb : 0 < b) :
    a / (a + b) * (b / (b + a)) ≤ 1 / (4 : ℝ) := by
  rw [div_mul_div_comm]
  apply (div_le_div_iff (mul_pos (add_pos pa pb) (add_pos pb pa)) (by linarith : (0:ℝ)<4)).mpr
  nlinarith [sq_nonneg (a-b)]

theorem blindLoss (a b : ℝ) (pa : 0 < a) (pb : 0 < b) :
    log 4 ≤ -log (a / (a+b)) - log (b / (b+a)) := by
  have u := div_pos pa (add_pos pa pb)
  have v := div_pos pb (add_pos pb pa)
  have bound := log_le_log (mul_pos u v) (blindJoint a b pa pb)
  rw [log_mul u.ne' v.ne', one_div, log_inv] at bound
  linarith

/-- With common offsets on log masses, blindly reassigning endpoints
cannot help on both opposite requests. A question-dependent log-odds shift
removes any fixed answer preference. -/
theorem relativeEvidence (x y u v q r a b : ℝ) :
    ((x + q + a) - (y + q + b)) - ((u + r + a) - (v + r + b))
    = (x - y) - (u - v) := by ring

end EquiSymbol.WholeIntervals
