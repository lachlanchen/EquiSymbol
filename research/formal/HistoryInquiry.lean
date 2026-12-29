import Mathlib.Data.Real.Basic
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

/-!
A pictured question provides both a subject and a line of prose.
The subject distribution is a finite subprobability. The mixing identity
has a statistical interpretation only under the stated two-channel law.
The interval certificate uses no calibration assumption. It takes the
columnwise overlap bounds supplied by BookHistory.two_sided.
-/

noncomputable section
namespace EquiSymbol.HistoryInquiry
open Finset
variable {C P : Type*}

/-- If two letter densities relative to the same prior are multiplied, divide
by the prior once to obtain evidence for a shared subject. -/
theorem shared_evidence (s : Finset C) (prior a b : C → ℝ)
    (ha hb : ℝ) (h : ∀ i ∈ s, 0 < prior i) (ha' : 0 < ha) (hb' : 0 < hb) :
    (∑ i ∈ s, (prior i*a i/ha)*(prior i*b i/hb)/prior i) =
      (∑ i ∈ s, prior i*a i*b i)/(ha*hb) := by
  rw [Finset.sum_div]
  apply sum_congr rfl
  intro i hi
  have h0 := (h i hi).ne'
  field_simp
  ring

/-- Marginalize an equal mixture of a subject-dependent model and an
independent-background model, conditional on visible prose of weight 1/r.
Missing query probability contributes no match in the dependent branch. -/
def marginal (s : Finset C) (L r : ℝ) (q p : C → ℝ) :=
  (1/r) * (1/2 + (1/2)*(∑ i ∈ s, q i * p i / (1/L)))

def joint (L w r : ℝ) := (1+L*w)/r

theorem reduction (s : Finset C) {L r : ℝ} (q p : C → ℝ) :
    2*marginal s L r q p = joint L (∑ i ∈ s, q i*p i) r := by
  unfold marginal joint
  rw [← Finset.sum_div, div_div_eq_mul_div, div_one]
  ring

theorem compare {L a b r u : ℝ} (hr : 0 < r) (hu : 0 < u) :
    joint L b u < joint L a r ↔ (1 + L*b)*r < (1+L*a)*u := by
  unfold joint
  exact div_lt_div_iff hu hr

theorem monotone {L a b r : ℝ} (h : 0 ≤ L) (hr : 0 < r) (hab : a ≤ b) :
    joint L a r ≤ joint L b r := by
  unfold joint
  exact div_le_div_of_nonneg_right (add_le_add_left (mul_le_mul_of_nonneg_left hab h) _) hr.le

def ExactWinner (s : Finset P) (L : ℝ) (v rank : P → ℝ) (k : P) :=
  ∀ i ∈ s, i ≠ k → joint L (v i) (rank i) < joint L (v k) (rank k)

def Guard (s : Finset P) (L : ℝ) (lo hi rank : P → ℝ) (k : P) :=
  ∀ i ∈ s, i ≠ k → (1+L*hi i)*rank k < (1+L*lo k)*rank i

/-- Any simultaneous completion inside the intervals selects this same page. -/
theorem certified (s : Finset P) {L : ℝ} {lo hi rank v : P → ℝ} {k : P}
    (h : 0 ≤ L) (hr : ∀ i ∈ s, 0 < rank i) (hk : k ∈ s)
    (hb : ∀ i ∈ s, lo i ≤ v i ∧ v i ≤ hi i)
    (pass : Guard s L lo hi rank k) : ExactWinner s L v rank k := by
  intro i hi' hne
  apply lt_of_le_of_lt (monotone h (hr i hi') (hb i hi').2)
  apply lt_of_lt_of_le _ (monotone h (hr k hk) (hb k hk).1)
  exact (compare (hr k hk) (hr i hi')).mpr (pass i hi' hne)

/-- The strict guard is also necessary for the box of possible overlaps.
Normalization may make the attainable set smaller than this box. -/
theorem sharp_box (s : Finset P) {L : ℝ} {lo hi rank : P → ℝ} {k : P}
    (h : 0 ≤ L) (hr : ∀ i ∈ s, 0 < rank i) (hk : k ∈ s)
    (ordered : ∀ i ∈ s, lo i ≤ hi i) :
    Guard s L lo hi rank k ↔
      ∀ v : P → ℝ, (∀ i ∈ s, lo i ≤ v i ∧ v i ≤ hi i) → ExactWinner s L v rank k := by
  classical
  constructor
  · exact fun ok v hv => certified s h hr hk hv ok
  · intro safe i hi' ne
    let v : P → ℝ := fun j => if j = k then lo j else hi j
    have boxed : ∀ j ∈ s, lo j ≤ v j ∧ v j ≤ hi j := by
      intro j hj
      dsimp [v]
      split
      · exact ⟨le_rfl, ordered j hj⟩
      · exact ⟨ordered j hj, le_rfl⟩
    have win := safe v boxed i hi' ne
    have cmp := (compare (hr k hk) (hr i hi')).mp win
    simpa [v, ne] using cmp

/-- Lifting every overlap to the same positive integer scale leaves a
comparison of products. This is the comparison used by the runtime. -/
theorem integer_test {scale L low high r u : ℕ} (hs : 0 < scale)
    (hr : 0 < r) (hu : 0 < u) :
    joint L ((high:ℝ)/scale) u < joint L ((low:ℝ)/scale) r ↔
      (scale+L*high)*r < (scale+L*low)*u := by
  have sr : (0:ℝ) < r := Nat.cast_pos.mpr hr
  have su : (0:ℝ) < u := Nat.cast_pos.mpr hu
  have ss : (0:ℝ) < scale := Nat.cast_pos.mpr hs
  rw [compare sr su]
  have lift (a b : ℕ) :
      (1 + (L:ℝ) * (a/ (scale:ℝ))) * b = (((scale+L*a)*b:ℕ):ℝ)/scale := by
    simp only [Nat.cast_mul, Nat.cast_add]
    field_simp
  rw [lift,lift,div_lt_div_right ss]
  exact Nat.cast_lt

/-- Exact additional subject evidence needed to undo a rank disadvantage. -/
theorem reversal {L a b r u : ℝ} (hr : 0 < r) (hu : 0 < u) :
    joint L b u < joint L a r ↔ r-u < L*(a*u-b*r) := by
  rw [compare hr hu]
  constructor <;> intro h <;> linarith

/-- Even perfect agreement cannot overcome this rank ratio. The bound
uses the actual retained query mass m, which need not be one. -/
theorem reach {L a b r u m : ℝ} (hr : 0 < r) (hu : 0 < u)
    (hL : 0 ≤ L) (ha : a ≤ m) (hb : 0 ≤ b) (h : (1+L*m)*u ≤ r) :
    joint L a r ≤ joint L b u := by
  by_contra! bad
  have bad' := (compare hr hu).mp bad
  have one : (1:ℝ) ≤ 1+L*b := le_add_of_nonneg_right (mul_nonneg hL hb)
  have front := mul_le_mul_of_nonneg_right one hr.le
  have back := mul_le_mul_of_nonneg_right (add_le_add_left (mul_le_mul_of_nonneg_left ha hL) (1:ℝ)) hu.le
  linarith

end EquiSymbol.HistoryInquiry
