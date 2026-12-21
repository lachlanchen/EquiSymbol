import Mathlib.Data.Real.Basic
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
A frontier consists of disjoint *histories*. Two histories may have written
identical marks. A name receives the sum of its stopped histories. An unexpanded
history can give part of its mass to a compatible name or leave the catalogue.
No conditional independence or equality of hidden states is assumed.
-/

noncomputable section
namespace EquiSymbol.VisibleCatalogue
open Finset

variable {P H : Type} [Fintype P] [Fintype H]

def Admissible (may : P → H → Bool) (mass : P → ℝ) (t : P → H → ℝ) : Prop :=
  (∀ p y, 0 ≤ t p y) ∧ (∀ p, ∑ y, t p y ≤ mass p) ∧
  (∀ p y, may p y = false → t p y = 0)

def score (base : H → ℝ) (t : P → H → ℝ) (y : H) :=
  base y + ∑ p, t p y

def cap (may : P → H → Bool) (mass : P → ℝ) (base : H → ℝ) (y : H) :=
  base y + ∑ p, if may p y then mass p else 0

variable {may : P → H → Bool} {mass : P → ℝ} {t : P → H → ℝ}

theorem envelope (ok : Admissible may mass t) (base : H → ℝ) (y : H) :
    base y ≤ score base t y ∧ score base t y ≤ cap may mass base y := by
  refine ⟨le_add_of_nonneg_right (sum_nonneg fun p _ => ok.1 p y), ?_⟩
  unfold score cap
  apply add_le_add_left
  apply sum_le_sum
  intro p _
  cases h : may p y with
  | false => simp [ok.2.2 p y h]
  | true =>
    simp only [if_true]
    exact (single_le_sum (f := t p) (fun i _ => ok.1 p i)
      (mem_univ y)).trans (ok.2.1 p)

omit [Fintype H] in
theorem bounded (hm : ∀ p, 0 ≤ mass p) (base : H → ℝ) (y : H) :
    cap may mass base y ≤ base y + ∑ p, mass p := by
  unfold cap
  exact add_le_add_left (sum_le_sum (fun p _ => by split <;> simp [hm p])) _

variable [DecidableEq H]

def target (may : P → H → Bool) (mass : P → ℝ) (z : H) (p : P) (y : H) : ℝ :=
  if y = z then (if may p z then mass p else 0) else 0

omit [Fintype P] in
theorem target_legal (hm : ∀ p, 0 ≤ mass p) (z : H) :
    Admissible may mass (target may mass z) := by
  unfold Admissible target
  refine ⟨?_, ?_, ?_⟩
  · intro p y
    split
    · split <;> simp [hm p]
    · exact le_refl _
  · intro p
    simp only [sum_ite_eq', mem_univ, if_true]
    split <;> simp [hm p]
  · intro p y h
    by_cases hy : y = z
    · subst y
      simp [h]
    · simp [hy]

omit [Fintype H] in
/-- All mass legally available to a rival can go there while our own
mass stays at its lower limit. This attains the worst pairwise difference. -/
theorem attained (base : H → ℝ) {y z : H} (h : y ≠ z) :
    score base (target may mass z) y - score base (target may mass z) z =
      base y - cap may mass base z := by
  simp [score, target, cap, h]

theorem sharp (hm : ∀ p, 0 ≤ mass p) (base : H → ℝ) (winner : H) :
    (∀ t, Admissible may mass t → ∀ z, winner ≠ z →
      score base t z < score base t winner) ↔
    (∀ z, winner ≠ z → cap may mass base z < base winner) := by
  constructor
  · intro all z hn
    have v := all _ (target_legal hm z) z hn
    have eq := attained (may := may) (mass := mass) base hn
    linarith
  · intro win t h z hn
    exact lt_of_le_of_lt (envelope h base z).2
      (lt_of_lt_of_le (win z hn) (envelope h base winner).1)

/-- A replacement may have many legal continuations out of a history.
The total put on paths still compatible with one particular name cannot
make its upper score increase. -/
theorem refine_cap (w b old : ℝ) (child : P → ℝ) (allows : P → Bool)
    (h : ∀ i, 0 ≤ child i) (hbudget : b + ∑ i, child i ≤ w) :
    old + b + (∑ i, if allows i then child i else 0) ≤ old + w := by
  have a : (∑ i, if allows i then child i else 0) ≤ ∑ i, child i := by
    apply sum_le_sum
    intro i _
    split <;> simp [h i]
  linarith

/-- Scale the complete ledger by the sum of integer child weights.
The numerator update uses only exact integer operations in production. -/
theorem denominator (u m keep d prodWeight : ℝ)
    (hd : 0 < d) (hp : 0 < prodWeight) :
    (u * d - m * (d - keep)) / (prodWeight * d) =
      u / prodWeight - m / prodWeight * (1 - keep / d) := by
  field_simp
  ring

/-- Older-first logit difference after crossing the order and the reply
mark. Additive bias of a fixed mark and a fixed place cancels. -/
theorem orientation (signal mark place mixed : ℝ) :
    ((signal + mark + place + mixed) + (signal - mark + place - mixed) +
      (signal + mark - place - mixed) + (signal - mark - place + mixed)) / 4 =
      signal := by ring

namespace Stability
variable {I : Type} [Fintype I]

/-- Compare expectations of a bounded event at one history. The added
weights and the reference weights use a common scale. The continuation
can differ at every child, in either direction, by at most c. -/
theorem one_step (w d f g : I → ℝ)
    (hw : ∀ i, 0 ≤ w i) (hd : ∀ i, 0 ≤ d i)
    (hg : ∀ i, 0 ≤ g i ∧ g i ≤ 1)
    (F G c e : ℝ)
    (hold : ∑ i, w i * f i = F * ∑ i, w i)
    (hnew : ∑ i, (w i + d i) * g i = G * ((∑ i, w i) + ∑ i, d i))
    (hF : 0 ≤ F ∧ F ≤ 1)
    (hcost : ∑ i, d i ≤ e * ((∑ i, w i) + ∑ i, d i))
    (hc : ∀ i, |g i - f i| ≤ c)
    (hw' : 0 < ∑ i, w i) :
    |G - F| ≤ c + e := by
  have hp : 0 < (∑ i, w i) + ∑ i, d i :=
    add_pos_of_pos_of_nonneg hw' (sum_nonneg fun i _ => hd i)
  have hdif : ∀ i, |(w i + d i) * g i - w i * f i - d i * F| ≤ w i * c + d i := by
    intro i
    have lo := (abs_le.mp (hc i)).1
    have hi := (abs_le.mp (hc i)).2
    apply abs_le.mpr
    constructor
    · nlinarith [mul_le_mul_of_nonneg_left lo (hw i),
        mul_le_mul_of_nonneg_left (show -1 ≤ g i - F by linarith [(hg i).1]) (hd i)]
    · nlinarith [mul_le_mul_of_nonneg_left hi (hw i),
        mul_le_mul_of_nonneg_left (show g i - F ≤ 1 by linarith [(hg i).2]) (hd i)]
  have h := (abs_sum_le_sum_abs (fun i => (w i + d i) * g i - w i * f i - d i * F) (univ : Finset I)).trans
    (sum_le_sum (fun i _ => hdif i))
  simp only [sum_sub_distrib, sum_add_distrib, ← sum_mul, hold, hnew] at h
  have hc' : 0 ≤ c := by
    by_contra! hn
    have hall : ∀ i, w i ≤ 0 := fun i => False.elim
      ((not_lt_of_ge ((abs_nonneg _).trans (hc i))) hn)
    exact not_lt_of_ge (sum_nonpos fun i _ => hall i) hw'
  apply le_of_mul_le_mul_right _ hp
  rw [← abs_of_pos hp, ← abs_mul, abs_of_pos hp]
  convert h.trans _ using 1
  · ring_nf
  · nlinarith [mul_nonneg hc' (sum_nonneg (s := univ) fun i _ => hd i)]

/-- Propagate a uniform conditional event bound through h steps. -/
theorem horizon (a : ℕ → ℝ) (e : ℝ) (z : a 0 = 0)
    (s : ∀ n, a (n+1) ≤ a n + e) (h : ℕ) : a h ≤ h * e := by
  induction h with
  | zero => simp [z]
  | succ n ih =>
    rw [Nat.cast_succ, add_mul, one_mul]
    exact (s n).trans (add_le_add_right ih e)

/-- Strict separation in the approximate law, after paying for both
endpoint events, also preserves the sign in the reference law. -/
theorem transfer (x x' y y' e : ℝ) (hx : |x' - x| ≤ e)
    (hy : |y' - y| ≤ e) (h : y' + 2*e < x') : y < x := by
  linarith [(abs_le.mp hx).2, (abs_le.mp hy).1]

end Stability

end EquiSymbol.VisibleCatalogue
