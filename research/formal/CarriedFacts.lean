import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-!
One question and one receiving page are fixed. The finite random input
is a choice of an inserted strip. A reader can decline, represented by
its own outcome. No extra state is sent between the two calls.
-/

noncomputable section
open Real Finset
namespace EquiSymbol.CarriedFacts

variable {I A B : Type} [Fintype I] [DecidableEq A] [DecidableEq B]
  (p : I → ℝ) (x : I → A) (g : A → B)

def mass (i : I) := ∑ j, if x j = x i then p j else 0

/-- Information, in nats for a probability vector p. Deterministic
    observations have no conditional entropy given their inputs. -/
def info := ∑ i, p i * (-log (mass p x i))

theorem mass_pos (hp : ∀ i, 0 < p i) (i : I) : 0 < mass p x i := by
  unfold mass
  refine sum_pos' (fun j _ => ?_) ⟨i, mem_univ _, ?_⟩
  · split
    · exact (hp j).le
    · exact le_rfl
  · simpa only [if_true] using hp i

theorem mass_mono (hp : ∀ i, 0 < p i) (i : I) :
    mass p x i ≤ mass p (g ∘ x) i := by
  apply sum_le_sum
  intro j _
  by_cases h : x j = x i
  · simp [Function.comp_apply, h]
  rw [if_neg h]
  split
  · exact (hp j).le
  · exact le_rfl

theorem strict_pool (hp : ∀ i, 0 < p i) {i j : I}
    (h : x j ≠ x i) (e : g (x j) = g (x i)) :
    mass p x i < mass p (g ∘ x) i := by
  unfold mass
  apply sum_lt_sum
  · intro k _
    by_cases a : x k = x i
    · simp [Function.comp_apply, a]
    rw [if_neg a]
    split
    · exact (hp k).le
    · exact le_rfl
  · refine ⟨j, mem_univ _, ?_⟩
    simp only [Function.comp_apply, if_neg h, if_pos e]
    exact hp j

theorem loss (hp : ∀ i, 0 < p i) :
    info p x - info p (g ∘ x) =
        ∑ i, p i * log (mass p (g ∘ x) i / mass p x i) := by
  unfold info
  rw [← sum_sub_distrib]
  refine sum_congr rfl fun i _ => ?_
  rw [log_div (mass_pos p (g ∘ x) hp i).ne' (mass_pos p x hp i).ne']
  ring

theorem processing (hp : ∀ i, 0 < p i) : info p (g ∘ x) ≤ info p x := by
  apply sum_le_sum
  intro i _
  exact mul_le_mul_of_nonneg_left
    (neg_le_neg (log_le_log (mass_pos p x hp i) (mass_mono p x g hp i))) (hp i).le

/-- No information is lost exactly when the downstream observer
    distinguishes all distinct inputs that can actually occur. -/
theorem no_loss (hp : ∀ i, 0 < p i) :
    info p (g ∘ x) = info p x ↔
      ∀ i j, g (x i) = g (x j) → x i = x j := by
  constructor
  · intro e i j eq
    by_contra h
    have lt : info p (g ∘ x) < info p x := by
      unfold info
      apply sum_lt_sum
      · exact fun k _ => mul_le_mul_of_nonneg_left
          (neg_le_neg (log_le_log (mass_pos p x hp k) (mass_mono p x g hp k))) (hp k).le
      · refine ⟨j, mem_univ _, ?_⟩
        exact mul_lt_mul_of_pos_left
          (neg_lt_neg (log_lt_log (mass_pos p x hp j) (strict_pool p x g hp h eq))) (hp j)
    exact lt.ne e
  · intro e
    have same (i : I) : mass p (g ∘ x) i = mass p x i := by
      unfold mass
      refine sum_congr rfl fun j _ => ?_
      by_cases a : x j = x i
      · simp [Function.comp_apply, a]
      simp [Function.comp_apply, a, mt (e j i) a]
    unfold info
    simp_rw [same]

def fair (_ : Bool) : ℝ := 1 / 2

/-- Two equiprobable interventions. The answer carries exactly one bit
    precisely when the two observations are different. -/
theorem fair_value (y : Bool → A) :
    info fair y = if y false = y true then 0 else log 2 := by
  by_cases h : y false = y true
  · simp [info, mass, fair, Fintype.sum_bool, h]
    norm_num
  · simp [info, mass, fair, Fintype.sum_bool, h, Ne.symm h, Real.log_div]
    ring

theorem follows (y : Bool → A) (a b : B) (h : a ≠ b)
    (l : g (y false) = a) (r : g (y true) = b) :
    info fair y = log 2 ∧ info fair (g ∘ y) = log 2 := by
  have z : g (y false) ≠ g (y true) := by rw [l,r]; exact h
  have v : y false ≠ y true := fun e => z (congrArg g e)
  simp only [fair_value, Function.comp_apply, if_neg z, if_neg v, and_self]

/-- An output determined by the question alone carries no information
    about the inserted reply. -/
theorem no_read (y : Bool → A) (same : y false = y true) :
    info fair y = 0 := by
  rw [fair_value, if_pos same]

end EquiSymbol.CarriedFacts
