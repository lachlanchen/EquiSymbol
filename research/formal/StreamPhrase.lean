import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
# Returning physical evidence from a sequence of unequal runs

I and J index non-padding glyphs in *one* start group and *one* end group.
The sets can coincide. No independence of the two trained logits is assumed.
A nonnegative multiplier can express both the learned pair interaction and
the legal interval mask, with zero representing an impossible quotation.
-/

noncomputable section
namespace EquiSymbol.Phrase
open scoped BigOperators

variable {I J : Type} [Fintype I] [Fintype J]

def mass (p : I → ℝ) : ℝ := ∑ i, p i

def distribute (a : ℝ) (p : I → ℝ) (i : I) : ℝ := a * p i / mass p

def block (p : I → ℝ) (q : J → ℝ) (k : I → J → ℝ) : ℝ :=
  ∑ i, ∑ j, p i * q j * k i j

theorem conserve (a : ℝ) (p : I → ℝ) (hp : mass p ≠ 0) :
    mass (distribute a p) = a := by
  change (∑ i, a * p i / mass p) = a
  rw [← Finset.sum_div, ← Finset.mul_sum]
  exact mul_div_cancel_right₀ a hp

theorem unique (a : ℝ) (p v : I → ℝ) (hp : mass p ≠ 0)
    (ht : mass v = a) (hr : ∀ i j, v i * p j = p i * v j) :
    v = distribute a p := by
  funext i
  apply (eq_div_iff hp).2
  rw [← ht]
  unfold mass
  rw [Finset.mul_sum, mul_comm (∑ x, v x), Finset.mul_sum]
  exact Finset.sum_congr rfl (fun j _ => hr i j)

theorem stable_logit (a c : ℝ) (u : I → ℝ)
    (h : 0 < mass (fun j => Real.exp (u j - c))) (i : I) :
    Real.exp ((u i - c) + (a - Real.log (mass (fun j => Real.exp (u j - c))))) =
      distribute (Real.exp a) (fun j => Real.exp (u j - c)) i := by
  rw [Real.exp_add, Real.exp_sub a, Real.exp_log h, ← mul_div_assoc, mul_comm (Real.exp (u i - c))]
  rfl

theorem full (p : I → ℝ) (q : J → ℝ) (c : ℝ) :
    block p q (fun _ _ => c) = mass p * mass q * c := by
  unfold block mass
  simp only [← Finset.sum_mul, ← Finset.mul_sum]

theorem flat (I J : Type) [Fintype I] [Fintype J] (a b : ℝ) :
    block (fun _ : I => a) (fun _ : J => b) (fun _ _ => 1) =
      (Fintype.card I : ℝ) * Fintype.card J * (a * b) := by
  rw [full]
  simp [mass]
  ring

theorem constant (a b c : ℝ) (p : I → ℝ) (q : J → ℝ)
    (hp : mass p ≠ 0) (hq : mass q ≠ 0) :
    block (distribute a p) (distribute b q) (fun _ _ => c) = a * b * c := by
  rw [full, conserve a p hp, conserve b q hq]

theorem upper (p : I → ℝ) (q : J → ℝ) (k : I → J → ℝ) (c : ℝ)
    (hp : ∀ i, 0 ≤ p i) (hq : ∀ j, 0 ≤ q j) (cap : ∀ i j, k i j ≤ c) :
    block p q k ≤ mass p * mass q * c := by
  rw [← full]
  exact Finset.sum_le_sum fun i _ => Finset.sum_le_sum fun j _ =>
    mul_le_mul_of_nonneg_left (cap i j) (mul_nonneg (hp i) (hq j))

theorem strict_prune (p : I → ℝ) (q : J → ℝ) (k : I → J → ℝ) (c incumbent : ℝ)
    (hp : ∀ i, 0 ≤ p i) (hq : ∀ j, 0 ≤ q j) (hk : ∀ i j, 0 ≤ k i j)
    (cap : ∀ i j, k i j ≤ c) (test : mass p * mass q * c < incumbent) (i : I) (j : J) :
    p i * q j * k i j < incumbent := by
  have pos : ∀ x y, 0 ≤ p x * q y * k x y :=
    fun x y => mul_nonneg (mul_nonneg (hp x) (hq y)) (hk x y)
  apply lt_of_le_of_lt _ (lt_of_le_of_lt (upper p q k c hp hq cap) test)
  change _ ≤ ∑ x, ∑ y, p x * q y * k x y
  exact le_trans (Finset.single_le_sum (s := Finset.univ) (fun y _ => pos i y) (Finset.mem_univ j))
    (Finset.single_le_sum (fun x _ => Finset.sum_nonneg (fun y _ => pos x y)) (Finset.mem_univ i))

/-- Within one short group, forbid end-before-start. With matching endpoint laws the
surviving mass is the average of the full mass and the mass of the diagonal. -/
theorem order_penalty [LinearOrder I] (p : I → ℝ) :
    2 * block p p (fun i j => if i ≤ j then 1 else 0) =
    mass p * mass p + ∑ i, p i * p i := by
  have diag : ∀ i : I, ∑ j, p i * p j * (if i = j then (1 : ℝ) else 0) = p i * p i := by
    intro i
    simp
  have exchange :
      block p p (fun i j => if i ≤ j then 1 else 0) =
      block p p (fun i j => if j ≤ i then 1 else 0) := by
    unfold block
    rw [Finset.sum_comm]
    exact Finset.sum_congr rfl (fun i _ => Finset.sum_congr rfl (fun j _ => by rw [mul_comm (p j)]))
  rw [two_mul]
  calc
    _ = block p p (fun i j => if i ≤ j then 1 else 0) +
        block p p (fun i j => if j ≤ i then 1 else 0) := by rw [← exchange]
    _ = block p p (fun _ _ => 1) + block p p (fun i j => if i = j then 1 else 0) := by
      unfold block
      rw [← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
      apply Finset.sum_congr rfl
      intro i _
      rw [← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
      apply Finset.sum_congr rfl
      intro j _
      rcases lt_trichotomy i j with h | h | h
      · simp [h.le,not_le.mpr h,h.ne]
      · simp [h]
      · simp [h.le,not_le.mpr h,h.ne']
    _ = _ := by
      rw [full, mul_one]
      congr 1
      exact Finset.sum_congr rfl fun i _ => diag i

end EquiSymbol.Phrase
