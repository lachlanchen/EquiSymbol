import Mathlib.Data.Real.Sqrt
import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.LinearCombination

/-!
A change of face or Chinese form leaves the finite set of legal offsets
unchanged. Write x and y for the vectors of positive square roots of the
two answer distributions. A shift of winner requires a definite separation
in these coordinates. Nothing in the argument assumes the winner is right.
-/

namespace EquiSymbol.Agreement

variable {I : Type}

def Aff (s : Finset I) (x y : I → ℝ) := ∑ i ∈ s, x i * y i

theorem rootUnit (s : Finset I) (p : I → ℝ)
    (hp : ∀ i ∈ s, 0 ≤ p i) (mass : ∑ i ∈ s, p i = 1) :
    Aff s (fun i => Real.sqrt (p i)) (fun i => Real.sqrt (p i)) = 1 := by
  unfold Aff
  exact (Finset.sum_congr rfl fun i hi => Real.mul_self_sqrt (hp i hi)).trans mass

theorem residual (s : Finset I) (x y : I → ℝ) (a : ℝ)
    (hx : Aff s x x = 1) (hy : Aff s y y = 1) :
    ∑ i ∈ s, (x i - a * y i)^2 = 1 - 2 * a * Aff s x y + a^2 := by
  have e : ∀ i, (x i - a * y i)^2 = x i*x i - 2*a*(x i*y i) + a^2*(y i*y i) := by
    intro i
    ring
  simp only [Aff] at hx hy ⊢
  simp_rw [e]
  rw [Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum, ← Finset.mul_sum, hx, hy]
  ring

theorem squaredHellinger (s : Finset I) (x y : I → ℝ)
    (hx : Aff s x x = 1) (hy : Aff s y y = 1) :
    (∑ i ∈ s, (x i - y i)^2) = 2*(1 - Aff s x y) := by
  have h := residual s x y 1 hx hy
  simp only [one_mul] at h
  linarith only [h]

theorem twoSlots (s : Finset I) (z : I → ℝ) (i j : I)
    (hi : i ∈ s) (hj : j ∈ s) (different : j ≠ i) :
    z i ^ 2 + z j ^ 2 ≤ ∑ k ∈ s, z k ^ 2 := by
  classical
  have mem : j ∈ s.erase i := Finset.mem_erase.mpr ⟨different, hj⟩
  have h : z j^2 ≤ ∑ k ∈ s.erase i, z k^2 :=
    Finset.single_le_sum (f := fun k => z k ^ 2) (fun k _ => sq_nonneg _) mem
  have w := Finset.sum_erase_add (s := s) (fun k => z k^2) hi
  rw [← w, add_comm]
  exact add_le_add_right h _

/-- Subtract the projection on the other observation before looking at
    the two competing locations. This saves the quadratic term. -/
theorem flip (s : Finset I) (x y : I → ℝ) (i j : I) (d : ℝ)
    (hi : i ∈ s) (hj : j ∈ s) (different : j ≠ i)
    (hx : Aff s x x = 1) (hy : Aff s y y = 1) (ha : 0 ≤ Aff s x y)
    (hd : 0 ≤ d) (margin : d ≤ x i - x j) (changed : y i ≤ y j) :
    d ^ 2 ≤ 2*(1 - (Aff s x y)^2) := by
  let a := Aff s x y
  let z := fun k => x k - a * y k
  have h1 : d ≤ z i - z j := by
    dsimp only [z]
    linarith only [margin, mul_le_mul_of_nonneg_left changed (show 0 ≤ a from ha)]
  have h2 := twoSlots s z i j hi hj different
  have h3 : (∑ k ∈ s, z k^2) = 1 - a^2 := by
    rw [show (∑ k ∈ s, z k^2) = 1 - 2*a*a + a^2 from residual s x y a hx hy]
    ring
  have h4 : d^2 ≤ (z i - z j)^2 := by nlinarith only [hd,h1]
  change d^2 ≤ 2*(1 - a^2)
  nlinarith only [h2,h3,h4,sq_nonneg (z i + z j)]

theorem certified (s : Finset I) (x y : I → ℝ) (i : I) (d : ℝ)
    (hi : i ∈ s) (hx : Aff s x x = 1) (hy : Aff s y y = 1)
    (pos : ∀ k ∈ s, 0 ≤ x k ∧ 0 ≤ y k)
    (hd : 0 ≤ d) (margin : ∀ j ∈ s, j ≠ i → d ≤ x i - x j)
    (test : 2*(1-(Aff s x y)^2) < d^2) :
    ∀ j ∈ s, j ≠ i → y j < y i := by
  have nonneg : 0 ≤ Aff s x y :=
    Finset.sum_nonneg (fun k hk => mul_nonneg (pos k hk).1 (pos k hk).2)
  intro j hj hj'
  exact lt_of_not_ge fun h => (not_le_of_gt test)
    (flip s x y i j d hi hj hj' hx hy nonneg hd (margin j hj hj') h)

/-- At a two-way tie of the second distribution the bound can be attained. -/
theorem boundary (u v a : ℝ) (norm : u^2 + v^2 = 1) (tie : 2*a^2 = 1) :
    (u-v)^2 = 2*(1-(u*a + v*a)^2) := by
  linear_combination 2 * norm + (u+v)^2 * tie

/-- Remove normalization. The positive denominators are otherwise immaterial.
    This is the comparison performed on outward integer endpoints. -/
theorem raw (a b c d : ℝ) (ha : 0 < a) (hb : 0 < b)
    (h : b * (2*a - d^2) < 2*c^2) :
    2*(1-c^2/(a*b)) < d^2 / a := by
  have ha' := ha.ne'
  have hab := mul_pos ha hb
  calc
    _ = (2*(a*b - c^2))/(a*b) := by field_simp
    _ < (d^2*b)/(a*b) := by
      apply (div_lt_div_right hab).mpr
      nlinarith only [h]
    _ = _ := by field_simp; ring

theorem enclosure (a b c d A B C D : ℝ)
    (ha : a ≤ A) (hb : 0 ≤ b) (hb' : b ≤ B)
    (hc : 0 ≤ C) (hc' : C ≤ c)
    (hd : 0 ≤ D) (hd' : D ≤ d) (hgap : D^2 ≤ 2*A)
    (h : B * (2*A-D^2) < 2*C^2) :
    b * (2*a-d^2) < 2*c^2 := by
  have e : 2*a-d^2 ≤ 2*A-D^2 := by nlinarith only [ha,hd,hd']
  have f := mul_le_mul_of_nonneg_left e hb
  have g := mul_le_mul_of_nonneg_right hb' (sub_nonneg.mpr hgap)
  have p : 2*C^2 ≤ 2*c^2 := by nlinarith only [hc,hc']
  linarith only [f,g,h,p]

/-- One step of the fixed-point exponent table. -/
theorem expBracket (t : ℝ) (_ht : 0 ≤ t) :
    1-t ≤ Real.exp (-t) ∧ Real.exp (-t)*(1+t) ≤ 1 := by
  constructor
  · linarith only [Real.add_one_le_exp (-t)]
  · have h : 1+t ≤ Real.exp t := by linarith only [Real.add_one_le_exp t]
    have z := mul_le_mul_of_nonneg_left h (Real.exp_pos (-t)).le
    rw [← Real.exp_add, neg_add_cancel, Real.exp_zero] at z
    exact z

end EquiSymbol.Agreement
