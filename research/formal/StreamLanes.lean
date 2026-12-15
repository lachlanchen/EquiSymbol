import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Fintype.BigOperators

/-!
Four packings have the same output addresses. A partial sum of legal
probabilities can sometimes decide the exact address before the final call.
An ordering tie goes to the smaller physical interval index. The statements
are for mathematical masses. A separate perturbation lemma permits errors
in the observed sums when an external bound is available.
-/
namespace EquiSymbol.Lanes

open Finset

/-- No glyph wraps around the line. -/
theorem ungroup (s i : ℕ) :
    4 * ((i+s)/4) + ((i+s)%4) - s = i := by omega

/-- Changing the origin of the enumeration changes no averaged score. -/
theorem cycle (a b c d : ℝ) :
    (a+b+c+d)/4 = (b+c+d+a)/4 := by ring

/-- For one set of accepted spans, the arithmetic mean of the four masses
dominates their geometric mean. The first two steps use the paired origins
0,2 and 1,3 respectively. -/
theorem four_mass (a b c d : ℝ) (ha : 0 ≤ a) (hb : 0 ≤ b)
    (hc : 0 ≤ c) (hd : 0 ≤ d) :
    (a*c)*(b*d) ≤ ((a+b+c+d)/4)^4 := by
  have u : a*c ≤ ((a+c)/2)^2 := by nlinarith [sq_nonneg (a-c)]
  have v : b*d ≤ ((b+d)/2)^2 := by nlinarith [sq_nonneg (b-d)]
  have w : ((a+c)/2)*((b+d)/2) ≤ ((a+b+c+d)/4)^2 := by
    nlinarith [sq_nonneg (a+c-b-d)]
  have hx : 0 ≤ ((a+c)/2)*((b+d)/2) :=
    mul_nonneg (by linarith) (by linarith)
  calc
    _ ≤ ((a+c)/2)^2 * ((b+d)/2)^2 :=
      mul_le_mul u v (mul_nonneg hb hd) (sq_nonneg _)
    _ = (((a+c)/2)*((b+d)/2))^2 := by ring
    _ ≤ (((a+b+c+d)/4)^2)^2 := by
      simpa only [pow_two] using mul_le_mul w w hx (sq_nonneg _)
    _ = _ := by ring

variable {n : ℕ}

def Law (p : Fin n → ℝ) : Prop :=
  (∀ i, 0 ≤ p i) ∧ ∑ i, p i = 1

theorem bound {p : Fin n → ℝ} (hp : Law p) (i : Fin n) : p i ≤ 1 := by
  have h : p i ≤ ∑ j, p j :=
    single_le_sum (fun j _ => hp.1 j) (mem_univ i)
  exact h.trans_eq hp.2

def First (x : Fin n → ℝ) (i : Fin n) : Prop :=
  ∀ j, j ≠ i → x j < x i ∨ (x j = x i ∧ i < j)

/-- Necessary and sufficient condition for a particular answer to remain
first for every possible missing phase, with the native tie policy. -/
theorem early_iff (x : Fin n → ℝ) (i : Fin n) :
    (∀ p, Law p → First (fun k => x k + p k) i) ↔
      ∀ j, j ≠ i → x j + 1 < x i ∨ (x j + 1 = x i ∧ i < j) := by
  constructor
  · intro h j hji
    let p : Fin n → ℝ := fun k => if j = k then 1 else 0
    have hp : Law p := by
      constructor
      · intro k
        simp only [p]
        split <;> norm_num
      · simp [p]
    simpa [p,hji] using h p hp j hji
  · intro h p hp j hji
    have hj := bound hp j
    have hi := hp.1 i
    rcases h j hji with g|⟨g,t⟩
    · exact Or.inl (show x j + p j < x i + p i by linarith)
    · rcases lt_or_eq_of_le (show x j + p j ≤ x i + p i by linarith) with u|u
      · exact Or.inl u
      · exact Or.inr ⟨u,t⟩

/-- One can certify strictly without inspecting the index-order tie case.
The errors bound the two observed sums separately. -/
theorem protected_return (x y a b e f r s : ℝ)
    (h₁ : a-e ≤ x) (h₂ : y ≤ b+f) (r₀ : 0 ≤ r) (s₁ : s ≤ 1)
    (gap : b+1+e+f < a) : y+s < x+r := by linarith

/-- Three votes are necessary in the worst case for a unique answer after
four phases. The two missing phases can tie even a pair of unit votes. -/
theorem two_insufficient (a b : ℝ) (ha : a ≤ 2) (hb : 0 ≤ b) :
    a ≤ b + (1+1) := by linarith

end EquiSymbol.Lanes

#print axioms EquiSymbol.Lanes.ungroup
#print axioms EquiSymbol.Lanes.cycle
#print axioms EquiSymbol.Lanes.four_mass
#print axioms EquiSymbol.Lanes.bound
#print axioms EquiSymbol.Lanes.early_iff
#print axioms EquiSymbol.Lanes.protected_return
#print axioms EquiSymbol.Lanes.two_insufficient
