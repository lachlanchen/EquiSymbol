import Mathlib.Data.Real.Sqrt
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum

/-!
An a posteriori bound for finite forecasts. The square-root bonuses are
aggregated over possibly repeated subsets of actions. The observed residual
uses an interval for the Lagrange multiplier, rather than its actual value.
-/
noncomputable section
namespace EquiSymbol.StationaryInk

open Real Finset
variable {I J : Type}

theorem likelihood {q z p r : ℝ} (a : 0 < q) (b : 0 < z)
    (u : q ≤ 1) (v : z ≤ 1) (nr : 0 < r) (w : r ≤ p) :
    (z-q)^2*r ≤ (z-q) * (p/q - p/z) := by
  have h : (z-q)*(p/q-p/z) = ((z-q)^2*p)/(q*z) := by
    field_simp
    ring
  rw [h]
  apply (le_div_iff₀ (mul_pos a b)).mpr
  have y : q*z ≤ 1 := by nlinarith
  linarith only [mul_le_mul_of_nonneg_left w (sq_nonneg (z-q)),
    mul_le_mul_of_nonneg_left y (mul_nonneg (sq_nonneg (z-q)) nr.le)]

theorem direction {q z w : ℝ} (a : 0 < q) (b : 0 < z) (nw : 0 ≤ w) :
    0 ≤ (z-q) * (w/√q-w/√z) := by
  rcases le_total q z with h|h
  · exact mul_nonneg (sub_nonneg.mpr h) (sub_nonneg.mpr
      (div_le_div_of_nonneg_left nw (sqrt_pos_of_pos a) (sqrt_le_sqrt h)))
  · exact mul_nonneg_of_nonpos_of_nonpos (sub_nonpos.mpr h) (sub_nonpos.mpr
      (div_le_div_of_nonneg_left nw (sqrt_pos_of_pos b) (sqrt_le_sqrt h)))

open scoped Classical

def mass (g : Finset I) (v : I → ℝ) := ∑ i ∈ g, v i

def addend (g : Finset I) (w : ℝ) (v : I → ℝ) (i : I) :=
  if i ∈ g then w / √(mass g v) else 0

theorem group_slope (q z : I → ℝ) (s g : Finset I) (subset : g ⊆ s)
    (w : ℝ) (nw : 0 ≤ w) (a : 0 < mass g q) (b : 0 < mass g z) :
    0 ≤ ∑ i ∈ s, (z i-q i) * (addend g w q i - addend g w z i) := by
  rw [← sum_subset subset (by
    intro x _ h
    simp [addend,h])]
  have h := direction a b nw
  unfold mass at h
  rw [← sum_sub_distrib, sum_mul] at h
  convert h using 1
  apply sum_congr rfl
  intro i hi
  simp [addend,hi,mass]

def marginal (p q : I → ℝ) (layers : Finset J) (group : J → Finset I)
    (w : J → ℝ) (i : I) :=
  p i / q i + ∑ l ∈ layers, addend (group l) (w l) q i

theorem curvature (s : Finset I) (p q z : I → ℝ) (layers : Finset J)
    (g : J → Finset I) (w : J → ℝ) {r : ℝ} (nr : 0 < r)
    (support : ∀ i ∈ s, r ≤ p i)
    (a : ∀ i ∈ s, q i ∈ Set.Ioc (0:ℝ) 1)
    (b : ∀ i ∈ s, z i ∈ Set.Ioc (0:ℝ) 1)
    (admit : ∀ l ∈ layers, g l ⊆ s ∧ 0 ≤ w l ∧ 0 < mass (g l) q ∧ 0 < mass (g l) z) :
    (∑ i ∈ s, (z i-q i)^2*r) ≤
    ∑ i ∈ s, (z i-q i) * (marginal p q layers g w i - marginal p z layers g w i) := by
  have x := sum_le_sum (s:=s) (fun i h => likelihood (a i h).1 (b i h).1
    (a i h).2 (b i h).2 nr (support i h))
  have y := sum_nonneg (s:=layers) (fun l hl =>
    group_slope q z s (g l) (admit l hl).1 (w l) (admit l hl).2.1
      (admit l hl).2.2.1 (admit l hl).2.2.2)
  apply le_trans (le_add_of_le_of_nonneg x y)
  rw [sum_comm (s:=layers), ← sum_add_distrib]
  apply le_of_eq
  apply sum_congr rfl
  intro i _
  rw [← mul_sum, sum_sub_distrib]
  unfold marginal
  ring

theorem residual_bound (s : Finset I) (q z h : I → ℝ) {r l u : ℝ}
    (nr : 0 < r) (q1 : ∑ i ∈ s, q i = 1) (z1 : ∑ i ∈ s, z i = 1)
    (bounds : ∀ i ∈ s, l ≤ h i ∧ h i ≤ u)
    (gap : (∑ i ∈ s, (z i-q i)^2*r) ≤ ∑ i ∈ s, (z i-q i)*h i)
    {i : I} (hi : i ∈ s) :
    |z i - q i| ≤ s.card*(u-l)/(2*r) := by
  obtain ⟨k,hk,largest⟩ := exists_max_image s (fun i => |z i-q i|) ⟨i,hi⟩
  apply le_trans (largest i hi)
  have nw := le_trans (bounds k hk).1 (bounds k hk).2
  have point (j : I) (hj : j ∈ s) :
      (z j-q j)*(h j - (u+l)/2) ≤ |z k-q k| * ((u-l)/2) := by
    have x := abs_le.mpr (show -((u-l)/2) ≤ h j - (u+l)/2 ∧ h j - (u+l)/2 ≤ (u-l)/2 by
      constructor <;> linarith [(bounds j hj).1,(bounds j hj).2])
    apply le_trans (le_abs_self _)
    rw [abs_mul]
    exact mul_le_mul (largest j hj) x (abs_nonneg _) (abs_nonneg _)
  have result := sum_le_sum (s:=s) point
  simp only [mul_sub (z _ - q _),sum_sub_distrib, sum_const,nsmul_eq_mul] at result
  have zero : ∑ j ∈ s, (z j-q j)*((u+l)/2) = 0 := by
    rw [← sum_mul,sum_sub_distrib,z1,q1,sub_self,zero_mul]
  rw [zero,sub_zero] at result
  have sing := single_le_sum (s:=s) (f:=fun j => (z j-q j)^2*r)
    (fun j _ => mul_nonneg (sq_nonneg _) nr.le) hk
  apply (le_div_iff₀ (by linarith : 0 < 2*r)).mpr
  by_cases h0 : |z k-q k|=0
  · rw [h0,zero_mul]
    exact mul_nonneg (Nat.cast_nonneg _) (sub_nonneg.mpr nw)
  have strict := lt_of_le_of_ne (abs_nonneg (z k-q k)) (Ne.symm h0)
  apply le_of_mul_le_mul_left _ strict
  have single := sing.trans (gap.trans result)
  have id : (z k-q k)^2 = |z k-q k|^2 := (sq_abs _).symm
  change (z k-q k)^2*r ≤ _ at single
  rw [id] at single
  linarith only [single]

/-- A range for the marginal gains implies an a posteriori error bar
    on every probability. No convergence claim for a numerical iteration. -/
theorem error_bar (s : Finset I) (p q z : I → ℝ) (layers : Finset J)
    (g : J → Finset I) (w : J → ℝ) {r : ℝ} (nr : 0 < r)
    (support : ∀ i ∈ s, r ≤ p i)
    (a : ∀ i ∈ s, q i ∈ Set.Ioc (0:ℝ) 1)
    (b : ∀ i ∈ s, z i ∈ Set.Ioc (0:ℝ) 1)
    (admit : ∀ l ∈ layers, g l ⊆ s ∧ 0 ≤ w l ∧ 0 < mass (g l) q ∧ 0 < mass (g l) z)
    (q1 : ∑ i ∈ s, q i = 1) (z1 : ∑ i ∈ s, z i = 1)
    {l u mu : ℝ}
    (bounds : ∀ i ∈ s, marginal p q layers g w i ∈ Set.Icc l u)
    (stationary : ∀ i ∈ s, marginal p z layers g w i = mu)
    {i : I} (hi : i ∈ s) : |z i - q i| ≤ s.card*(u-l)/(2*r) := by
  have small := curvature s p q z layers g w nr support a b admit
  have limits (j : I) (hj : j ∈ s) :
      l-mu ≤ marginal p q layers g w j - marginal p z layers g w j ∧
      marginal p q layers g w j - marginal p z layers g w j ≤ u-mu := by
    rw [stationary j hj]
    exact ⟨sub_le_sub_right (bounds j hj).1 _,sub_le_sub_right (bounds j hj).2 _⟩
  have h := residual_bound s q z (fun j => marginal p q layers g w j -
    marginal p z layers g w j) nr q1 z1 limits small hi
  rw [sub_sub_sub_cancel_right] at h
  exact h

end EquiSymbol.StationaryInk
